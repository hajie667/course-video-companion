"""Common timeline, subtitle and frame analysis for files and playback."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import time

import cv2

from board_content import (BoardSampleBuffer, board_sample, donor_window, local_person_mask,
                           rebuild_board, render_ink, video_donors)
from classroom import crop_roi
from formula_ocr import FormulaOCR
from frame_filter import FrameAnalyzer, deduplicate_candidates
from report import write_report
from subtitle_text import simplify_subtitle_output
from subtitle_pipeline import SubtitlePipeline, subtitle_regions
from subtitles import write_srt
from video import save_image


def merge_intervals(intervals, tolerance=0):
    merged = []
    for start, end in sorted(intervals, key=lambda pair: (pair[0], pair[1])):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + tolerance:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


class CaptureAnalysis:
    def __init__(self, metadata, config, output, model_dir, progress=print):
        self.metadata = metadata
        self.config = config
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.mode = metadata["mode"]
        self.board_samples = None
        self.formula_models = Path(model_dir) / "board-formula"
        self.formula_ocr = None
        self.formula_status = "ready" if self.mode == "classroom" and FormulaOCR.installed(self.formula_models) else "unavailable"
        self.detector = FrameAnalyzer(self.mode, config["keyframes"])
        self.subtitle = SubtitlePipeline(config["subtitles"], model_dir, progress=progress,
                                         output=self.output)
        self.progress = progress
        self.candidates = []
        self.sample_count = 0
        self.sample_interval = round(1000 / config["keyframes"]["sample_hz"])
        self.frame_intervals = []
        self.previous = None
        self.caption_mask = []
        self._band_start = 0
        self._reset_band()
        self.began = time.perf_counter()

    def _reset_band(self):
        self.persistent_band = None
        self._band_hits = 0
        self._band_bounds = None
        self._band_text = None
        self._band_time = None
        self._band_patch = None
        self._band_changed = False

    def _track_caption(self, time_ms, image, regions, text=None):
        for left, top, right, bottom in regions:
            if top < 0.80 or bottom-top > 0.14 or not 0.38 <= (left+right)/2 <= 0.62:
                continue
            if time_ms == self._band_time:
                continue
            bounds = self._band_bounds
            if bounds and abs((top+bottom-bounds[1]-bounds[3])/2) > 0.026:
                if self.persistent_band:
                    continue
                bounds = None
                self._reset_band()
            height, width = image.shape[:2]
            patch = image[int(top*height):max(int(top*height)+1, round(bottom*height)),
                          int(left*width):max(int(left*width)+1, round(right*width))]
            if not patch.size:
                continue
            patch = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (160, 24), interpolation=cv2.INTER_AREA)
            if text and self._band_text:
                self._band_changed |= text != self._band_text
            elif self._band_patch is not None:
                self._band_changed |= cv2.absdiff(patch, self._band_patch).mean() >= 10
            self._band_patch = patch
            if bounds:
                left, top = min(left, bounds[0]), min(top, bounds[1])
                right, bottom = max(right, bounds[2]), max(bottom, bounds[3])
            self._band_bounds = (left, top, right, bottom)
            self._band_time = time_ms
            if text:
                self._band_text = text
            self._band_hits += 1
            if self._band_hits >= 3 and self._band_changed:
                self.persistent_band = (max(0.08, left-0.04), max(0.80, top-0.01),
                                        min(0.92, right+0.04), min(1.0, bottom+0.01))
            break

    def _close_band_run(self, snapshot):
        self._save_candidates(self.detector.finish(), snapshot)
        if self.persistent_band:
            for index in range(self._band_start, len(self.candidates)):
                item = self.candidates[index]
                self.candidates[index] = item.with_caption_band(self.persistent_band, self._band_start)
        self._band_start = len(self.candidates)
        self._reset_band()

    def _save_candidates(self, candidates, snapshot=None):
        for candidate in candidates:
            relative = f"frames/candidate-{len(self.candidates):05d}-{candidate.time_ms:09d}.jpg"
            image = candidate.frame if snapshot is None else snapshot(candidate.time_ms / 1000)[1]
            save_image(self.output / relative, image)
            self.candidates.append(replace(candidate, frame=None, asset=relative))

    def observe(self, time_ms, image, segment=0, snapshot=None):
        if self.previous is not None:
            previous_time, previous_segment = self.previous
            if self.mode in {"ppt", "animation"} and (segment != previous_segment or time_ms < previous_time
                    or time_ms - previous_time > self.config["keyframes"].get("max_sample_gap_ms", 5500)):
                self._close_band_run(snapshot)
            if segment != previous_segment or time_ms < previous_time:
                self.subtitle.break_segment()
                self.caption_mask = []
            elif time_ms == previous_time:
                return
            elif time_ms - previous_time <= max(self.sample_interval * 5, 2700):
                self.frame_intervals.append((previous_time, time_ms))
            else:
                self.subtitle.break_segment()
                self.caption_mask = []
        self.previous = time_ms, segment
        self.sample_count += 1
        if self.mode == "classroom" and snapshot is None:
            if self.board_samples is None:
                self.board_samples = BoardSampleBuffer()
            self.board_samples.add(time_ms, segment, image)
        regions = subtitle_regions(image) if self.mode in {"ppt", "animation"} else []
        text = None
        if self.config["subtitles"].get("enabled", True):
            observation = self.subtitle.observe(time_ms, image)
            if observation and observation.get("region_norm") and observation["confidence"] >= 0.55:
                regions.append(observation["region_norm"])
                text = observation.get("text")
        if regions and self.mode in {"ppt", "animation"}:
            self._track_caption(time_ms, image, reversed(regions), text)
        # Keep the prior caption region for one frame, so disappearance does not masquerade as a slide change.
        self._save_candidates(self.detector.observe(time_ms, image, segment,
                                                    subtitle_regions=(*regions, *self.caption_mask,
                                                        *((self.persistent_band,) if self.persistent_band else ()))), snapshot)
        self.caption_mask = regions

    def subtitle_snapshot(self):
        return self.subtitle.snapshot()

    def finish(self, intervals=(), platform_cues=(), audio_sources=(), asr_cues=(), snapshot=None, *,
               asr_intervals=(), capture_delivery=None):
        self._close_band_run(snapshot)
        covered = merge_intervals(intervals or self.frame_intervals)
        if not covered and self.previous:
            last = self.previous[0]
            duration = self.metadata.get("duration_ms") or last + self.sample_interval
            covered = merge_intervals([(last, min(last + self.sample_interval, duration))])
        selected = deduplicate_candidates(self.candidates, self.mode, self.config["keyframes"])
        try:
            events = self._export_events(selected, covered, snapshot)
        finally:
            if self.board_samples is not None:
                self.board_samples.close()
                self.board_samples = None
        metadata = self.metadata
        if self.config["subtitles"].get("enabled", True):
            subtitles, subtitle_info = self.subtitle.finish(
                platform_cues=platform_cues, asr_cues=asr_cues, asr_intervals=asr_intervals,
                audio_sources=audio_sources,
                video_url=metadata.get("video_url"), bvid=metadata.get("bvid"),
                cid=metadata.get("cid"), part=metadata.get("part"), intervals=covered,
                output=self.output)
        else:
            subtitles, subtitle_info = [], {"status": "disabled", "source": None}
        speech = subtitle_info.pop("speech_transcript", [])
        subtitle_tracks = subtitle_info.pop("subtitle_tracks", {})
        bounds = [covered[0][0], covered[-1][1]] if covered else [0, 0]
        result = {
            "schema_version": 3, "title": metadata["title"], "template": self.mode,
            "bvid": metadata.get("bvid"), "cid": metadata.get("cid"), "part": metadata.get("part"),
            "video_url": metadata.get("video_url"), "video": metadata.get("video") or {
                "duration_ms": metadata.get("duration_ms"), "source": metadata.get("capture_source")},
            "range_ms": bounds, "watched_intervals_ms": covered, "config": self.config,
            "sample_count": self.sample_count, "events": events, "subtitles": subtitles,
            "speech_transcript": speech, "subtitle_tracks": subtitle_tracks,
            "ocr": subtitle_info, "elapsed_sec": time.perf_counter() - self.began,
            "frame_filter": {"candidates": len(self.candidates), "retained": len(events)},
        }
        if capture_delivery is not None:
            result["capture_delivery"] = capture_delivery
        simplify_subtitle_output(result)
        subtitles, speech = result["subtitles"], result["speech_transcript"]
        for name, data in [("result.json", result), ("subtitles.json", subtitles),
                           ("speech_transcript.json", speech), ("subtitle_tracks.json", subtitle_tracks)]:
            (self.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        write_srt(self.output / "subtitles.srt", subtitles)
        write_srt(self.output / "speech_transcript.srt", speech)
        with (self.output / "scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_ms", "group_start_ms", "group_end_ms", "kind", "change_score", "retained",
                             "board_reference_for_ms"])
            retained = {candidate.asset for candidate in selected}
            reference_to_main = {reference.asset: candidate.time_ms for candidate in selected
                                 for reference in candidate.board_support}
            for candidate in self.candidates:
                writer.writerow([candidate.time_ms, candidate.group_start_ms, candidate.group_end_ms,
                                 candidate.kind, candidate.change_score, int(candidate.asset in retained),
                                 reference_to_main.get(candidate.asset)])
        write_report(self.output, result)
        return result

    def _export_events(self, selected, intervals, snapshot=None):
        retained = {candidate.asset for candidate in selected}
        retained.update(reference.asset for candidate in selected for reference in candidate.board_support)
        events = []
        person_mask = None
        if any(candidate.kind == "classroom_board" for candidate in selected):
            import cv2
            try:
                person_mask = local_person_mask(self.formula_models.parent)
            except cv2.error as error:
                self.progress(f"人物遮挡模型不可用，继续使用板面颜色估计：{error}")
        for index, candidate in enumerate(selected):
            identifier = f"K{index:04d}"
            image_path = candidate.asset
            picture = {"time_ms": candidate.time_ms, "image": image_path}
            event = {"id": identifier, "trigger_ms": candidate.time_ms,
                     "change_start_ms": candidate.group_start_ms,
                     "change_end_ms": candidate.group_end_ms, "selection": "last_similar",
                     "kind": candidate.kind, "roi": candidate.roi, "frame": picture,
                     "metrics": {"score": float(candidate.change_score), "signals": [candidate.kind]}}
            if candidate.board_support:
                event["selection"] = "board_completion"
            if candidate.roi and candidate.kind.startswith("classroom_"):
                import cv2
                import numpy as np
                image = cv2.imdecode(np.fromfile(str(self.output / image_path), dtype=np.uint8),
                                     cv2.IMREAD_COLOR)
                if image is not None:
                    region = crop_roi(image, candidate.roi)
                    if region.size:
                        crop = f"frames/{identifier}-board.jpg"
                        save_image(self.output / crop, region)
                        event["board_image"] = crop
                        event["board_content"] = self._board_content(candidate, identifier, image, region,
                                                                      intervals, snapshot, person_mask)
            if candidate.kind == "classroom_board":
                previous_board = next((item for item in reversed(events)
                                       if item["kind"] == "classroom_board"), None)
                lower = candidate.group_start_ms
                if previous_board:
                    lower = max(lower, previous_board["trigger_ms"])
                window = next((pair for pair in intervals
                               if pair[0] <= candidate.time_ms <= pair[1]), None)
                if window:
                    lower = max(lower, window[0])
                event["explanation_range_ms"] = [max(lower - 1500, window[0] if window else 0),
                                                 min(candidate.time_ms + 3000, window[1])
                                                 if window else candidate.time_ms + 3000]
            events.append(event)
        for candidate in self.candidates:
            if candidate.asset not in retained:
                (self.output / candidate.asset).unlink(missing_ok=True)
        return events

    def _board_content(self, candidate, identifier, frame, region, intervals, snapshot, person_mask):
        import cv2

        image = region
        visible = None
        result = {}
        if candidate.kind == "classroom_board":
            lower, upper = donor_window(candidate, intervals)
            donors = ()
            if snapshot is not None:
                donors = video_donors(snapshot, candidate, lower, upper, person_mask)
            elif self.board_samples is not None:
                donors = self.board_samples.earlier(candidate, lower, upper, person_mask)
            blocked = person_mask.within(frame, candidate.roi) if person_mask is not None else None
            references = candidate.board_support
            window = next((pair for pair in intervals if pair[0] <= candidate.time_ms <= pair[1]), None)

            def earlier_keyframes():
                import numpy as np
                if window is None:
                    return
                for item in sorted(references, key=lambda row: row.time_ms, reverse=True):
                    if not window[0] <= item.time_ms < candidate.time_ms:
                        continue
                    image_path = self.output / item.asset
                    previous = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if previous is not None:
                        yield board_sample(item.time_ms, previous, candidate.roi, person_mask)

            board = rebuild_board(region, donors, person=blocked, support=earlier_keyframes())
            if references:
                used = {item["time_ms"] for item in board.donors if item["source"] == "earlier_keyframe"}
                result["reference_frames"] = [{"time_ms": item.time_ms, "image": item.asset,
                                               "used_for_recovery": item.time_ms in used} for item in references]
            if board.base_fraction >= 0.42:
                image, visible = board.image, board.visible
                result.update(base_visible_fraction=board.base_fraction,
                              recovered_fraction=board.recovered_fraction,
                              unresolved_fraction=1.0 - float(visible.mean()), donors=board.donors)
                if board.donors:
                    recovery = f"frames/{identifier}-recovered.png"
                    composite = image.copy()
                    composite[~visible] = (102, 102, 102)
                    save_image(self.output / recovery, composite)
                    result["recovered_image"] = recovery
                    evidence = f"frames/{identifier}-evidence.png"
                    evidence_image = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                    evidence_image = cv2.cvtColor(evidence_image, cv2.COLOR_GRAY2BGR)
                    evidence_image[board.source_map == 0] = (127, 127, 127)
                    evidence_image[board.source_map > 1] = (95, 185, 100)
                    save_image(self.output / evidence, evidence_image)
                    result["evidence_image"] = evidence

        ink = render_ink(image, visible, paper=candidate.kind == "classroom_projection")
        ink_path = f"frames/{identifier}-ink.png"
        save_image(self.output / ink_path, ink)
        result["ink_image"] = ink_path
        result["formulas"] = []
        try:
            if self.formula_status == "ready":
                self.formula_ocr = FormulaOCR(self.formula_models)
                self.formula_status = "available"
            if self.formula_ocr is not None:
                safe_image = image.copy()
                if visible is not None:
                    # Keep unobserved pixels near the local board color so
                    # their borders are less likely to look like a formula.
                    import numpy as np
                    safe_image[~visible] = np.median(image[visible], axis=0).astype(np.uint8)
                for index, (box, score) in enumerate(self.formula_ocr.boxes(
                        cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR), safe_image)):
                    x0, y0, x1, y1 = box
                    if visible is not None and visible[y0:y1, x0:x1].mean() < 0.90:
                        continue
                    crop = safe_image[y0:y1, x0:x1]
                    formula = self.formula_ocr.recognize(crop)
                    if formula is None:
                        continue
                    evidence = f"frames/{identifier}-formula-{index}.png"
                    save_image(self.output / evidence, crop)
                    result["formulas"].append({**formula, "image": evidence, "box_xyxy": box,
                                               "detection_score": round(score, 4)})
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.progress(f"本地公式识读不可用：{error}")
            self.formula_status = "failed"
            self.formula_ocr = None
        result["formula_status"] = self.formula_status
        return result

