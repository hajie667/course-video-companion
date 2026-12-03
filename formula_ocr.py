"""Offline Pix2Text formula detection and recognition on classroom images."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image


def is_formula_candidate(expression):
    """Drop isolated list numbers and obvious loops before exporting a draft."""
    tight = "".join(expression.split())
    if re.fullmatch(r"(?:\\textcircled\{\d+\}|\d+|(?:\\cdot|\\dots|[.·])+)", tight):
        return False
    tokens = expression.split()
    return len(tokens) < 6 or max(Counter(tokens).values()) < 0.8 * len(tokens)


def ink_search_regions(ink):
    gray = cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY) if ink.ndim == 3 else ink
    height, width = gray.shape
    if width < 500 or height < 260:
        return []
    foreground = (gray < 160).astype(np.uint8)
    regions = []
    for left, right in ((0, width * 3 // 8), (width * 3 // 8, width * 7 // 8)):
        column = foreground[:, left:right]
        projection = cv2.blur(column.sum(axis=1, dtype=np.float32)[:, None], (1, 9)).ravel()
        active = np.flatnonzero(projection >= max(8, (right - left) * .055))
        for line in np.split(active, np.where(np.diff(active) > max(5, height // 95))[0] + 1):
            if len(line) < 10 or line[-1] - line[0] > height * .12:
                continue
            top, bottom = max(0, int(line[0]) - height // 72), min(height, int(line[-1]) + height // 72 + 1)
            band = column[top:bottom]
            columns = np.flatnonzero(band.sum(axis=0) >= max(3, band.shape[0] * .06))
            for run in np.split(columns, np.where(np.diff(columns) > max(12, width // 24))[0] + 1):
                if len(run) < 24:
                    continue
                x0, x1 = max(0, left + int(run[0]) - width // 90), min(width, left + int(run[-1]) + width // 90 + 1)
                if 1.2 <= (x1 - x0) / (bottom - top) <= 9 and x1 - x0 < width * .40:
                    regions.append((x0, top, x1, bottom))
    return regions


class FormulaOCR:
    """Load local weights once per capture, on first use."""

    def __init__(self, model_dir, *, detect=True):
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        folder = Path(model_dir)
        options = SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1

        def session(path):
            try:
                return InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            except Exception as error:
                # ONNX Runtime uses its own exception types for invalid files.
                raise RuntimeError(f"{path.name}: {error}") from error

        self.detector = session(folder / "pix2text-mfd-1.5.onnx") if detect else None
        self.encoder = session(folder / "encoder_model.onnx")
        self.decoder = session(folder / "decoder_model.onnx")
        try:
            self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        except Exception as error:
            raise RuntimeError(f"tokenizer.json: {error}") from error
        generation = json.loads((folder / "generation_config.json").read_text(encoding="utf-8"))
        self.start_token = int(generation["decoder_start_token_id"])
        self.end_token = int(generation["eos_token_id"])
        self.max_tokens = min(96, int(generation.get("max_new_tokens", 96)))

    @staticmethod
    def _infer(session, inputs):
        try:
            return session.run(None, inputs)[0]
        except Exception as error:
            raise RuntimeError(f"公式模型推理失败：{error}") from error

    @staticmethod
    def installed(model_dir):
        return all((Path(model_dir) / name).is_file() for name in (
            "pix2text-mfd-1.5.onnx", "encoder_model.onnx", "decoder_model.onnx",
            "tokenizer.json", "generation_config.json"))

    def _boxes(self, image):
        h, w = image.shape[:2]
        size = 768
        scale = size / max(w, h)
        resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
        rh, rw = resized.shape[:2]
        left, top = (size - rw) // 2, (size - rh) // 2
        padded = np.full((size, size, 3), 114, np.uint8)
        padded[top:top + rh, left:left + rw] = resized
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        predictions = self._infer(self.detector, {"images": tensor})[0].T
        scores = predictions[:, 4:].max(axis=1)
        boxes, confidences = [], []
        for (cx, cy, width, height, *_), score in zip(predictions[scores >= 0.28], scores[scores >= 0.28]):
            x0 = max(0, round((cx - width / 2 - left) / scale))
            y0 = max(0, round((cy - height / 2 - top) / scale))
            x1 = min(w, round((cx + width / 2 - left) / scale))
            y1 = min(h, round((cy + height / 2 - top) / scale))
            bw, bh = x1 - x0, y1 - y0
            if bw >= 25 and bh >= 12 and bw * bh <= 0.43 * w * h and bh <= 0.52 * h:
                boxes.append([x0, y0, bw, bh])
                confidences.append(float(score))
        indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.28, 0.45)
        chosen = []
        for index in np.asarray(indices).ravel()[:6]:
            x, y, bw, bh = boxes[index]
            margin = max(3, round(bh * 0.08))
            chosen.append(([max(0, x - margin), max(0, y - margin),
                            min(w, x + bw + margin), min(h, y + bh + margin)],
                           confidences[index]))
        return sorted(chosen, key=lambda item: (item[0][1], item[0][0]))

    def boxes(self, ink, original):
        # The white image suppresses classroom background, while the original
        # retains faint strokes and superscripts that thresholding can erase.
        candidates = self._boxes(ink) + self._boxes(original)
        chosen = []
        if candidates:
            boxes, scores = zip(*candidates)
            xywh = [[x0, y0, x1 - x0, y1 - y0] for x0, y0, x1, y1 in boxes]
            indices = cv2.dnn.NMSBoxes(xywh, list(scores), 0.28, 0.40)
            chosen = [candidates[index] for index in np.asarray(indices).ravel()[:6]]
        proposals = []
        for x0, y0, x1, y1 in ink_search_regions(ink):
            area = (x1 - x0) * (y1 - y0)
            overlap = [max(0, min(x1, right) - max(x0, left)) * max(0, min(y1, bottom) - max(y0, top))
                       for (left, top, right, bottom), _ in chosen]
            if max(overlap, default=0) >= area * 0.55:
                continue
            density = np.count_nonzero(ink[y0:y1, x0:x1, 0] < 160) / area
            if 0.065 <= density <= 0.30:
                proposals.append((density * min(2, (x1 - x0) / (y1 - y0)), [x0, y0, x1, y1]))
        chosen.extend((box, 0.0) for _, box in sorted(proposals, reverse=True)[:min(3, 6 - len(chosen))])
        return sorted(chosen, key=lambda item: (item[0][1], item[0][0]))

    def recognize(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = Image.fromarray(rgb).resize((384, 384), Image.Resampling.BICUBIC)
        tensor = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 127.5 - 1
        hidden = self._infer(self.encoder, {"pixel_values": tensor})
        ids = [self.start_token]
        probabilities = []
        for _ in range(self.max_tokens):
            scores = self._infer(self.decoder, {"input_ids": np.asarray([ids], dtype=np.int64),
                                                "encoder_hidden_states": hidden})[0, -1]
            token = int(scores.argmax())
            if token == self.end_token:
                expression = self.tokenizer.decode(ids[1:], skip_special_tokens=True).strip()
                if expression and probabilities and is_formula_candidate(expression):
                    return {"latex": expression, "token_probability_mean": round(float(np.mean(probabilities)), 4),
                            "status": "needs_review"}
                return None
            ids.append(token)
            probabilities.append(1 / np.exp(scores - scores[token]).sum())
        return None


def main():
    parser = argparse.ArgumentParser(description="识读一张已经裁好的公式图片。")
    parser.add_argument("image", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / ".models" / "board-formula")
    args = parser.parse_args()
    raw = np.fromfile(args.image, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        parser.error("图片无法解码。")
    print(json.dumps(FormulaOCR(args.models, detect=False).recognize(image), ensure_ascii=False))


if __name__ == "__main__":
    main()
