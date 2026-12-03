"""Entry point for the one-directory Windows companion bundle."""
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
from urllib.request import Request, urlopen
import wave


def _run_self_test(report_path=None, wav_path=None):
    """Run an offline end-to-end verification inside the frozen or source companion runtime."""
    import cv2
    import easyocr
    import numpy as np
    import onnxruntime
    import opencc
    from PIL import Image
    import pyaudiowpatch
    import sherpa_onnx
    import watch_service
    from windows_companion import ai_prompt

    broot = watch_service.bundle_root()
    rroot = watch_service.runtime_root()
    required = [
        broot / "configs" / "templates.json",
        broot / ".models" / "craft_mlt_25k.pth",
        broot / ".models" / "zh_sim_g2.pth",
        broot / ".models" / "human_segmentation_pphumanseg_2023mar.onnx",
        broot / ".models" / "board-formula" / "encoder_model.onnx",
        broot / ".models" / "board-formula" / "decoder_model.onnx",
        broot / ".models" / "board-formula" / "pix2text-mfd-1.5.onnx",
        broot / ".models" / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25" / "encoder.int8.onnx",
        broot / ".models" / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25" / "decoder.int8.onnx",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bundled offline assets: {missing}")

    # Verify OpenCC dictionary loads inside frozen bundle
    converter = opencc.OpenCC("t2s")
    assert converter.convert("教學視頻") == "教学视频"

    if wav_path:
        wav_file = Path(wav_path)
        wav_bytes = wav_file.read_bytes()
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            duration_ms = max(1000, round(wf.getnframes() * 1000 / wf.getframerate()))
    else:
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)
        wav_bytes = wav_buf.getvalue()
        duration_ms = 1000

    with tempfile.TemporaryDirectory(prefix="bili_companion_selftest_") as tmp:
        out_root = Path(tmp) / "watch_out"
        server = watch_service.start_embedded_server(output_dir=out_root, preferred_port=0)
        try:
            url = server["url"]
            headers = {"Authorization": f"Bearer {server['token']}"}

            def req(path, body=None, mime="application/json"):
                h = dict(headers)
                if body is not None:
                    h["Content-Type"] = mime
                    if mime == "application/json":
                        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
                with urlopen(Request(url + path, body, h), timeout=30) as resp:
                    return json.load(resp)

            health = req("/health")
            assert health.get("status") == "ready", health

            created = req("/sessions", {"title": "打包离线自检", "mode": "classroom", "capture_source": "bilibili-windows"})
            sid = created["id"]

            end_ms = 1000 + duration_ms
            for idx, t_ms in enumerate((1000, end_ms)):
                img = np.full((360, 640, 3), (35, 58, 42), dtype=np.uint8)
                cv2.putText(img, f"DSP Test Frame {idx + 1}: H(z)=1/(1-az^-1)", (40, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 240, 235), 2, cv2.LINE_AA)
                buf = io.BytesIO()
                Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(buf, "JPEG", quality=90)
                req(f"/sessions/{sid}/frames?time_ms={t_ms}&segment=1", buf.getvalue(), "image/jpeg")

            req(f"/sessions/{sid}/timeline", {"start_ms": 1000, "end_ms": end_ms, "segment": 1})
            req(f"/sessions/{sid}/audio?start_ms=1000&end_ms={end_ms}&segment=1&rate=1.0", wav_bytes, "audio/wav")

            res = req(f"/sessions/{sid}/finish", {"missing": []})
            deadline = time.time() + 180.0
            while res.get("status") == "finishing" and time.time() < deadline:
                time.sleep(0.5)
                res = req(f"/sessions/{sid}")

            assert res.get("status") == "completed", res
            report_dir = Path(res["output_dir"])
            assert (report_dir / "report.html").is_file()
            result_data = json.loads((report_dir / "result.json").read_text(encoding="utf-8"))
            subtitles = result_data.get("subtitles") or []
            if wav_path:
                qwen_valid = [
                    item for item in subtitles
                    if item.get("source") == "qwen3_asr"
                    and str(item.get("text", "")).strip()
                    and isinstance(item.get("start_ms"), (int, float))
                    and isinstance(item.get("end_ms"), (int, float))
                    and 0 <= item["start_ms"] < item["end_ms"]
                ]
                assert qwen_valid, f"Expected >=1 valid qwen3_asr subtitle from {wav_path}, got {subtitles[:3]}"

            info = ai_prompt.inspect_report_dir(report_dir)
            assert info["valid"], info
            prompt = ai_prompt.build_ai_note_prompt(report_dir, str(Path(tmp) / "note.md"), style="obsidian")
            assert str(report_dir) in prompt and "result.json" in prompt

            summary = {
                "ok": True,
                "frozen": bool(getattr(sys, "frozen", False)),
                "bundle_root": str(broot),
                "runtime_root": str(rroot),
                "onnxruntime": onnxruntime.__version__,
                "cv2": cv2.__version__,
                "sherpa_onnx": getattr(sherpa_onnx, "__version__", "loaded"),
                "easyocr": getattr(easyocr, "__version__", "loaded"),
                "pyaudiowpatch": getattr(pyaudiowpatch, "__version__", "loaded"),
                "embedded_port": server["port"],
                "session_status": res.get("status"),
                "keyframe_count": res.get("keyframe_count"),
                "subtitle_count": len(subtitles),
                "subtitle_sources": sorted({item.get("source", "") for item in subtitles}),
                "subtitle_samples": [
                    {"start_ms": item.get("start_ms"), "end_ms": item.get("end_ms"), "text": item.get("text", "")}
                    for item in subtitles[:3]
                ],
                "real_audio_tested": bool(wav_path),
                "prompt_chars": len(prompt),
            }
        finally:
            server["stop"]()

    if report_path:
        Path(report_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    for folder in (root, root / "windows_companion"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    # Initialize onnxruntime before any optional WinRT/COM calls to avoid Windows 0xC0000005 conflicts.
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        pass
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        out = None
        wav_path = None
        args = sys.argv[2:]
        idx = 0
        while idx < len(args):
            if args[idx] == "--wav" and idx + 1 < len(args):
                wav_path = args[idx + 1]
                idx += 2
            elif out is None:
                out = args[idx]
                idx += 1
            else:
                idx += 1
        try:
            sys.exit(_run_self_test(out, wav_path=wav_path))
        except Exception as exc:
            err = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            if out:
                Path(out).write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                print(json.dumps(err, ensure_ascii=False, indent=2), file=sys.stderr)
            sys.exit(1)
    from windows_companion import watch_client

    watch_client.main()


if __name__ == "__main__":
    main()
