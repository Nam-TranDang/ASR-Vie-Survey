import argparse
import gc
import json
import os
import re
import resource
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from app.audio_receiver import load_config
from app.audio_receiver import stream_audio_to_ram

''' cli
# 1. Run synthetic self-test (no heavy model load, checks config, model files, Vietnamese normalization)
python3 -m app.asr_engine --mode self-test --config configs/inference.yaml

# 2. Benchmark RAM and speed on your N150 server with synthetic audio (30s or 300s)
python3 -m app.asr_engine --mode benchmark --config configs/inference.yaml --duration 30

# 3. Transcribe a real YouTube Short end-to-end in RAM (zero saved files)
python3 -m app.asr_engine --mode infer-url --config configs/inference.yaml --url "https://www.youtube.com/shorts/95bVlq2nPwI"
'''

_SENTENCE_CAP_RE = re.compile(r"(^|[.!?]\s+)(\w)", flags=re.UNICODE)


def normalize_vietnamese_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "")
    collapsed = re.sub(r"\s+", " ", nfc).strip().lower()
    if not collapsed:
        return ""
    return _SENTENCE_CAP_RE.sub(lambda m: m.group(1) + m.group(2).upper(), collapsed)


def resolve_model_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    model_cfg = cfg["model"]
    model_dir = Path(os.environ.get("MODEL_DIR", model_cfg["dir"]))
    paths = {
        "dir": model_dir,
        "encoder": model_dir / model_cfg["encoder"],
        "decoder": model_dir / model_cfg["decoder"],
        "joiner": model_dir / model_cfg["joiner"],
        "tokens": model_dir / model_cfg["tokens"],
    }
    missing = [str(p) for k, p in paths.items() if k != "dir" and not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required ONNX model files: {missing}")
    return paths


def peak_rss_mb() -> float:
    # Linux ru_maxrss is in KiB.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def current_rss_mb() -> float:
    # Read live physical RAM (VmRSS) from Linux /proc/self/status.
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kib = float(line.split()[1])
                    return round(kib / 1024.0, 1)
    except OSError:
        pass
    return peak_rss_mb()


class GipformerASREngine:
    """CPU ONNX transducer recognizer with sequential RAM chunking for 2 GB servers."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.model_cfg = cfg["model"]
        self.audio_cfg = cfg["audio"]
        self.sample_rate = int(self.model_cfg["sample_rate"])
        self.chunk_sec = int(self.audio_cfg["chunk_sec"])
        self.paths = resolve_model_paths(cfg)
        self.recognizer = None
        self.load_sec = 0.0

    def load(self) -> None:
        if self.recognizer is not None:
            return
        import sherpa_onnx

        t0 = time.monotonic()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(self.paths["encoder"]),
            decoder=str(self.paths["decoder"]),
            joiner=str(self.paths["joiner"]),
            tokens=str(self.paths["tokens"]),
            sample_rate=self.sample_rate,
            feature_dim=int(self.model_cfg["feature_dim"]),
            num_threads=int(self.model_cfg["num_threads"]),
            decoding_method=str(self.model_cfg["decoding_method"]),
            max_active_paths=int(self.model_cfg["max_active_paths"]),
        )
        self.load_sec = round(time.monotonic() - t0, 2)

    def transcribe_waveform(self, audio: np.ndarray) -> dict[str, Any]:
        if self.recognizer is None:
            self.load()
        assert self.recognizer is not None

        if audio.ndim != 1 or audio.size == 0:
            raise ValueError("Expected nonempty 1D mono float32 waveform.")
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32, copy=False)

        chunk_samples = self.chunk_sec * self.sample_rate
        total_samples = audio.size
        audio_sec = total_samples / float(self.sample_rate)
        audio_ram_mb = round(audio.nbytes / (1024 * 1024), 2)

        t0 = time.monotonic()
        cpu0 = time.process_time()
        pieces: list[str] = []
        chunk_count = 0

        # Sequential 30s chunking keeps peak RAM safely below 2 GB on 300s clips.
        for start in range(0, total_samples, chunk_samples):
            segment = np.ascontiguousarray(audio[start : start + chunk_samples], dtype=np.float32)
            stream = self.recognizer.create_stream()
            try:
                stream.accept_waveform(self.sample_rate, segment)
                self.recognizer.decode_streams([stream])
                chunk_text = (stream.result.text or "").strip()
                if chunk_text:
                    pieces.append(chunk_text)
            finally:
                del stream
                del segment
            chunk_count += 1

        wall_sec = time.monotonic() - t0
        cpu_sec = time.process_time() - cpu0
        infer_sec = round(wall_sec, 2)
        cpu_time_sec = round(cpu_sec, 2)
        cpu_percent = round((cpu_sec / wall_sec) * 100.0, 1) if wall_sec > 0 else 0.0
        raw_text = " ".join(pieces).strip()
        final_text = normalize_vietnamese_text(raw_text)
        rtf = round(wall_sec / audio_sec, 3) if audio_sec > 0 else 0.0
        gc.collect()

        return {
            "text": final_text,
            "raw_text": raw_text,
            "audio_sec": round(audio_sec, 2),
            "infer_sec": infer_sec,
            "rtf": rtf,
            "chunks": chunk_count,
            "cpu_time_sec": cpu_time_sec,
            "cpu_percent": cpu_percent,
            "audio_ram_mb": audio_ram_mb,
            "current_rss_mb": current_rss_mb(),
            "peak_rss_mb": peak_rss_mb(),
            "params": {
                "num_threads": int(self.model_cfg["num_threads"]),
                "decoding_method": str(self.model_cfg["decoding_method"]),
                "max_active_paths": int(self.model_cfg["max_active_paths"]),
                "chunk_sec": self.chunk_sec,
            },
        }


def _run_self_test(cfg: dict[str, Any]) -> None:
    paths = resolve_model_paths(cfg)
    assert paths["encoder"].stat().st_size > 0
    assert normalize_vietnamese_text("  xin chào việt nam.   hôm nay trời đẹp!  đúng không?  ") == (
        "Xin chào việt nam. Hôm nay trời đẹp! Đúng không?"
    )
    assert normalize_vietnamese_text("ăn cơm chưa") == "Ăn cơm chưa"
    assert normalize_vietnamese_text("VIỆT NAM TƯƠI ĐẸP") == "Việt Nam tươi đẹp"
    assert current_rss_mb() > 0
    print(f"asr_engine self-test PASSED (model dir verified: {paths['dir']}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gipformer v3 CPU ONNX ASR engine.")
    parser.add_argument("--mode", choices=["self-test", "benchmark", "infer-url"], required=True)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--url", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode == "self-test":
        _run_self_test(cfg)
        return

    engine = GipformerASREngine(cfg)
    engine.load()

    if args.mode == "benchmark":
        sr = int(cfg["model"]["sample_rate"])
        synth = np.zeros(args.duration * sr, dtype=np.float32)
        try:
            result = engine.transcribe_waveform(synth)
            result["load_sec"] = engine.load_sec
            result["total_sec"] = round(engine.load_sec + result["infer_sec"], 2)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        finally:
            del synth
        return


    audio, meta = stream_audio_to_ram(args.url, cfg)
    try:
        result = engine.transcribe_waveform(audio)
        result["load_sec"] = engine.load_sec
        result["fetch_sec"] = meta["fetch_sec"]
        result["total_sec"] = round(meta["fetch_sec"] + result["infer_sec"], 2)
        result["title"] = meta["title"]
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        del audio


if __name__ == "__main__":
    main()
