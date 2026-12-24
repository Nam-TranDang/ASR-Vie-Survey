import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

''' cli
# 1. Run synthetic self-test (no network, no files written)
python3 -m app.audio_receiver --mode self-test --config configs/inference.yaml

# 2. Test real YouTube Short RAM-only streaming (no disk files)
python3 -m app.audio_receiver --mode probe --config configs/inference.yaml --url "https://www.youtube.com/shorts/95bVlq2nPwI"
'''


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML root in {path}")
    return cfg


def validate_youtube_url(url: str, cfg: dict[str, Any]) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("URL is empty. Paste a YouTube link.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("URL contains spaces. Paste one clean YouTube link.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("URL must start with http:// or https://.")

    policy = cfg["url_policy"]
    host = (parsed.hostname or "").lower()
    if host not in set(policy["allowlist_domains"]):
        raise ValueError(f"Domain not allowed: {host}. Only YouTube links are supported.")

    path = parsed.path or ""
    if host == "youtu.be":
        if len(path.strip("/")) < 5:
            raise ValueError("Invalid youtu.be link: missing video ID.")
        return cleaned

    prefixes = tuple(policy["allowed_path_prefixes"])
    if not any(path.startswith(prefix) for prefix in prefixes):
        raise ValueError(f"Path not allowed: {path}. Use a YouTube Short (/shorts/) or video (/watch) link.")

    if path.startswith("/watch"):
        qs = parse_qs(parsed.query)
        if not qs.get("v") or not qs["v"][0].strip():
            raise ValueError("Invalid YouTube /watch link: missing ?v= video ID.")
    elif path.startswith("/shorts/"):
        short_id = path[len("/shorts/"):].strip("/")
        if len(short_id) < 5:
            raise ValueError("Invalid YouTube Short link: missing video ID.")

    return cleaned


def _yt_dlp_base_cmd(cfg: dict[str, Any]) -> list[str]:
    audio_cfg = cfg["audio"]
    yt_dlp_bin = audio_cfg.get("yt_dlp_bin", "yt-dlp")
    cmd = [yt_dlp_bin, "--no-playlist", "--no-warnings", "--no-cache-dir"]

    js_runtime = audio_cfg.get("js_runtime", "deno")
    if js_runtime and shutil.which(js_runtime):
        cmd.extend(["--js-runtimes", js_runtime, "--remote-components", "ejs:github"])

    proxy_url = os.environ.get("YT_PROXY_URL", "").strip()
    if proxy_url:
        cmd.extend(["--proxy", proxy_url])

    return cmd


def probe_youtube_metadata(url: str, cfg: dict[str, Any]) -> dict[str, Any]:
    valid_url = validate_youtube_url(url, cfg)
    timeout_sec = int(cfg["audio"]["download_timeout_sec"])
    max_duration = int(cfg["audio"]["max_duration_sec"])

    cmd = _yt_dlp_base_cmd(cfg) + ["--dump-single-json", "--skip-download", valid_url]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Unknown yt-dlp error").strip()
        raise RuntimeError(f"yt-dlp metadata probe failed: {err}")

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from yt-dlp: {exc}") from exc

    if info.get("is_live"):
        raise ValueError("Live streams are not supported.")

    duration = info.get("duration")
    if duration is not None and float(duration) > max_duration:
        raise ValueError(f"Audio is {int(duration)}s, over the {max_duration}s limit.")

    return {
        "video_id": str(info.get("id") or ""),
        "title": str(info.get("title") or ""),
        "duration_sec": float(duration) if duration is not None else None,
    }


def _drain_stream(stream: Any, target: list[bytes]) -> None:
    try:
        data = stream.read()
        if data:
            target.append(data)
    finally:
        try:
            stream.close()
        except OSError:
            pass


def stream_audio_to_ram(url: str, cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Pipe YouTube audio directly through yt-dlp -> ffmpeg into float32 RAM (zero disk files)."""
    valid_url = validate_youtube_url(url, cfg)
    meta = probe_youtube_metadata(valid_url, cfg)

    audio_cfg = cfg["audio"]
    sample_rate = int(audio_cfg["sample_rate"])
    channels = int(audio_cfg["channels"])
    max_duration = int(audio_cfg["max_duration_sec"])
    timeout_sec = int(audio_cfg["download_timeout_sec"])
    ffmpeg_bin = audio_cfg.get("ffmpeg_bin", "ffmpeg")

    yt_cmd = _yt_dlp_base_cmd(cfg) + [
        "--no-part",
        "-f",
        "bestaudio/best",
        "-o",
        "-",
        valid_url,
    ]
    ff_cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-t",
        str(max_duration),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]

    t0 = time.monotonic()
    yt_proc = subprocess.Popen(yt_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ff_proc = subprocess.Popen(ff_cmd, stdin=yt_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert yt_proc.stdout is not None
    assert ff_proc.stdout is not None
    # Close parent's handle so yt-dlp receives SIGPIPE if ffmpeg stops early.
    yt_proc.stdout.close()

    yt_errs: list[bytes] = []
    ff_errs: list[bytes] = []
    t_yt = threading.Thread(target=_drain_stream, args=(yt_proc.stderr, yt_errs), daemon=True)
    t_ff = threading.Thread(target=_drain_stream, args=(ff_proc.stderr, ff_errs), daemon=True)
    t_yt.start()
    t_ff.start()

    max_bytes = max_duration * sample_rate * channels * 4
    pcm_buffer = bytearray()
    try:
        while True:
            if time.monotonic() - t0 > timeout_sec:
                raise TimeoutError(f"Audio stream timed out after {timeout_sec}s.")
            chunk = ff_proc.stdout.read(65536)
            if not chunk:
                break
            remaining = max_bytes - len(pcm_buffer)
            if remaining <= 0:
                break
            pcm_buffer.extend(chunk[:remaining])
    except Exception:
        ff_proc.kill()
        yt_proc.kill()
        raise
    finally:
        ff_proc.stdout.close()
        ff_rc = ff_proc.wait(timeout=10)
        if yt_proc.poll() is None:
            yt_proc.terminate()
            try:
                yt_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                yt_proc.kill()
                yt_proc.wait(timeout=5)
        t_yt.join(timeout=2)
        t_ff.join(timeout=2)

    if ff_rc != 0 or len(pcm_buffer) < 4:
        yt_msg = b"".join(yt_errs).decode("utf-8", errors="replace").strip()
        ff_msg = b"".join(ff_errs).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Audio RAM pipe failed (ffmpeg_rc={ff_rc}). yt-dlp: {yt_msg} | ffmpeg: {ff_msg}")

    # Align to 4-byte float32 boundary before numpy conversion.
    aligned_len = (len(pcm_buffer) // 4) * 4
    audio = np.frombuffer(pcm_buffer[:aligned_len], dtype=np.float32).copy()
    pcm_buffer.clear()

    if audio.size == 0:
        raise RuntimeError("Decoded audio stream is empty.")

    meta["fetch_sec"] = round(time.monotonic() - t0, 2)
    meta["audio_sec"] = round(audio.size / float(sample_rate), 2)
    meta["ram_mb"] = round(audio.nbytes / (1024 * 1024), 2)
    return audio, meta


def _run_self_test(cfg: dict[str, Any]) -> None:
    valid_cases = [
        "https://www.youtube.com/shorts/95bVlq2nPwI",
        "https://m.youtube.com/shorts/95bVlq2nPwI?feature=share",
        "https://youtu.be/95bVlq2nPwI",
        "https://www.youtube.com/watch?v=95bVlq2nPwI",
    ]
    for url in valid_cases:
        assert validate_youtube_url(url, cfg) == url

    invalid_cases = [
        "",
        "ftp://youtube.com/shorts/95bVlq2nPwI",
        "https://example.com/shorts/95bVlq2nPwI",
        "https://www.youtube.com/channel/UC12345",
        "https://www.youtube.com/watch?foo=bar",
        "https://www.youtube.com/shorts/95bVlq2nPwI ; rm -rf /",
    ]
    for url in invalid_cases:
        try:
            validate_youtube_url(url, cfg)
            raise AssertionError(f"Expected URL rejection: {url}")
        except ValueError:
            pass

    print("audio_receiver self-test PASSED (config & URL allowlist verified).")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAM-only YouTube audio receiver.")
    parser.add_argument("--mode", choices=["self-test", "probe"], required=True)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--url", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode == "self-test":
        _run_self_test(cfg)
        return

    audio, meta = stream_audio_to_ram(args.url, cfg)
    try:
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    finally:
        del audio


if __name__ == "__main__":
    main()
