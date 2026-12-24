import argparse
import asyncio
import gc
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.asr_engine import GipformerASREngine
from app.audio_receiver import load_config, stream_audio_to_ram, validate_youtube_url

''' cli
# 1. Run server syntax and config self-test (no model load, no network)
python3 -m app.server --mode self-test --config configs/inference.yaml

# 2. Run the FastAPI server locally (single worker, 1 job at a time)
APP_SECRET_PATH=my-secret-path python3 -m app.server --mode serve --config configs/inference.yaml
'''

STATIC_DIR = Path(__file__).resolve().parent / "static"


class JobCreateRequest(BaseModel):
    url: str


def _prune_expired_jobs(jobs: dict[str, dict[str, Any]], ttl_sec: int) -> None:
    now = time.monotonic()
    expired = [jid for jid, job in jobs.items() if now - job["updated_at"] > ttl_sec]
    for jid in expired:
        jobs.pop(jid, None)


def create_app(config_path: str = "configs/inference.yaml", preload_model: bool = True) -> FastAPI:
    cfg = load_config(config_path)
    server_cfg = cfg["server"]
    secret_env = str(server_cfg["secret_path_env"])
    secret_path = os.environ.get(secret_env, str(server_cfg["default_secret_path"])).strip("/")
    if not secret_path or "/" in secret_path:
        raise ValueError(f"Invalid {secret_env}: must be a single path segment without '/'.")

    max_pending = int(server_cfg["max_pending_jobs"])
    job_ttl_sec = int(server_cfg["job_ttl_sec"])
    poll_interval_ms = int(server_cfg["poll_interval_ms"])

    engine = GipformerASREngine(cfg)
    job_lock = asyncio.Lock()
    jobs: dict[str, dict[str, Any]] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_model:
            await asyncio.to_thread(engine.load)
        yield
        jobs.clear()
        gc.collect()

    app = FastAPI(title="Voice2Text Personal Server", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    prefix = f"/s/{secret_path}"
    app.mount(f"{prefix}/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": engine.recognizer is not None}

    @app.get(prefix)
    async def redirect_index() -> RedirectResponse:
        return RedirectResponse(url=f"{prefix}/", status_code=307)

    @app.get(f"{prefix}/")
    async def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get(f"{prefix}/manifest.json")
    async def serve_manifest() -> JSONResponse:
        return JSONResponse(
            {
                "name": "Wav2Tex",
                "short_name": "Wav2Tex",
                "start_url": f"{prefix}/",
                "scope": f"{prefix}/",
                "display": "standalone",
                "background_color": "#eef3fb",
                "theme_color": "#eef3fb",
                "icons": [
                    {
                        "src": f"{prefix}/static/icons/icon-192.png",
                        "sizes": "192x192",
                        "type": "image/png",
                        "purpose": "any",
                    },
                    {
                        "src": f"{prefix}/static/icons/icon-512.png",
                        "sizes": "512x512",
                        "type": "image/png",
                        "purpose": "any",
                    },
                    {
                        "src": f"{prefix}/static/icons/icon-512-maskable.png",
                        "sizes": "512x512",
                        "type": "image/png",
                        "purpose": "maskable",
                    },
                ],
            }
        )

    @app.get(f"{prefix}/sw.js")
    async def serve_service_worker() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "sw.js",
            media_type="application/javascript",
            headers={
                "Service-Worker-Allowed": f"{prefix}/",
                "Cache-Control": "no-cache",
            },
        )

    @app.get(f"{prefix}/api/config")
    async def client_config() -> dict[str, Any]:
        return {
            "max_duration_sec": int(cfg["audio"]["max_duration_sec"]),
            "poll_interval_ms": poll_interval_ms,
        }

    async def _run_job(job_id: str, valid_url: str) -> None:
        job = jobs[job_id]
        async with job_lock:
            job["status"] = "fetching_audio"
            job["updated_at"] = time.monotonic()
            audio = None
            try:
                audio, meta = await asyncio.to_thread(stream_audio_to_ram, valid_url, cfg)
                job["status"] = "transcribing"
                job["audio_sec"] = meta.get("audio_sec")
                job["updated_at"] = time.monotonic()

                result = await asyncio.to_thread(engine.transcribe_waveform, audio)
                fetch_sec = float(meta.get("fetch_sec") or 0.0)
                total_sec = round(fetch_sec + float(result["infer_sec"]), 2)
                metrics = {
                    "job_id": job_id,
                    "status": "done",
                    "audio_sec": result["audio_sec"],
                    "fetch_sec": fetch_sec,
                    "infer_sec": result["infer_sec"],
                    "total_sec": total_sec,
                    "rtf": result["rtf"],
                    "chunks": result["chunks"],
                    "cpu_time_sec": result["cpu_time_sec"],
                    "cpu_percent": result["cpu_percent"],
                    "audio_ram_mb": result["audio_ram_mb"],
                    "current_rss_mb": result["current_rss_mb"],
                    "peak_rss_mb": result["peak_rss_mb"],
                    "params": result["params"],
                }
                job["status"] = "done"
                job["text"] = result["text"]
                job["audio_sec"] = result["audio_sec"]
                job["fetch_sec"] = fetch_sec
                job["infer_sec"] = result["infer_sec"]
                job["total_sec"] = total_sec
                job["metrics"] = metrics
                job["updated_at"] = time.monotonic()
                print(json.dumps(metrics, ensure_ascii=False), flush=True)
            except Exception as exc:
                job["status"] = "error"
                job["error"] = str(exc)
                job["updated_at"] = time.monotonic()
            finally:
                if audio is not None:
                    del audio
                gc.collect()

    @app.post(f"{prefix}/api/jobs")
    async def create_job(req: JobCreateRequest) -> dict[str, Any]:
        _prune_expired_jobs(jobs, job_ttl_sec)
        try:
            valid_url = validate_youtube_url(req.url, cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active_count = sum(1 for j in jobs.values() if j["status"] in ("queued", "fetching_audio", "transcribing"))
        if active_count >= max_pending:
            raise HTTPException(status_code=429, detail="Server is busy processing another clip. Please wait a few seconds.")

        job_id = secrets.token_urlsafe(12)
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "text": "",
            "error": None,
            "audio_sec": None,
            "fetch_sec": None,
            "infer_sec": None,
            "total_sec": None,
            "metrics": None,
            "updated_at": time.monotonic(),
        }
        asyncio.create_task(_run_job(job_id, valid_url))
        return {"job_id": job_id, "status": "queued"}

    @app.get(f"{prefix}/api/jobs/{{job_id}}")
    async def get_job(job_id: str) -> dict[str, Any]:
        _prune_expired_jobs(jobs, job_ttl_sec)
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found or expired.")
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "text": job["text"],
            "error": job["error"],
            "audio_sec": job["audio_sec"],
            "fetch_sec": job["fetch_sec"],
            "infer_sec": job["infer_sec"],
            "total_sec": job["total_sec"],
            "metrics": job["metrics"],
        }

    return app


def _run_self_test(config_path: str) -> None:
    app = create_app(config_path=config_path, preload_model=False)
    route_paths = {getattr(r, "path", "") for r in app.routes}
    assert "/health" in route_paths
    assert any(p.endswith("/api/jobs") for p in route_paths)
    assert any(p.endswith("/manifest.json") for p in route_paths)
    assert any(p.endswith("/sw.js") for p in route_paths)
    assert (STATIC_DIR / "index.html").is_file()
    assert (STATIC_DIR / "sw.js").is_file()
    for icon_name in ("apple-touch-icon.png", "icon-192.png", "icon-512.png", "icon-512-maskable.png"):
        assert (STATIC_DIR / "icons" / icon_name).is_file(), f"Missing icon: {icon_name}"
    print(f"server self-test PASSED ({len(route_paths)} routes registered).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal Voice2Text FastAPI server.")
    parser.add_argument("--mode", choices=["self-test", "serve"], default="serve")
    parser.add_argument("--config", default="configs/inference.yaml")
    args = parser.parse_args()

    if args.mode == "self-test":
        _run_self_test(args.config)
        return

    import uvicorn

    cfg = load_config(args.config)
    app = create_app(config_path=args.config, preload_model=True)
    uvicorn.run(
        app,
        host=str(cfg["server"]["host"]),
        port=int(cfg["server"]["port"]),
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()
