"""ASGI factory for a single SQLite owner process."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.api.routes import routes
from src.data.loaders import ROOT, load_records
from src.data.records import ClaimInput
from src.services.checks import build_dependencies, run_check
from src.storage.jobs import JobError, Jobs
from src.storage.run_store import result_record
from src.utils.config_loader import load_settings


def create_app(*, db_path=None, keys=None, deps=None, workers=4, max_pending=64):
    keys = keys or os.getenv("VERIAGENT_API_KEYS", "").split(",")
    jobs = Jobs(db_path or os.getenv("VERIAGENT_DB", "runs/api/jobs.sqlite"), max_pending)
    deps = deps or build_dependencies(
        load_settings(os.getenv("VERIAGENT_CONFIG", ROOT / "config/profiles/replay.yaml"))
    )
    recorded = {}
    if deps.replay:
        fixtures = deps.cfg["paths"]["input_dataset"]
        for row in load_records(fixtures):
            recorded.setdefault((row.claim.text, row.claim.as_of), row.claim.claim_id)
    pool = ThreadPoolExecutor(max_workers=workers)

    def worker(key):
        task = jobs.start(key)
        if not task:
            return
        attempt, owner, req = task
        try:
            refs = (jobs.image(owner, req["image_id"]),) if req["image_id"] else ()
            identifier = recorded.get((req["claim"], req["as_of"]), key)
            case = ClaimInput(identifier, req["claim"], refs, req["as_of"], bool(refs), bool(refs))
            cfg = {**deps.cfg, "agent": {**deps.cfg["agent"], "verdict_prompt_style": req["mode"]}}
            episode = run_check(
                case,
                replace(deps, cfg=cfg),
                run_id=attempt,
                cancelled=lambda: not jobs.active(key, attempt),
                sink=lambda e: jobs.add_event(key, attempt, e),
            )
            result = result_record(case, episode, req["mode"], key)
            jobs.finish(key, attempt, result)
        except Exception:
            jobs.finish(
                key, attempt, {"status": "failed", "verdict": None, "stop_reason": "worker_error"}
            )

    def enqueue(key):
        pool.submit(worker, key)

    @asynccontextmanager
    async def lifespan(app):
        if hasattr(deps.model, "load_model"):
            deps.model.load_model()
        for key in jobs.recover():
            enqueue(key)
        yield
        pool.shutdown(wait=True)

    app = FastAPI(lifespan=lifespan)
    app.state.jobs = jobs

    @app.middleware("http")
    async def limit_request(request: Request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if len(length) > 10 or not length.isdigit():
                return JSONResponse({"detail": "content-length required"}, 411)
            if int(length) > (6 * 1024 * 1024 if request.url.path == "/v1/images" else 16384):
                return JSONResponse({"detail": "request too large"}, 413)
        return await call_next(request)

    @app.exception_handler(JobError)
    async def error(request, exc):
        return JSONResponse({"detail": "job unavailable"}, int(exc.args[0]))

    @app.get("/health/live")
    def live():
        return {"live": True}

    @app.get("/health/ready")
    def ready():
        with jobs.db() as db:
            db.execute("SELECT 1 FROM jobs")
        if not any(keys) or not (deps.model or deps.replay and deps.replay.data):
            raise HTTPException(503)
        return {"ready": True, "backend": deps.cfg["model"]["backend"]}

    app.include_router(routes(jobs, keys, enqueue))
    return app
