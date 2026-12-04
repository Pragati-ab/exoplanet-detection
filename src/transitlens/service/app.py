"""The web application: enter a TIC ID, get the evidence and a planet-likeness probability.

    POST /api/analyses              {"tic_id": 1133072}  -> a job (202), or 422/429
    GET  /api/analyses/{id}         status and stage, and the report when done
    GET  /api/analyses/{id}/report  a printable HTML report (add ?print=1 to open the print dialog)
    GET  /api/analyses/{id}/figure  the PNG of the search
    GET  /api/toi                   browse or look up TOIs (category, q, limit, offset)
    GET  /api/model                 what the model is and what it was trained on
    GET  /health                    liveness
    /                               the web interface (the web/ folder)
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from transitlens import config
from transitlens.pipeline.analyse import SCOPE_NOTE
from transitlens.service.catalogue import CATEGORIES, COLLECTIONS, Catalogue
from transitlens.service.jobs import DONE, JobManager, QueueFull, validate_tic_id
from transitlens.service.report import build_report

WEB_DIR = config.PROJECT_ROOT / "web"
NO_WEB = ("<h1>TransitLens</h1><p>The web interface folder was not found. "
          "The API is at /api/docs.</p>")


class AnalysisRequest(BaseModel):
    tic_id: int | str


def create_app(manager: JobManager | None = None, model_info: dict | None = None,
               catalogue: Catalogue | None = None, web_dir: Path | None = None) -> FastAPI:
    """``manager`` runs the analyses. By default the saved model is loaded and a real one built,
    and the TOI catalogue is read from data/external."""
    if manager is None:
        from transitlens.service.runner import make_runner

        runner = make_runner()
        manager, model_info = JobManager(runner), runner.model_info
        catalogue = catalogue or Catalogue.from_directories(
            config.EXTERNAL_DIR, config.PROCESSED_DIR)
    web_dir = Path(web_dir) if web_dir is not None else WEB_DIR
    app = FastAPI(title="TransitLens", version="1.0", docs_url="/api/docs", redoc_url=None)

    @app.middleware("http")
    async def no_cache(request, call_next):
        """Always serve the current interface files, never a copy the browser kept."""
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "pending": manager.pending()}

    @app.get("/api/model")
    def model() -> dict:
        return {**(model_info or {}), "scope": SCOPE_NOTE,
                "catalogue": catalogue.summary() if catalogue else None}

    @app.get("/api/toi")
    def toi(category: str | None = None, collection: str | None = None, q: str = "",
            limit: int = Query(60, ge=1, le=200), offset: int = Query(0, ge=0)) -> dict:
        if catalogue is None:
            raise HTTPException(503, "The TOI catalogue (data/external/toi_*.csv) was not found.")
        if category is not None and category not in CATEGORIES:
            raise HTTPException(422, f"category must be one of {', '.join(CATEGORIES)}.")
        if collection is not None and collection not in COLLECTIONS:
            raise HTTPException(422, f"collection must be one of {', '.join(COLLECTIONS)}.")
        try:
            return catalogue.search(category, q[:40], limit, offset, collection)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

    @app.post("/api/analyses", status_code=202)
    def submit(request: AnalysisRequest) -> dict:
        try:
            tic_id = validate_tic_id(request.tic_id)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        try:
            job = manager.submit(tic_id)
        except QueueFull as error:
            raise HTTPException(429, str(error)) from None
        return job.to_dict(with_report=False)

    @app.get("/api/analyses/{job_id}")
    def status(job_id: str) -> dict:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "No such analysis.")
        return job.to_dict()

    @app.get("/api/analyses/{job_id}/report", response_class=HTMLResponse)
    def report(job_id: str, print: bool = False) -> str:
        job = manager.get(job_id)
        if job is None or job.status != DONE or job.report is None:
            raise HTTPException(404, "No finished analysis with this id.")
        return build_report(job.to_dict(), SCOPE_NOTE, job.figure, print_now=print)

    @app.get("/api/analyses/{job_id}/figure")
    def figure(job_id: str):
        job = manager.get(job_id)
        if job is None or job.figure is None or not Path(job.figure).is_file():
            raise HTTPException(404, "No figure for this analysis.")
        return FileResponse(job.figure, media_type="image/png")

    if (web_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    else:
        @app.get("/", response_class=HTMLResponse)
        def index() -> str:
            return NO_WEB

    return app
