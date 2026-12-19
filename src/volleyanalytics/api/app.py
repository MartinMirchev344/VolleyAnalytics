"""The web app: the API under /api and the built interface (web/dist) everywhere else.

It listens on this computer only. Host names other than this computer's are refused, so
a web page elsewhere cannot reach the API through a domain that points here.
"""

from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session
from starlette.middleware.trustedhost import TrustedHostMiddleware

from volleyanalytics.api import matches, rallies, touches
from volleyanalytics.api.deps import SessionDep
from volleyanalytics.api.schemas import Health
from volleyanalytics.db import database_url
from volleyanalytics.storage import StorageBackend

LOCAL_HOSTS = ("127.0.0.1", "localhost")
UI_DIR = Path(__file__).resolve().parents[3] / "web" / "dist"
NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>VolleyAnalytics</title>
<p>The interface is not built yet. In the <code>web</code> folder run
<code>npm install</code> and <code>npm run build</code>, then reload.</p>"""


def _no_store(response: Response) -> None:
    """Match data is private: browsers must not keep copies of API answers."""
    response.headers["Cache-Control"] = "no-store"


def create_app(
    *,
    engine: Engine | None = None,
    storage: StorageBackend | None = None,
    ui_dir: Path | None = None,
    detections: Sequence[Path] = (),
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
) -> FastAPI:
    """Without `engine` the app connects with DATABASE_URL; without `storage` it reads
    videos from VOLLEYANALYTICS_STORAGE_ROOT when one is first asked for. `detections`
    are saved action detections (match-detect output) that place each touch's player."""
    owns_engine = engine is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if owns_engine:
            app.state.engine.dispose()

    app = FastAPI(title="VolleyAnalytics", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine or create_engine(database_url(), connect_args={"connect_timeout": 5})
    app.state.storage = storage
    app.state.detections = list(detections)
    app.state.boxes = {}  # match ID -> player boxes, read from the detections once
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.exception_handler(ValueError)
    async def bad_request(request: Request, error: ValueError) -> JSONResponse:
        # The domain code reports a request it cannot carry out with ValueError.
        return JSONResponse({"detail": str(error)}, status_code=400)

    api = APIRouter(prefix="/api", dependencies=[Depends(_no_store)])

    @api.get("/health", response_model=Health)
    def health(session: SessionDep):
        try:
            database = session.scalar(text("SELECT 1")) == 1
        except Exception:  # report it rather than fail; the details may hold secrets
            database = False
        return {"status": "ok", "database": database}

    for module in (matches, rallies, touches):
        api.include_router(module.router)
    app.include_router(api)
    _serve_interface(app, (ui_dir or UI_DIR).resolve())
    return app


def _serve_interface(app: FastAPI, folder: Path) -> None:
    """Files of the built interface; any other page path gets index.html, whose router
    shows the page."""

    @app.get("/{path:path}", include_in_schema=False)
    def interface(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found.")
        index = folder / "index.html"
        if not index.is_file():
            return HTMLResponse(NOT_BUILT, status_code=503)
        wanted = (folder / path).resolve()
        if path and wanted.is_file() and wanted.is_relative_to(folder):
            # Built asset names carry a content hash, so they never change.
            hashed = wanted.relative_to(folder).parts[0] == "assets"
            cache = "public, max-age=31536000, immutable" if hashed else None
            return FileResponse(wanted, headers={"Cache-Control": cache} if cache else None)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def openapi_schema() -> dict:
    """The API description (the interface's types are generated from it), built without
    connecting to a database."""
    return create_app(engine=create_engine("postgresql+psycopg://")).openapi()


SCREENS = {"review": "review", "touches": "touches"}


def screen_path(session: Session, match_id: UUID, screen: str) -> str:
    """The address of a match's review screen, once the match can be reviewed there."""
    from volleyanalytics.review import _followed

    _followed(session, match_id)  # the match exists and follows one team
    return f"/matches/{match_id}/{SCREENS[screen]}"


def serve(
    port: int, ui_dir: Path | None = None, detections: Sequence[Path] = (), path: str = ""
) -> int:
    """Serve the app on this computer only until Ctrl+C; print the address of `path`."""
    import uvicorn

    app = create_app(ui_dir=ui_dir, detections=detections)
    if not ((ui_dir or UI_DIR) / "index.html").is_file():
        print("The interface is not built yet: run `npm run build` in web/.", flush=True)
    print(f"VolleyAnalytics: http://127.0.0.1:{port}{path} (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0
