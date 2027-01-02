import os
from contextlib import asynccontextmanager

import truststore

# Before anything connects: trust the certificates Windows/macOS trust. Antivirus and office networks that inspect
# HTTPS otherwise make every sign-in and database call fail.
truststore.inject_into_ssl()

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from ml_engine.service import RUNS_ROOT

from app.api.v1.router import v1_router
from app.core.same_site import SameSite
from app.services import latest_days

@asynccontextmanager
async def lifespan(_: FastAPI):
    latest_days.start()  # keeps the newest satellite days coming while the app runs
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Air Quality Downscaling & Analysis API",
    description=(
        "Backend API for the AI/ML Satellite-Based Air Quality Downscaling & Analysis System. "
        "Provides endpoints for map downscaling, trend prediction, source attribution, "
        "PDF report generation, and administrative user management."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS configuration: restrict credentialed access to local dev hosts and configured frontend domains
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        *filter(None, os.getenv("FRONTEND_URLS", "").split(",")),  # a hosted web app, e.g. https://airq.example.org
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # let the browser read the report file name and status headers
    expose_headers=[
        "Content-Disposition",
        "X-Report-Status",
        "X-Report-Narrative",
        "X-Report-Language",
        "X-Report-Notice",
    ],
)

# compress JSON responses (the global NO2 grid is ~2.8 MB of base64 before compression)
app.add_middleware(GZipMiddleware, minimum_size=4096)


@app.middleware("http")
async def safe_headers(request, call_next):
    """Files and JSON are never guessed to be a page, and no other site can put this one in a frame."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


app.add_middleware(SameSite)  # added last, so it runs first

app.include_router(v1_router, prefix="/api/v1")

# GeoTIFF / GeoJSON / NetCDF files produced by the ML engine, referenced by the downscale endpoint.
class MapFiles(StaticFiles):
    """The maps only: a run's folder also holds model files."""

    def lookup_path(self, path: str):
        return super().lookup_path(path) if path.lower().endswith((".tif", ".geojson", ".nc", ".csv", ".json", ".png")) else ("", None)


app.mount("/files", MapFiles(directory=RUNS_ROOT, check_dir=False), name="ml-files")


@app.get("/health", summary="Health check", tags=["system"])
async def health_check() -> dict:
    """Return a simple status payload to confirm the API is running."""
    return {"status": "ok"}
