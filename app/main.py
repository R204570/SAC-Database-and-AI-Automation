from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .ollama_agent import OllamaSacAgent
from .search_engine import LocalSacSearchEngine


ROOT = Path(__file__).resolve().parent.parent
APP_ROOT = Path(__file__).resolve().parent

load_dotenv(APP_ROOT / ".env")


def build_database_dsn() -> dict[str, Any]:
    return {
        "host": os.getenv("SAC_DB_HOST", os.getenv("PGHOST", "localhost")),
        "port": int(os.getenv("SAC_DB_PORT", os.getenv("PGPORT", "5433"))),
        "user": os.getenv("SAC_DB_USER", os.getenv("PGUSER", "postgres")),
        "password": os.getenv("SAC_DB_PASSWORD", os.getenv("PGPASSWORD", "Admin@123")),
        "dbname": os.getenv("SAC_DB_NAME", os.getenv("PGDATABASE", "postgresql")),
    }

app = FastAPI(title="SAC Local Search API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = LocalSacSearchEngine(build_database_dsn())
agent = OllamaSacAgent(engine)


@app.get("/")
def intake_form() -> FileResponse:
    return FileResponse(ROOT / "sac_intake_form.html")


@app.get("/result-example")
def result_example() -> FileResponse:
    return FileResponse(ROOT / "sac_result_restaurant_standalone.html")


@app.get("/api/health")
def healthcheck() -> dict[str, Any]:
    agent_health = agent.healthcheck()
    db_dsn = build_database_dsn()
    return {
        "status": "ok",
        "indexed_service_codes": len(engine.documents),
        "database": db_dsn["dbname"],
        "schema": "sac",
        "agent": agent_health,
    }


@app.post("/api/search")
def search(payload: dict[str, Any]) -> dict[str, Any]:
    return agent.search(payload)


@app.post("/api/search/basic")
def search_basic(payload: dict[str, Any]) -> dict[str, Any]:
    return engine.search(payload)
