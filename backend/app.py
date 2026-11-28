"""FastAPI application serving biometric enrollment, login verification, continuous guard, and static UI."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.biometrics import BiometricEngine
from backend.shutdown import ShutdownController


class EnrollRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    events: List[Dict[str, Any]]
    passphrase: Optional[str] = Field(default=None, max_length=128)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    events: List[Dict[str, Any]]
    passphrase: Optional[str] = Field(default=None, max_length=128)


class MonitorRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    session_token: str = Field(..., min_length=1, max_length=128)
    events: List[Dict[str, Any]]


class SafeModeRequest(BaseModel):
    safe_mode: bool


def create_app(
    engine: Optional[BiometricEngine] = None,
    shutdown: Optional[ShutdownController] = None,
    docs_dir: Optional[Path] = None,
) -> FastAPI:
    app = FastAPI(title="BehaviorLab Biometric Guard API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def private_network_access_header(request, call_next):
        response = await call_next(request)
        if request.headers.get("access-control-request-private-network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    bio = engine or BiometricEngine()
    guard = shutdown or ShutdownController(countdown_seconds=15)
    static_dir = Path(docs_dir or Path(__file__).resolve().parent.parent / "docs")

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_mode": "trained" if bio.trained else "baseline",
            "threshold": bio.threshold,
            "enrolled_users": len(bio.list_users()),
            "shutdown": asdict(guard.status()),
        }

    @app.get("/api/users")
    def list_users() -> Dict[str, Any]:
        return {"users": bio.list_users()}

    @app.post("/api/enroll")
    def enroll(req: EnrollRequest) -> Dict[str, Any]:
        try:
            result = bio.enroll(req.username, req.events, req.passphrase)
            return {"status": "enrolled", **result}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/login")
    def login(req: LoginRequest) -> Dict[str, Any]:
        try:
            verdict = bio.verify_login(req.username, req.events, req.passphrase)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        shutdown_state = guard.status()
        if verdict["status"] == "suspicious":
            shutdown_state = guard.trigger(verdict["reason"])

        return {
            **verdict,
            "shutdown_triggered": verdict["status"] == "suspicious",
            "shutdown": asdict(shutdown_state),
        }

    @app.post("/api/monitor")
    def monitor(req: MonitorRequest) -> Dict[str, Any]:
        try:
            result = bio.monitor_session(req.username, req.session_token, req.events)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        shutdown_state = guard.status()
        if result["decision"] == "step_up_authentication":
            shutdown_state = guard.trigger("Continuous monitoring detected sustained suspicious behavior")

        return {
            **result,
            "shutdown_triggered": result["decision"] == "step_up_authentication",
            "shutdown": asdict(shutdown_state),
        }

    @app.post("/api/settings/safe-mode")
    def set_safe_mode(req: SafeModeRequest) -> Dict[str, Any]:
        return {"shutdown": asdict(guard.set_safe_mode(req.safe_mode))}

    @app.post("/api/shutdown/abort")
    def abort_shutdown() -> Dict[str, Any]:
        return {"shutdown": asdict(guard.abort())}

    @app.get("/api/shutdown/status")
    def shutdown_status() -> Dict[str, Any]:
        return {"shutdown": asdict(guard.status())}

    if static_dir.exists():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="frontend")

    return app


app = create_app()
