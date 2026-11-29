"""BowlSense HTTP API (FastAPI), bound to 127.0.0.1 only.

Run with ``python -m bowlsense.api`` (or via ``run.py``). Analysis runs in the separate worker
process (``bowlsense.worker``); this app stores uploads, queues jobs and serves results.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from bowlsense import __version__
from bowlsense.analysis.compare import ReferenceAction, load_references
from bowlsense.analysis.fatigue import assess_workload
from bowlsense.analysis.session_compare import MetricChange, SessionComparison, compare_sessions
from bowlsense.coach.drills import DRILLS, Drill
from bowlsense.coach.llm import ChatTurn, OllamaClient, OllamaUnavailableError, coach_reply
from bowlsense.coach.prompts import CoachSummary
from bowlsense.config import Settings, load_settings
from bowlsense.db.repo import BowlerRecord, DeliveryRef, JobRecord, Repository, SessionRecord
from bowlsense.db.session import get_engine
from bowlsense.device import gpu_status
from bowlsense.errors import (
    BowlSenseError,
    CalibrationError,
    ConfigError,
    ModelNotFoundError,
    NotFoundError,
    UnsupportedMediaError,
)
from bowlsense.evaluation import EvaluationReport
from bowlsense.geometry.angles import joint_angle
from bowlsense.geometry.pitch import calibrate
from bowlsense.image_mode import ImageAnalysis, ImageCheck, analyze_image
from bowlsense.local_settings import (
    LocalSettings,
    effective_settings,
    load_local_settings,
    save_local_settings,
)
from bowlsense.pipeline import reanalyse_delivery
from bowlsense.render.appendix import build_appendix, merge_pdfs
from bowlsense.render.clip import write_highlight_reel, write_poster, write_release_clip
from bowlsense.render.ffmpeg import transcode_cfr
from bowlsense.rules import with_rules
from bowlsense.schemas import (
    SKELETON_EDGES,
    DeliveryMetrics,
    ManualElbow,
    PeopleTracks,
    PoseSequence,
    SessionResult,
    WorkloadResult,
)
from bowlsense.storage import OUTPUTS_DIR, LocalStorage, PathTraversalError, UploadTooLargeError
from bowlsense.worker import pose_upload_path

log = logging.getLogger(__name__)
# Suffixes that are still images (they go to the image endpoint). Every other suffix the config
# allows is treated as a video, so what is accepted always comes from ``api.allowed_extensions``.
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


# --- request / response bodies ------------------------------------------------------------------


class BowlerIn(BaseModel):
    """New bowler profile."""

    name: str = Field(min_length=1, max_length=200)
    height_cm: float | None = Field(default=None, gt=50, lt=260)
    bowling_arm: Literal["right", "left"] | None = None
    bowling_type: str | None = Field(default=None, max_length=50)
    dob: date | None = None


class SessionOut(BaseModel):
    """A session with its latest job and (when done) its result."""

    session: SessionRecord
    job: JobRecord | None
    result: SessionResult | None = None
    delivery_ids: list[str] = Field(default_factory=list)


class CalibrationIn(BaseModel):
    """Four crease corners in image pixels (see ``geometry.pitch`` for the order)."""

    points: list[list[float]] = Field(min_length=4, max_length=4)
    rerun: bool = True


class ReleaseIn(BaseModel):
    """The release frame (within the delivery's clip) chosen by the user."""

    frame: int = Field(ge=1)


def joint_angle_2d(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    """Internal angle at ``b`` (degrees, 180 = straight) from three clicked points."""
    return float(joint_angle(np.array(a), np.array(b), np.array(c)))


class ManualElbowPoint(BaseModel):
    """Shoulder, elbow and wrist clicked on one clip frame (video pixels)."""

    frame: int = Field(ge=0)
    shoulder: tuple[float, float]
    elbow: tuple[float, float]
    wrist: tuple[float, float]


class ManualElbowIn(BaseModel):
    """At least two frames: from the arm passing horizontal up to release (the last one)."""

    points: list[ManualElbowPoint] = Field(min_length=2, max_length=40)


class ModelInfo(BaseModel):
    """One model file the system can use."""

    role: str
    file: str
    present: bool
    size_mb: float | None
    sha256: str | None  # from models/MANIFEST.json (recorded at download)
    input_size: str
    in_use: bool  # selected by the current accuracy profile / settings


class RunStats(BaseModel):
    """Measured cost of one finished analysis."""

    session_id: str
    name: str
    frames: int
    real_fps: float
    total_s: float
    stages_s: dict[str, float]
    models_used: dict[str, str]


class ModelsOut(BaseModel):
    """``GET /models``: what is installed, what runs, how fast it actually ran, and only the
    accuracy that was really measured (``evaluated`` false = not evaluated)."""

    device: dict[str, bool]
    accuracy_profile: str
    models: list[ModelInfo]
    recent_runs: list[RunStats]
    evaluated: bool
    evaluation_note: str
    pose_benchmark: dict[str, Any] | None


class StandardIn(BaseModel):
    """Mark a session as a standard (a coach reference or an athlete's best session)."""

    standard: bool
    label: str = Field(default="", max_length=80)


class SessionSettingsIn(BaseModel):
    """Correct the camera view and/or bowling arm of a session (re-analysed from the saved
    skeleton). ``None`` = detect automatically."""

    camera_view: Literal["side", "front", "behind"] | None = None
    bowling_arm: Literal["right", "left"] | None = None


class BowlerChoiceIn(BaseModel):
    """The tracked person to analyse as the bowler."""

    track_id: int = Field(ge=0)


class CoachIn(BaseModel):
    """A chat message to the coach."""

    message: str = Field(min_length=1, max_length=2000)


class CoachOut(BaseModel):
    """The coach's reply."""

    reply: str
    source: Literal["ollama", "template"]
    note: str = ""


class ConfirmIn(BaseModel):
    """Body of ``DELETE /data``."""

    confirm: str


class DeliveryOut(BaseModel):
    """One delivery with what the detail page needs from its session."""

    delivery_id: str
    session_id: str
    fps: float  # the video file's playback rate (for the player)
    analysis_fps: float  # the real-time rate the analysis used (differs for slow motion)
    width: int
    height: int
    bowling_arm: Literal["right", "left"]
    view: str
    overlay: str  # storage path of the session's overlay video
    pose: str  # storage path of the session's pose.json
    delivery_count: int
    delivery: DeliveryMetrics


class Annotation(BaseModel):
    """A measurement drawn on a frame: a line (2 points) or an angle (3 points, vertex in the
    middle). Points are in video pixels; ``frame`` is clip-relative."""

    kind: Literal["line", "angle", "note"]
    frame: int = Field(ge=0)
    points: list[tuple[float, float]] = Field(min_length=1, max_length=3)
    label: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _points_match_kind(self) -> Annotation:
        need = {"line": 2, "angle": 3, "note": 1}[self.kind]
        if len(self.points) != need:
            raise ValueError(f"a {self.kind} needs exactly {need} point(s)")
        if self.kind == "note" and not self.label.strip():
            raise ValueError("a note needs some text")
        return self


class AnnotationsIn(BaseModel):
    """Body of ``PUT /deliveries/{id}/annotations`` (replaces them all)."""

    annotations: list[Annotation] = Field(max_length=200)


class ProgressDelivery(BaseModel):
    """One delivery in a bowler's progress history."""

    delivery_id: str
    idx: int
    technique: float | None
    elbow_extension_deg: float
    verdict: str


class ProgressPoint(BaseModel):
    """One finished session of a bowler, summarised for the progress charts."""

    session_id: str
    name: str
    day: datetime
    deliveries: int
    technique: float | None
    injury: float
    elbow_extension_max: float
    release_height_pct: float | None
    stride_pct: float | None
    arm_speed_deg_s: float | None
    not_legal: int
    items: list[ProgressDelivery]


class ProgressOut(BaseModel):
    """``GET /bowlers/{id}/progress``: sessions oldest first, plus the best and worst balls."""

    bowler_id: str
    points: list[ProgressPoint]
    best: ProgressDelivery | None
    worst: ProgressDelivery | None


def _technique_text(score: float | None) -> str:
    return "Technique not measured" if score is None else f"Technique {score:.0f}/100"


class ReferencesOut(BaseModel):
    """Reference actions for the compare page."""

    references: list[ReferenceAction]
    edges: list[list[str]]


class SettingsOut(BaseModel):
    """Local settings plus read-only facts for the settings page."""

    settings: LocalSettings
    storage_bytes: int
    gpu: dict[str, bool]


class WorkloadPoint(BaseModel):
    """ACWR on one day with a session."""

    day: date
    balls: int
    acwr: float | None
    flagged: bool


class SpellLimit(BaseModel):
    """The junior fast-bowling limits that apply to a bowler's age."""

    age: int
    max_age: int
    overs_per_spell: int
    overs_per_day: int


class WorkloadOut(BaseModel):
    """A bowler's workload history (and spell limits when their age is known)."""

    bowler_id: str
    points: list[WorkloadPoint]
    safe_band: tuple[float, float] = (0.8, 1.3)
    flag_above: float
    latest: WorkloadResult | None
    spell_limit: SpellLimit | None = None


class PlanItem(BaseModel):
    """One drill in the plan."""

    fault: str
    drill: str
    description: str
    reps: str
    done: bool = False


class PlanSession(BaseModel):
    """One practice session of the plan."""

    week: int = Field(ge=1)
    session: int = Field(ge=1)
    items: list[PlanItem]


class DrillPlan(BaseModel):
    """A multi-week drill plan built from a bowler's recurring faults."""

    created: datetime
    faults: list[str]
    sessions: list[PlanSession]


class Goal(BaseModel):
    """A target on one progress measure, e.g. technique above 75."""

    metric: Literal[
        "technique", "injury", "elbow_extension_max", "release_height_pct", "stride_pct",
        "arm_speed_deg_s",
    ]  # fmt: skip
    op: Literal["above", "below"]
    target: float
    label: str = Field(default="", max_length=80)


class GoalsIn(BaseModel):
    """A bowler's goals (``PUT`` replaces them all)."""

    goals: list[Goal] = Field(max_length=20)


# --- app ----------------------------------------------------------------------------------------


class AppState:
    """Shared objects for the request handlers."""

    def __init__(self, settings: Settings) -> None:
        """Open the (migrated) database and the storage root."""
        self.settings = settings
        self.repo = Repository(get_engine(str(settings.storage.db_file)))
        self.storage = LocalStorage(settings.storage.root_path)

    def output_dir(self, session_id: str) -> Path:
        """``outputs/<session_id>`` (absolute)."""
        return self.storage.resolve(f"{OUTPUTS_DIR}/{session_id}", within=OUTPUTS_DIR)

    def result(self, session_id: str) -> SessionResult | None:
        """The stored ``SessionResult`` with artifact paths made storage-relative."""
        path = self.output_dir(session_id) / "result.json"
        if not path.is_file():
            return None
        raw = SessionResult.model_validate_json(path.read_text(encoding="utf-8"))
        manual_dir = path.parent / "manual_elbow"
        raw = raw.model_copy(update={"deliveries": [
            d.model_copy(update={"manual_elbow": ManualElbow.model_validate_json(
                (manual_dir / f"{i}.json").read_text(encoding="utf-8"))})
            if (manual_dir / f"{i}.json").is_file() else d
            for i, d in enumerate(raw.deliveries)
        ]})  # fmt: skip
        result = with_rules(raw, self.settings.rules)
        prefix = f"{OUTPUTS_DIR}/{session_id}/"
        return result.model_copy(
            update={
                "artifacts": {k: prefix + v for k, v in result.artifacts.items()},
                "deliveries": [
                    d.model_copy(
                        update={"keyframes": {e: prefix + p for e, p in d.keyframes.items()}}
                    )
                    for d in result.deliveries
                ],
            }
        )

    def coach_summary(self, session_id: str) -> CoachSummary:
        """The metrics summary the coach chat uses."""
        path = self.output_dir(session_id) / "coach_summary.json"
        if not path.is_file():
            raise HTTPException(409, "The session has no results yet; the coach needs them.")
        return CoachSummary.model_validate_json(path.read_text(encoding="utf-8"))


def _error(status: int, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": str(exc)})


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API for ``settings`` (default: the config file)."""
    settings = settings or load_settings()
    state = AppState(settings)
    # Accept exactly what config/default.yaml (or a local override) lists, split by kind.
    allowed_ext = settings.api.allowed_extensions
    image_ext = tuple(e for e in allowed_ext if e in IMAGE_SUFFIXES)
    video_ext = tuple(e for e in allowed_ext if e not in IMAGE_SUFFIXES)
    if not image_ext or not video_ext:
        raise ConfigError(
            "api.allowed_extensions must list at least one video suffix and one image suffix "
            f"(images: {', '.join(IMAGE_SUFFIXES)}); got {list(allowed_ext)}"
        )
    app = FastAPI(title="BowlSense", version=__version__, docs_url="/docs", redoc_url=None)
    app.state.bowlsense = state
    web = int(os.environ.get("BOWLSENSE_WEB_PORT", settings.server.web_port))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[f"http://localhost:{web}", f"http://127.0.0.1:{web}"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return _error(404, exc)

    @app.exception_handler(UnsupportedMediaError)
    async def _unsupported(_: Request, exc: UnsupportedMediaError) -> JSONResponse:
        return _error(415, exc)

    @app.exception_handler(UploadTooLargeError)
    async def _too_large(_: Request, exc: UploadTooLargeError) -> JSONResponse:
        return _error(413, exc)

    @app.exception_handler(PathTraversalError)
    async def _traversal(_: Request, exc: PathTraversalError) -> JSONResponse:
        return _error(400, exc)

    @app.exception_handler(ModelNotFoundError)
    async def _no_model(_: Request, exc: ModelNotFoundError) -> JSONResponse:
        return _error(503, exc)

    @app.exception_handler(BowlSenseError)
    async def _bowlsense(_: Request, exc: BowlSenseError) -> JSONResponse:
        return _error(422, exc)  # bad input, no bowler found, poor pose quality, ...

    # --- health / settings ----------------------------------------------------------------

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Model files present, GPU availability, version."""
        models = settings.storage.models_path
        wanted = {
            "yolo": settings.detect.yolo_model,
            "pose_rtm": settings.pose.rtm_model,
            "pose_mediapipe": settings.pose.mediapipe_model,
            "phase_model": settings.phases.model_file,
            "delivery_type": settings.delivery.type_model_file,
        }
        return {
            "status": "ok",
            "version": __version__,
            "models": {k: (models / v).is_file() for k, v in wanted.items()},
            "gpu": gpu_status(),
        }

    @app.get("/settings")
    def get_settings() -> SettingsOut:
        """Local settings, storage usage and GPU status."""
        return SettingsOut(
            settings=load_local_settings(settings),
            storage_bytes=state.storage.usage_bytes(),
            gpu=gpu_status(),
        )

    @app.put("/settings")
    def put_settings(body: LocalSettings) -> SettingsOut:
        """Save local settings (applied to jobs started afterwards)."""
        save_local_settings(settings, body)
        return get_settings()

    @app.get("/llm/models")
    def llm_models() -> dict[str, Any]:
        """Models pulled into the local Ollama (``available: false`` if it isn't running)."""
        cfg = effective_settings(settings, load_local_settings(settings)).coach
        client = OllamaClient(cfg)
        try:
            return {"available": True, "models": client.models(), "selected": cfg.model}
        except OllamaUnavailableError as exc:
            return {"available": False, "models": [], "selected": cfg.model, "detail": str(exc)}
        finally:
            client.close()

    @app.delete("/data")
    def delete_data(body: ConfirmIn) -> dict[str, str]:
        """Delete every local row and file. Requires ``{"confirm": "DELETE"}``."""
        if body.confirm != "DELETE":
            raise HTTPException(400, 'Send {"confirm": "DELETE"} to delete all data.')
        state.repo.delete_all_data(state.storage)
        return {"status": "deleted"}

    # --- bowlers --------------------------------------------------------------------------

    @app.get("/bowlers")
    def list_bowlers() -> list[BowlerRecord]:
        """All bowler profiles."""
        return state.repo.list_bowlers()

    @app.post("/bowlers", status_code=201)
    def create_bowler(body: BowlerIn) -> BowlerRecord:
        """Create a bowler profile."""
        return state.repo.create_bowler(
            body.name, height_cm=body.height_cm, bowling_arm=body.bowling_arm,
            bowling_type=body.bowling_type, dob=body.dob.isoformat() if body.dob else None,
        )  # fmt: skip

    @app.get("/bowlers/{bowler_id}/workload")
    def bowler_workload(bowler_id: str) -> WorkloadOut:
        """ACWR on each day the bowler has a finished session."""
        history = state.repo.bowler_ball_history(bowler_id)
        by_day: dict[date, int] = {}
        for day, balls in history:
            by_day[day] = by_day.get(day, 0) + balls
        points, latest = [], None
        for day, balls in sorted(by_day.items()):
            earlier = [(d, b) for d, b in by_day.items() if d < day]
            latest = assess_workload(earlier, day, balls, settings.workload)
            points.append(
                WorkloadPoint(day=day, balls=balls, acwr=latest.acwr, flagged=latest.flagged)
            )
        return WorkloadOut(
            bowler_id=bowler_id,
            points=points,
            flag_above=settings.workload.acwr_flag,
            latest=latest,
            spell_limit=spell_limit(state.repo.get_bowler(bowler_id).dob),
        )

    def spell_limit(dob: str | date | None) -> SpellLimit | None:
        """The configured junior spell limits for a bowler born on ``dob`` (None for adults
        or an unknown age)."""
        if not dob:
            return None
        born = dob if isinstance(dob, date) else date.fromisoformat(str(dob)[:10])
        today = datetime.now(UTC).date()
        age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        for g in sorted(settings.workload.spell_guidelines, key=lambda g: g.max_age):
            if age <= g.max_age:
                return SpellLimit(age=age, max_age=g.max_age, overs_per_spell=g.overs_per_spell,
                                  overs_per_day=g.overs_per_day)  # fmt: skip
        return None

    def bowler_file(bowler_id: str, name: str) -> Path:
        state.repo.get_bowler(bowler_id)  # 404 for an unknown bowler
        return state.storage.resolve(
            f"{OUTPUTS_DIR}/bowlers/{bowler_id}/{name}", within=OUTPUTS_DIR
        )

    @app.get("/bowlers/{bowler_id}/plan")
    def get_plan(bowler_id: str) -> DrillPlan | None:
        """The bowler's current drill plan, or null if none was made yet."""
        path = bowler_file(bowler_id, "plan.json")
        return DrillPlan.model_validate_json(path.read_text("utf-8")) if path.is_file() else None

    @app.post("/bowlers/{bowler_id}/plan")
    def make_plan(bowler_id: str) -> DrillPlan:
        """Build a new plan from the faults seen most in the bowler's recent sessions: each
        practice session works on the top faults, rotating through their drills."""
        counts: dict[str, int] = {}
        names: dict[str, str] = {}
        recs = [r for r in state.repo.list_sessions(bowler_id) if r.status == "done"]
        for rec in recs[: settings.workload.plan_recent_sessions]:
            result = state.result(rec.id)
            for d in result.deliveries if result else []:
                for f in d.faults:
                    counts[f.code] = counts.get(f.code, 0) + 1
                    names[f.code] = f.name
        top = [c for c, _ in sorted(counts.items(), key=lambda kv: -kv[1]) if c in DRILLS][:3]
        if not top:
            top = [c for c in ("KNEE_COLLAPSE", "WEAK_FRONT_ARM", "HEAD_FALL") if c in DRILLS]
        sessions: list[PlanSession] = []
        n = 0
        for week in range(1, settings.workload.plan_weeks + 1):
            for k in range(1, settings.workload.plan_sessions_per_week + 1):
                items = []
                for code in top:
                    drills = DRILLS[code]
                    dr = drills[n % len(drills)]
                    items.append(PlanItem(fault=names.get(code, code.replace("_", " ").title()),
                                          drill=dr.name, description=dr.description,
                                          reps=dr.reps))  # fmt: skip
                n += 1
                sessions.append(PlanSession(week=week, session=k, items=items))
        plan = DrillPlan(created=datetime.now(UTC),
                         faults=[names.get(c, c) for c in top], sessions=sessions)  # fmt: skip
        path = bowler_file(bowler_id, "plan.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(plan.model_dump_json(), encoding="utf-8")
        return plan

    @app.put("/bowlers/{bowler_id}/plan")
    def save_plan(bowler_id: str, body: DrillPlan) -> DrillPlan:
        """Save the plan (used to tick drills off)."""
        path = bowler_file(bowler_id, "plan.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body.model_dump_json(), encoding="utf-8")
        return body

    @app.get("/bowlers/{bowler_id}/goals")
    def get_goals(bowler_id: str) -> GoalsIn:
        """The bowler's goals."""
        path = bowler_file(bowler_id, "goals.json")
        return (
            GoalsIn.model_validate_json(path.read_text("utf-8"))
            if path.is_file()
            else GoalsIn(goals=[])
        )

    @app.put("/bowlers/{bowler_id}/goals")
    def put_goals(bowler_id: str, body: GoalsIn) -> GoalsIn:
        """Replace the bowler's goals."""
        path = bowler_file(bowler_id, "goals.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body.model_dump_json(), encoding="utf-8")
        return body

    @app.get("/bowlers/{bowler_id}/progress")
    def bowler_progress(bowler_id: str) -> ProgressOut:
        """Each finished session of a bowler (oldest first) with its key numbers, so trends
        across sessions can be charted, plus the best and worst deliveries overall."""
        state.repo.get_bowler(bowler_id)  # 404 for an unknown bowler
        points: list[ProgressPoint] = []
        for rec in state.repo.list_sessions(bowler_id):
            result = state.result(rec.id) if rec.status == "done" else None
            if result is None or not result.deliveries:
                continue
            ds = result.deliveries
            ids = [d.id for d in state.repo.list_deliveries(rec.id)]

            def mean(xs: list[float | None]) -> float | None:
                vals = [x for x in xs if x is not None and np.isfinite(x)]
                return float(np.mean(vals)) if vals else None

            def metric(d: DeliveryMetrics, key: str) -> float | None:
                return next((m.value for m in d.biomechanics if m.key == key), None)

            points.append(
                ProgressPoint(
                    session_id=rec.id,
                    name=rec.original_name or rec.id[:8],
                    day=rec.recorded_at or rec.created_at,
                    deliveries=len(ds),
                    technique=mean([d.technique_score for d in ds]),
                    injury=mean([d.injury.overall for d in ds]),
                    elbow_extension_max=max(d.legality.elbow_extension_deg for d in ds),
                    release_height_pct=mean([d.release_height_pct for d in ds]),
                    stride_pct=mean([d.stride_pct for d in ds]),
                    arm_speed_deg_s=mean([metric(d, "arm_angular_velocity") for d in ds]),
                    not_legal=sum(d.legality.verdict == "not_legal" for d in ds),
                    items=[
                        ProgressDelivery(
                            delivery_id=ids[i],
                            idx=d.delivery_idx,
                            technique=d.technique_score,
                            elbow_extension_deg=d.legality.elbow_extension_deg,
                            verdict=d.legality.verdict,
                        )
                        for i, d in enumerate(ds)
                        if i < len(ids)
                    ],
                )
            )
        points.sort(key=lambda p: p.day)
        every = [it for p in points for it in p.items if it.technique is not None]
        return ProgressOut(
            bowler_id=bowler_id,
            points=points,
            best=max(every, key=lambda it: it.technique or 0.0, default=None),
            worst=min(every, key=lambda it: it.technique or 0.0, default=None),
        )

    # --- sessions -------------------------------------------------------------------------

    def session_out(session_id: str) -> SessionOut:
        session = state.repo.get_session(session_id)
        result = state.result(session_id) if session.status == "done" else None
        ids = [d.id for d in state.repo.list_deliveries(session_id)] if result else []
        return SessionOut(
            session=session, job=state.repo.latest_job_for_session(session_id),
            result=result, delivery_ids=ids,
        )  # fmt: skip

    @app.post("/sessions", status_code=201)
    def create_session(
        file: Annotated[UploadFile, File(description="video: mp4, mov or avi")],
        bowler_id: Annotated[str | None, Form()] = None,
        bowling_arm: Annotated[Literal["right", "left"] | None, Form()] = None,
        allow_low_fps: Annotated[bool, Form()] = False,
        bowler_track_id: Annotated[int | None, Form()] = None,
        slow_motion: Annotated[float | None, Form(gt=0, le=64)] = None,
        camera_view: Annotated[Literal["side", "front", "behind"] | None, Form()] = None,
        recorded_at: Annotated[datetime | None, Form()] = None,
        sleep: Annotated[int | None, Form(ge=1, le=5)] = None,
        soreness: Annotated[int | None, Form(ge=1, le=5)] = None,
        effort: Annotated[int | None, Form(ge=1, le=10)] = None,
        capture_fps: Annotated[float | None, Form(gt=0, le=480)] = None,
        pose_file: Annotated[
            UploadFile | None, File(description="optional PoseSequence JSON")
        ] = None,
    ) -> SessionOut:
        """Store the upload as ``raw/<uuid>.<ext>`` (streamed in chunks) and queue analysis."""
        name = file.filename or ""
        suffix = Path(name).suffix.lower()
        if suffix in image_ext:
            raise HTTPException(415, "Images are analysed with POST /analyze/image.")
        if bowler_id:
            state.repo.get_bowler(bowler_id)
        max_bytes = settings.api.max_upload_mb * 1024 * 1024
        rel = state.storage.save_upload(file.file, name, video_ext, max_bytes)
        if suffix == ".webm" or capture_fps:  # an in-app recording: make it constant-rate MP4
            src = state.storage.resolve(rel)
            try:
                dst = transcode_cfr(src, src.with_suffix(".rec.mp4"), capture_fps or 30.0,
                                    settings.render.ffmpeg_preset, settings.render.crf)  # fmt: skip
            finally:
                src.unlink(missing_ok=True)
            final = src.with_name(f"{src.stem}.mp4")
            dst.replace(final)
            rel = state.storage.relative(final)
        try:
            if pose_file is not None and pose_file.filename:
                pose_rel = pose_upload_path(rel)
                target = state.storage.resolve(pose_rel)
                saved = state.storage.save_upload(
                    pose_file.file, "pose.json", (".json",), max_bytes
                )
                state.storage.resolve(saved).replace(target)
            options = {"allow_low_fps": allow_low_fps, "bowler_track_id": bowler_track_id,
                       "bowling_arm": bowling_arm, "slow_motion": slow_motion,
                       "camera_view": camera_view,
                       "readiness": ({"sleep": sleep, "soreness": soreness, "effort": effort}
                                     if sleep or soreness or effort else None)}  # fmt: skip
            session = state.repo.create_session(
                rel, bowler_id=bowler_id or None, recorded_at=recorded_at,
                options=options, original_name=name,
            )  # fmt: skip
        except BaseException:
            state.storage.resolve(rel).unlink(missing_ok=True)
            state.storage.resolve(pose_upload_path(rel)).unlink(missing_ok=True)
            raise
        state.repo.create_job(session.id)
        return session_out(session.id)

    @app.get("/sessions")
    def list_sessions(bowler_id: Annotated[str | None, Query()] = None) -> list[SessionRecord]:
        """Sessions, newest first (optionally one bowler's)."""
        return state.repo.list_sessions(bowler_id)

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> SessionOut:
        """Status, latest job, and the ``SessionResult`` when done."""
        return session_out(session_id)

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, str]:
        """Delete a session, its rows and its files."""
        session = state.repo.get_session(session_id)
        state.repo.delete_session(session_id, state.storage)
        state.storage.resolve(pose_upload_path(session.video_path)).unlink(missing_ok=True)
        return {"status": "deleted"}

    @app.get("/sessions/{session_id}/events")
    async def session_events(request: Request, session_id: str) -> StreamingResponse:
        """Server-Sent Events: ``status``, ``progress`` (0-100), ``stage``; ends when finished."""
        state.repo.get_session(session_id)

        async def stream() -> AsyncIterator[str]:
            last: dict[str, Any] | None = None
            deadline = datetime.now(UTC) + timedelta(hours=6)
            while datetime.now(UTC) < deadline:
                if await request.is_disconnected():
                    return
                try:
                    session = state.repo.get_session(session_id)
                except NotFoundError:
                    yield f"event: deleted\ndata: {json.dumps({'status': 'deleted'})}\n\n"
                    return
                job = state.repo.latest_job_for_session(session_id)
                event = {
                    "status": session.status,
                    "progress": job.progress if job else 0.0,
                    "stage": job.stage if job else None,
                    "attempts": job.attempts if job else 0,
                    "error": session.error,
                }
                if event != last:
                    yield f"data: {json.dumps(event)}\n\n"
                    last = event
                if session.status in ("done", "failed"):
                    return
                await asyncio.sleep(0.5)

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)

    @app.post("/sessions/{session_id}/calibration")
    def save_calibration(session_id: str, body: CalibrationIn) -> SessionOut:
        """Save 4 crease corners; re-run the analysis (reusing the stored pose) if requested."""
        try:
            calibrate([(p[0], p[1]) for p in body.points])
        except (CalibrationError, IndexError) as exc:
            raise HTTPException(422, f"Invalid calibration: {exc}") from exc
        session = state.repo.save_calibration(session_id, body.points)
        if body.rerun and session.status in ("done", "failed"):
            state.repo.set_session_options(
                session_id, {**(session.options or {}), "reuse_pose": True}
            )
            state.repo.set_session_status(session_id, "queued")
            state.repo.create_job(session_id)
        return session_out(session_id)

    def load_people(session_id: str) -> PeopleTracks:
        path = state.output_dir(session_id) / "people.json"
        if not path.is_file():
            raise HTTPException(
                404,
                "No tracked people for this session yet (still queued, or the keypoints were "
                "imported instead of detected).",
            )
        return PeopleTracks.model_validate_json(path.read_text(encoding="utf-8"))

    @app.get("/sessions/{session_id}/people")
    def session_people(session_id: str) -> PeopleTracks:
        """Everyone the tracker followed, and which one was analysed as the bowler."""
        state.repo.get_session(session_id)
        return load_people(session_id)

    @app.put("/deliveries/{delivery_id}/manual-elbow")
    def set_manual_elbow(delivery_id: str, body: ManualElbowIn) -> DeliveryOut:
        """Store a hand-measured elbow: it then decides the illegal-action rule."""
        ref, _, out_dir = _delivery_files(delivery_id)
        pts = sorted(body.points, key=lambda p: p.frame)
        angles = [joint_angle_2d(p.shoulder, p.elbow, p.wrist) for p in pts]
        k = int(np.argmin(angles))
        manual = ManualElbow(
            frames=[p.frame for p in pts],
            angles_deg=[round(a, 1) for a in angles],
            extension_deg=round(angles[-1] - min(angles), 1),
            most_bent_frame=pts[k].frame,
            release_frame=pts[-1].frame,
        )
        path = out_dir / "manual_elbow" / f"{ref.idx}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(manual.model_dump_json(), encoding="utf-8")
        return get_delivery(delivery_id)

    @app.delete("/deliveries/{delivery_id}/manual-elbow")
    def clear_manual_elbow(delivery_id: str) -> DeliveryOut:
        """Remove the hand-measured elbow (back to the automatic measurement)."""
        ref, _, out_dir = _delivery_files(delivery_id)
        (out_dir / "manual_elbow" / f"{ref.idx}.json").unlink(missing_ok=True)
        return get_delivery(delivery_id)

    @app.post("/sessions/{session_id}/cancel")
    def cancel_session(session_id: str) -> SessionOut:
        """Ask the worker to stop analysing this session (it stops at its next progress
        update, within about a second, and the session is marked failed: cancelled)."""
        session = state.repo.get_session(session_id)
        if session.status not in ("queued", "processing"):
            raise HTTPException(409, "Only a queued or running analysis can be cancelled.")
        state.repo.set_session_options(
            session_id, {**(session.options or {}), "cancel_requested": True}
        )
        return session_out(session_id)

    @app.post("/sessions/{session_id}/settings")
    def session_settings(session_id: str, body: SessionSettingsIn) -> SessionOut:
        """Set this session's camera view and bowling arm, then re-analyse it from the saved
        skeleton (no new pose estimation)."""
        session = state.repo.get_session(session_id)
        if session.status in ("queued", "processing"):
            raise HTTPException(409, "The session is still being analysed; try again when done.")
        options = {**(session.options or {}), "camera_view": body.camera_view,
                   "bowling_arm": body.bowling_arm}  # fmt: skip
        if (state.output_dir(session_id) / "pose.json").is_file():
            options["reuse_pose"] = True
        state.repo.set_session_options(session_id, options)
        state.repo.set_session_status(session_id, "queued")
        state.repo.create_job(session_id)
        return session_out(session_id)

    @app.post("/sessions/{session_id}/bowler")
    def choose_bowler(session_id: str, body: BowlerChoiceIn) -> SessionOut:
        """Analyse a different tracked person as the bowler (re-runs the session)."""
        session = state.repo.get_session(session_id)
        if session.status in ("queued", "processing"):
            raise HTTPException(409, "The session is still being analysed; try again when done.")
        people = load_people(session_id)
        if body.track_id not in {p.track_id for p in people.people}:
            raise HTTPException(422, f"Track {body.track_id} isn't one of this video's people.")
        person = next(p for p in people.people if p.track_id == body.track_id)
        # remember *where* they were (ids change on re-tracking): sample the whole track
        step = max(1, len(person.frames) // 12)
        sampled = person.frames[::step]
        anchor = [(f, list(person.boxes[person.frames.index(f)])) for f in sampled]
        options = {**(session.options or {}), "bowler_anchor": anchor}
        options.pop("bowler_track_id", None)
        options.pop("reuse_pose", None)  # new person: pose must be estimated again
        state.repo.set_session_options(session_id, options)
        state.repo.set_session_status(session_id, "queued")
        state.repo.create_job(session_id)
        return session_out(session_id)

    @app.get("/sessions/{session_id}/report.pdf")
    def session_pdf(session_id: str) -> FileResponse:
        """The PDF report."""
        state.repo.get_session(session_id)
        pdf = state.output_dir(session_id) / "report.pdf"
        if not pdf.is_file():
            raise HTTPException(404, "The report isn't ready yet.")
        # append the live appendix (measurements, notes, progress) when there is one
        out_dir = state.output_dir(session_id)
        marks: list[tuple[int, dict[str, Any]]] = []
        for path in sorted((out_dir / "annotations").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            marks += [(int(path.stem), m) for m in data.get("annotations", [])]
        session = state.repo.get_session(session_id)
        progress: list[dict[str, Any]] = []
        bowler_name = None
        if session.bowler_id:
            bowler_name = state.repo.get_bowler(session.bowler_id).name
            progress = [
                p.model_dump(mode="json") for p in bowler_progress(session.bowler_id).points
            ]
        appendix = build_appendix(out_dir / "appendix.pdf", out_dir / "charts", marks, progress,
                                  bowler_name)  # fmt: skip
        if appendix is not None:
            pdf = merge_pdfs([pdf, appendix], out_dir / "report_full.pdf")
        return FileResponse(
            pdf, media_type="application/pdf", filename=f"bowlsense_{session_id[:8]}.pdf"
        )

    @app.post("/sessions/{session_id}/coach")
    def coach_chat(session_id: str, body: CoachIn) -> CoachOut:
        """Chat with the coach about this session (history kept in the database)."""
        state.repo.get_session(session_id)
        summary = state.coach_summary(session_id)
        history = [
            ChatTurn(role=m.role, content=m.content)
            for m in state.repo.list_coach_messages(session_id)
        ]
        cfg = effective_settings(settings, load_local_settings(settings)).coach
        reply = coach_reply(summary, history, body.message, cfg)
        state.repo.add_coach_message(session_id, "user", body.message)
        state.repo.add_coach_message(session_id, "assistant", reply.text)
        return CoachOut(reply=reply.text, source=reply.source, note=reply.note)

    @app.get("/sessions/{session_id}/coach")
    def coach_history(session_id: str) -> list[ChatTurn]:
        """The chat so far."""
        return [
            ChatTurn(role=m.role, content=m.content)
            for m in state.repo.list_coach_messages(session_id)
        ]

    # --- deliveries / files ---------------------------------------------------------------

    @app.get("/deliveries/{delivery_id}")
    def get_delivery(delivery_id: str) -> DeliveryOut:
        """Full metrics of one delivery, plus its session's video facts."""
        ref = state.repo.get_delivery(delivery_id)
        result = state.result(ref.session_id)
        if result is None or ref.idx >= len(result.deliveries):
            raise HTTPException(404, "The delivery's results are missing.")
        return DeliveryOut(
            delivery_id=delivery_id, session_id=ref.session_id,
            fps=result.video_fps or result.fps, analysis_fps=result.fps,
            width=result.width, height=result.height, bowling_arm=result.bowling_arm,
            view=result.view, overlay=result.artifacts["overlay"], pose=result.artifacts["pose"],
            delivery_count=len(result.deliveries), delivery=result.deliveries[ref.idx],
        )  # fmt: skip

    @app.post("/analyze/image")
    def analyze_image_endpoint(
        file: Annotated[UploadFile, File(description="photo: jpg or png")],
        phase: Annotated[Literal["auto", "bfc", "ffc", "release"], Form()] = "auto",
        view: Annotated[Literal["auto", "side", "front"], Form()] = "auto",
        bowling_arm: Annotated[Literal["right", "left"] | None, Form()] = None,
    ) -> ImageAnalysis:
        """Image mode (synchronous): pose on one photo and the single-frame posture checks."""
        max_bytes = settings.api.max_upload_mb * 1024 * 1024
        rel = state.storage.save_upload(file.file, file.filename or "", image_ext, max_bytes)
        photo = state.storage.resolve(rel)
        image_id = photo.stem
        out = state.storage.resolve(f"{OUTPUTS_DIR}/images/{image_id}", within=OUTPUTS_DIR)
        try:
            effective = effective_settings(settings, load_local_settings(settings))
            result = analyze_image(
                photo, effective, phase=phase, view=view, bowling_arm=bowling_arm,
                annotated_out=out / "annotated.png",
            )  # fmt: skip
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise
        finally:
            photo.unlink(missing_ok=True)  # only the annotated copy is kept
        return result.model_copy(
            update={"annotated": f"{OUTPUTS_DIR}/images/{image_id}/annotated.png"}
        )

    @app.post("/deliveries/{delivery_id}/release")
    def set_release(delivery_id: str, body: ReleaseIn) -> DeliveryOut:
        """Re-analyse one delivery with the release at the frame the user picked."""
        ref = state.repo.get_delivery(delivery_id)
        session = state.repo.get_session(ref.session_id)
        result = state.result(ref.session_id)
        out_dir = state.output_dir(ref.session_id)
        if result is None or not (out_dir / "pose.json").is_file():
            raise HTTPException(409, "This session has no saved skeleton to re-analyse.")
        raw = SessionResult.model_validate_json(
            (out_dir / "result.json").read_text(encoding="utf-8")
        )
        effective = effective_settings(settings, load_local_settings(settings))
        updated = reanalyse_delivery(
            state.storage.resolve(session.video_path), out_dir, raw, ref.idx, body.frame,
            effective,
        )  # fmt: skip
        state.repo.update_delivery(delivery_id, updated.deliveries[ref.idx])
        return get_delivery(delivery_id)

    def _delivery_files(delivery_id: str) -> tuple[DeliveryRef, SessionResult, Path]:
        ref = state.repo.get_delivery(delivery_id)
        result = state.result(ref.session_id)
        if result is None or ref.idx >= len(result.deliveries):
            raise HTTPException(404, "The delivery's results are missing.")
        return ref, result, state.output_dir(ref.session_id)

    @app.get("/deliveries/{delivery_id}/clip")
    def release_clip(
        delivery_id: str, fmt: Annotated[Literal["mp4", "gif"], Query(alias="format")] = "mp4"
    ) -> FileResponse:
        """A slow-motion clip of the release (skeleton, wrist path and angles burned in), made
        on first request and cached until the release frame changes."""
        ref, result, out_dir = _delivery_files(delivery_id)
        d = result.deliveries[ref.idx]
        pose_path = out_dir / "pose.json"
        if not pose_path.is_file():
            raise HTTPException(409, "This session has no saved skeleton to draw the clip from.")
        session = state.repo.get_session(ref.session_id)
        name = f"release_{ref.idx + 1}_f{d.clip_start + d.phases.release}.{fmt}"
        target = out_dir / "clips" / name
        if not target.is_file():
            seq = PoseSequence.model_validate_json(pose_path.read_text(encoding="utf-8"))
            write_release_clip(
                state.storage.resolve(session.video_path, within="raw"), seq, d,
                settings.render, target, fmt,
            )  # fmt: skip
        return FileResponse(
            target,
            media_type="video/mp4" if fmt == "mp4" else "image/gif",
            filename=f"bowlsense_delivery{ref.idx + 1}_release.{fmt}",
        )

    @app.get("/sessions/{session_id}/reel.mp4")
    def highlight_reel(session_id: str) -> FileResponse:
        """A slow-motion highlight reel: the best and the worst delivery by technique score,
        each after a title card. Made on first request and cached."""
        result = state.result(session_id)
        out_dir = state.output_dir(session_id)
        session = state.repo.get_session(session_id)
        if result is None or not result.deliveries or not (out_dir / "pose.json").is_file():
            raise HTTPException(409, "This session has no analysed deliveries to make a reel from.")
        ds = result.deliveries
        scored = [d for d in ds if d.technique_score is not None] or ds
        best = max(scored, key=lambda d: d.technique_score or 0.0)
        worst = min(scored, key=lambda d: d.technique_score or 0.0)
        picks = [(best, f"Best delivery: #{best.delivery_idx + 1}",
                  _technique_text(best.technique_score))]  # fmt: skip
        if worst.delivery_idx != best.delivery_idx:
            names = ", ".join(f.name for f in worst.faults[:2]) or "no faults flagged"
            picks.append((worst, f"Most to work on: #{worst.delivery_idx + 1}",
                           f"{_technique_text(worst.technique_score)} - {names}"))  # fmt: skip
        key = "_".join(f"{d.delivery_idx}f{d.clip_start + d.phases.release}" for d, _, _ in picks)
        target = out_dir / "clips" / f"reel_{key}.mp4"
        if not target.is_file():
            seq = PoseSequence.model_validate_json((out_dir / "pose.json").read_text("utf-8"))
            write_highlight_reel(state.storage.resolve(session.video_path, within="raw"), seq,
                                 picks, settings.render, target)  # fmt: skip
        return FileResponse(target, media_type="video/mp4", filename="bowlsense_highlights.mp4")

    @app.get("/deliveries/{delivery_id}/poster.png")
    def poster(delivery_id: str) -> FileResponse:
        """A shareable image of the release frame with the verdict and key numbers."""
        ref, result, out_dir = _delivery_files(delivery_id)
        d = result.deliveries[ref.idx]
        if not (out_dir / "pose.json").is_file():
            raise HTTPException(409, "This session has no saved skeleton to draw the poster from.")
        session = state.repo.get_session(ref.session_id)
        target = (
            out_dir / "posters" / f"poster_{ref.idx + 1}_f{d.clip_start + d.phases.release}.png"
        )
        if not target.is_file():
            seq = PoseSequence.model_validate_json((out_dir / "pose.json").read_text("utf-8"))
            bm = {m.key: m for m in d.biomechanics}

            def num(v: float | None, unit: str, nd: int = 0) -> str:
                return "-" if v is None else f"{v:.{nd}f}{unit}"

            verdict = {
                "legal": ("LEGAL", (46, 112, 72)),
                "not_legal": ("NOT LEGAL", (179, 38, 30)),
                "cannot_judge": ("CAN'T MEASURE", (109, 102, 88)),
            }[d.legality.verdict]
            straightening = (
                num(d.legality.elbow_extension_deg, " deg", 1)
                if d.legality.measured
                else "not measured"
            )
            if d.legality.measured and not d.legality.screened:
                straightening += " (unverified)"
            facts = [
                ("Elbow straightening", straightening),
                ("Arm speed", num(bm["arm_angular_velocity"].value if "arm_angular_velocity" in bm
                                  else None, " deg/s")),
                ("Release height", num(d.release_height_pct, "% of height")),
                ("Technique", num(d.technique_score, " / 100")),
                ("Injury load", "-" if d.injury.overall is None
                 else f"{d.injury.overall:.0f} / 100 ({d.injury.band})"),
                ("Speed", num(d.speed_kmh, " km/h") if d.speed_kmh is not None
                 else num(d.speed_estimate_kmh, " km/h (rough)")),
            ]  # fmt: skip
            write_poster(state.storage.resolve(session.video_path, within="raw"), seq, d, facts,
                         verdict, f"Delivery {ref.idx + 1} at release", settings.render,
                         target)  # fmt: skip
        return FileResponse(target, media_type="image/png",
                            filename=f"bowlsense_delivery{ref.idx + 1}_poster.png")  # fmt: skip

    @app.get("/deliveries/{delivery_id}/annotations")
    def get_annotations(delivery_id: str) -> AnnotationsIn:
        """The lines and angles drawn on this delivery's frames."""
        ref, _, out_dir = _delivery_files(delivery_id)
        path = out_dir / "annotations" / f"{ref.idx}.json"
        if not path.is_file():
            return AnnotationsIn(annotations=[])
        return AnnotationsIn.model_validate_json(path.read_text(encoding="utf-8"))

    @app.put("/deliveries/{delivery_id}/annotations")
    def put_annotations(delivery_id: str, body: AnnotationsIn) -> AnnotationsIn:
        """Replace the lines and angles drawn on this delivery's frames."""
        ref, _, out_dir = _delivery_files(delivery_id)
        path = out_dir / "annotations" / f"{ref.idx}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body.model_dump_json(), encoding="utf-8")
        return body

    @app.get("/sessions/{session_id}/video")
    def session_video(session_id: str) -> FileResponse:
        """The uploaded video (HTTP Range supported), for the overlay toggle."""
        session = state.repo.get_session(session_id)
        video = state.storage.resolve(session.video_path, within="raw")
        if not video.is_file():
            raise HTTPException(404, "The uploaded video is missing.")
        return FileResponse(video)

    @app.get("/compare")
    def compare(
        a: Annotated[str, Query(description="session A (earlier / standard)")],
        b: Annotated[str, Query(description="session B")],
    ) -> SessionComparison:
        """Session B against session A, metric by metric, with a coach review."""
        state.repo.get_session(a), state.repo.get_session(b)  # 404 for an unknown session
        ra, rb = state.result(a), state.result(b)
        if ra is None or rb is None:
            raise HTTPException(409, "Both sessions must be analysed before comparing them.")
        standard = bool((state.repo.get_session(a).options or {}).get("standard"))
        return compare_sessions(ra, rb, a_is_standard=standard)

    @app.post("/sessions/{session_id}/standard")
    def set_standard(session_id: str, body: StandardIn) -> SessionOut:
        """Mark (or unmark) a session as a standard to compare others against."""
        session = state.repo.get_session(session_id)
        options = {**(session.options or {}), "standard": body.standard,
                   "standard_label": body.label.strip() if body.standard else ""}  # fmt: skip
        state.repo.set_session_options(session_id, options)
        return session_out(session_id)

    @app.get("/models")
    def models_info() -> ModelsOut:
        """Installed models, the device in use, measured run times of recent analyses and the
        measured evaluation (never an invented accuracy)."""
        eff = effective_settings(settings, load_local_settings(settings))
        folder = settings.storage.models_path
        manifest_path = folder / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.is_file() else {}
        roles = [
            ("Pose (fast)", settings.pose.rtm_model,
             "x".join(map(str, settings.pose.rtm_input_size))),
            ("Pose (accurate)", settings.pose.accurate_rtm_model,
             "x".join(map(str, settings.pose.accurate_rtm_input_size))),
            ("Pose (fallback)", settings.pose.mediapipe_model, "MediaPipe default"),
            ("Person / ball detector (fast)", settings.detect.yolo_model,
             f"{settings.detect.person_imgsz}+ px (adapts to frame shape)"),
            ("Person / ball detector (accurate)", settings.detect.accurate_yolo_model,
             f"{settings.detect.person_imgsz}+ px; ball {settings.ball.accurate_imgsz} px"),
            ("Release model (BiLSTM)", settings.phases.model_file, "pose sequence"),
            ("Bowler selector", settings.detect.selector_model, "track features"),
            ("3D lifting (MotionBERT-Lite)", settings.pose.lift_model,
             f"{settings.pose.lift_window} frames"),
        ]  # fmt: skip
        in_use = {eff.pose.rtm_model, eff.detect.yolo_model, eff.phases.model_file,
                  eff.detect.selector_model}  # fmt: skip
        if eff.pose.lift_3d:
            in_use.add(eff.pose.lift_model)
        models = []
        for role, name, size in roles:
            f = folder / name
            models.append(ModelInfo(
                role=role, file=name, present=f.is_file(),
                size_mb=round(f.stat().st_size / 1e6, 1) if f.is_file() else None,
                sha256=(manifest.get(name) or {}).get("sha256"), input_size=size,
                in_use=name in in_use,
            ))  # fmt: skip
        runs = []
        for rec in state.repo.list_sessions()[:40]:
            r = state.result(rec.id) if rec.status == "done" else None
            if r is None or not r.stage_timings_s:
                continue
            runs.append(RunStats(
                session_id=rec.id, name=rec.original_name or rec.id[:8],
                frames=r.frames_analysed, real_fps=r.fps,
                total_s=round(sum(r.stage_timings_s.values()), 2),
                stages_s=r.stage_timings_s, models_used=r.models_used,
            ))  # fmt: skip
            if len(runs) >= 8:
                break
        eval_path = settings.storage.db_file.parent / "eval" / "metrics.json"
        bench_path = settings.storage.db_file.parent / "eval" / "pose_compare.json"
        return ModelsOut(
            device={**gpu_status()}, accuracy_profile=eff.pose.accuracy,
            models=models, recent_runs=runs, evaluated=eval_path.is_file(),
            evaluation_note=("Measured on the labelled real-footage test set and on synthetic "
                             "bowlers with known answers (see Model evaluation)."
                             if eval_path.is_file() else
                             "Not evaluated: a labelled validation dataset is required "
                             "(run scripts/evaluate.py)."),
            pose_benchmark=(json.loads(bench_path.read_text("utf-8"))
                            if bench_path.is_file() else None),
        )  # fmt: skip

    @app.get("/evaluation")
    def evaluation() -> EvaluationReport:
        """The latest model-evaluation report (``python scripts/evaluate.py`` makes it)."""
        path = settings.storage.db_file.parent / "eval" / "metrics.json"
        if not path.is_file():
            raise HTTPException(404, "No evaluation yet. Run: python scripts/evaluate.py")
        return EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))

    @app.get("/drills")
    def drills() -> dict[str, list[Drill]]:
        """The drill library: fault code -> drills."""
        return {code: list(items) for code, items in DRILLS.items()}

    @app.get("/references")
    def references() -> ReferencesOut:
        """The shipped reference actions (synthetic, never real players) and skeleton edges."""
        refs = load_references(settings.compare.reference_path)
        return ReferencesOut(references=refs, edges=[list(e) for e in SKELETON_EDGES])

    @app.get("/files/{path:path}")
    def get_file(path: str) -> FileResponse:
        """Serve a file from ``outputs/`` only (HTTP Range supported for video seeking)."""
        target = state.storage.resolve(path, within=OUTPUTS_DIR)
        if not target.is_file():
            raise HTTPException(404, "File not found.")
        return FileResponse(target)

    return app


def main() -> None:
    """Run the API with uvicorn on ``server.host:server.api_port`` (loopback only)."""
    import uvicorn

    from bowlsense.offline import enable_if_requested

    logging.basicConfig(level=logging.INFO, format="%(asctime)s api %(message)s")
    enable_if_requested()
    settings = load_settings()
    port = int(os.environ.get("BOWLSENSE_API_PORT", settings.server.api_port))
    uvicorn.run(create_app(settings), host=settings.server.host, port=port, log_level="info")


if __name__ == "__main__":
    main()


API_MODELS: tuple[type[BaseModel], ...] = (
    BowlerIn, BowlerRecord, SessionRecord, JobRecord, SessionOut, CalibrationIn, CoachIn,
    CoachOut, ChatTurn, ConfirmIn, SettingsOut, LocalSettings, WorkloadPoint, WorkloadOut,
    ReferencesOut, ReferenceAction, Drill, DeliveryOut, ImageAnalysis, ImageCheck,
    BowlerChoiceIn,
    SessionSettingsIn,
    StandardIn,
    SessionComparison,
    MetricChange,
    ModelInfo,
    RunStats,
    ModelsOut,
    ManualElbowPoint,
    ManualElbowIn,
    ReleaseIn,
    Annotation,
    AnnotationsIn,
    ProgressDelivery,
    ProgressPoint,
    ProgressOut,
    SpellLimit,
    PlanItem,
    PlanSession,
    DrillPlan,
    Goal,
    GoalsIn,
    EvaluationReport,
)  # fmt: skip
"""Request/response bodies exported (with ``schemas.EXPORTED_MODELS``) for the web types."""
