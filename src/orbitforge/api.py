from __future__ import annotations
import csv, hashlib, io, json, os, re, uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import __version__
from . import amboseli_pipeline as amboseli_workflow
from . import amboseli_trained_pipeline as trained_workflow
from .store import Store, STAGES
from .worker import Worker

RECIPES = [
    {
        "id": "flood-benchmark",
        "name": "Public flood benchmark",
        "description": "Sen1Floods11 hand-labelled Sentinel-1 radar chips; event-disjoint benchmark evaluation.",
        "target": "water",
        "mode": "public_benchmark",
        "feature_names": ["vv_db", "vh_db", "vv_minus_vh_db"],
    },
    {
        "id": "surface-water",
        "name": "Surface water replay",
        "description": "Synthetic observation fixture for flood-support model evaluation.",
        "target": "surface_water",
        "mode": "synthetic_fixture",
        "feature_names": ["rainfall", "elevation", "soil_saturation", "radar_return"],
    },
    {
        "id": "canopy-stress",
        "name": "Canopy stress replay",
        "description": "Synthetic canopy stress fixture for model evaluation.",
        "target": "stress",
        "mode": "synthetic_fixture",
        "feature_names": [
            "temperature",
            "humidity",
            "vegetation_index",
            "soil_moisture",
        ],
    },
    {
        "id": "custom-csv",
        "name": "Custom CSV",
        "description": "User-supplied tabular data; provenance is unverified.",
        "target": "user-selected",
        "mode": "user_dataset",
        "feature_names": [],
    },
]


class MissionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=2, max_length=80)
    brief: str = Field(max_length=1000)
    recipe_id: Literal[
        "surface-water", "canopy-stress", "custom-csv", "flood-benchmark"
    ]
    seed: int = Field(ge=0, le=1_000_000)
    sample_count: int = Field(ge=120, le=2000)
    issue_time: str
    stress: Literal["none", "sensor_dropout", "degraded_candidate"] = "none"
    dataset_id: str | None = None
    target_column: str | None = None
    feature_columns: list[str] | None = None
    model_ids: (
        list[
            Literal[
                "frequency-baseline",
                "logistic-challenger",
                "random-forest",
                "gradient-boosting",
                "neural-mlp",
            ]
        ]
        | None
    ) = None
    neural_epochs: int = Field(default=80, ge=10, le=200)
    neural_backend: Literal["sklearn", "torch"] = "sklearn"
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    use_ai: bool = False

    @field_validator("model_ids")
    @classmethod
    def valid_models(cls, value):
        if value is not None and (
            not 2 <= len(value) <= 5
            or len(set(value)) != len(value)
            or "frequency-baseline" not in value
        ):
            raise ValueError("Select baseline and 1–4 distinct candidates")
        return value

    @field_validator("name")
    @classmethod
    def trim_name(cls, v):
        v = v.strip()
        if len(v) < 2:
            raise ValueError("name must contain at least 2 non-space characters")
        return v

    @field_validator("issue_time")
    @classmethod
    def valid_time(cls, v):
        from datetime import datetime

        try:
            parsed = datetime.fromisoformat(v.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("timezone required")
        except ValueError as e:
            raise ValueError("issue_time must be an ISO 8601 timestamp") from e
        return v

    @model_validator(mode="after")
    def custom_fields(self):
        if self.recipe_id != "flood-benchmark" and (
            self.model_ids
            or self.use_ai
            or self.neural_backend != "sklearn"
            or self.device != "auto"
            or self.neural_epochs != 80
        ):
            raise ValueError(
                "Advanced candidate, neural-device and live investigation settings require flood-benchmark"
            )
        if self.recipe_id == "custom-csv":
            if not self.dataset_id or not self.target_column:
                raise ValueError("custom-csv requires dataset_id and target_column")
            if not self.feature_columns or not 1 <= len(self.feature_columns) <= 12:
                raise ValueError("custom-csv requires 1 to 12 feature_columns")
            if self.target_column in self.feature_columns:
                raise ValueError("target_column must be excluded from feature_columns")
        elif self.dataset_id or self.target_column or self.feature_columns:
            raise ValueError("dataset fields are only valid for custom-csv")
        return self


class DatasetUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    csv: str


class PlanRequest(BaseModel):
    plan_id: str


class BriefRequest(BaseModel):
    brief: str = Field(min_length=3, max_length=1000)
    live: bool = True
    dataset_available: bool = False


class LabelReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=3, max_length=500)
    license: str = Field(min_length=2, max_length=120)
    reviewer: str = Field(min_length=2, max_length=120)
    method: str = Field(min_length=10, max_length=1000)
    attestation: Literal[
        "I reviewed label provenance; this is not independent operational validation"
    ]


class RunRequest(BaseModel):
    plan_id: str | None = None
    project_id: str | None = None


class ProjectCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=2, max_length=80)
    brief: str = Field(max_length=1000)

    @field_validator("name")
    @classmethod
    def trim_project_name(cls, v):
        v = v.strip()
        if len(v) < 2:
            raise ValueError("name must contain at least 2 non-space characters")
        return v

    @field_validator("brief")
    @classmethod
    def trim_project_brief(cls, v):
        return v.strip()


class RequestAnswer(BaseModel):
    option_id: str = Field(min_length=1, max_length=80)
    note: str | None = Field(default=None, max_length=1000)


class OperatorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=2, max_length=120)
    description: str = Field(min_length=2, max_length=1000)
    stage_id: str
    required: bool = True
    kind: Literal["direction", "dataset", "review", "configuration"] = "review"
    options: list[dict[str, str]] = Field(min_length=1, max_length=12)


def api_error(code, message, retryable=False, status=400):
    return HTTPException(
        status_code=status,
        detail={"code": code, "message": message, "retryable": retryable},
    )


def create_app(data_dir: Path | None = None, web_dist: Path | None = None):
    base = (
        Path(data_dir or os.environ.get("ORBITFORGE_DATA_DIR", "data/runtime"))
        .expanduser()
        .resolve()
    )
    store = Store(base)
    worker = Worker(store)

    @asynccontextmanager
    async def lifespan(app):
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="OrbitForge", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5174", "http://localhost:5174"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Idempotency-Key"],
    )
    app.state.store = store
    app.state.worker = worker

    @app.middleware("http")
    async def bound_dataset_body(request, call_next):
        if request.url.path == "/api/v1/datasets" and request.method == "POST":
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > 2 * 1024 * 1024 + 8192:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": {
                            "code": "dataset_too_large",
                            "message": "CSV request must be at most 2 MB plus JSON overhead",
                            "retryable": False,
                        }
                    },
                )
        return await call_next(request)

    @app.exception_handler(HTTPException)
    async def errors(request, exc):
        detail = exc.detail
        if not isinstance(detail, dict) or "code" not in detail:
            detail = {
                "code": "not_found" if exc.status_code == 404 else "request_error",
                "message": str(detail),
                "retryable": False,
            }
        return JSONResponse(
            status_code=exc.status_code, content={"detail": detail}, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        first = exc.errors()[0] if exc.errors() else {}
        field = (
            ".".join(str(x) for x in first.get("loc", []) if x != "body") or "request"
        )
        message = f"Invalid {field}: {first.get('msg', 'request validation failed')}"
        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "code": "validation_error",
                    "message": message,
                    "retryable": False,
                }
            },
        )

    @app.exception_handler(Exception)
    async def unexpected(request, exc):
        return JSONResponse(
            status_code=500,
            content={
                "detail": {
                    "code": "internal_error",
                    "message": "The request could not be completed",
                    "retryable": True,
                }
            },
        )

    @app.get("/api/v1/health")
    def health():
        return {
            "status": "ok",
            "worker": "running" if worker.alive else "stopped",
            "mode": "multi_recipe_factory",
            "version": __version__,
        }

    @app.get("/api/v1/recipes")
    def recipes():
        return {"recipes": RECIPES}

    @app.get("/api/v1/compute")
    def compute():
        import importlib.util

        result = {
            "sklearn_cpu": True,
            "torch_installed": importlib.util.find_spec("torch") is not None,
            "cuda": False,
            "mps": False,
        }
        if result["torch_installed"]:
            import torch

            result.update(
                cuda=torch.cuda.is_available(),
                mps=bool(
                    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                ),
            )
        return result

    @app.post("/api/v1/interpret")
    def interpret(body: BriefRequest):
        from .agents import plan_from_brief, ProviderUnavailable

        try:
            return plan_from_brief(body.brief, body.dataset_available, body.live)
        except ProviderUnavailable as exc:
            raise api_error("provider_unavailable", str(exc), status=503)

    @app.post("/api/v1/projects/{project_id}/interpret")
    def interpret_project(project_id: str, body: BriefRequest):
        p = store.project(project_id)
        if not p:
            raise api_error("project_not_found", "Project does not exist", status=404)
        proposal = interpret(body)
        needs = proposal["information_needed"] + proposal["unsupported_requirements"]
        if needs and not any(
            r["status"] == "pending"
            and r["title"] == "Review coordinator information needs"
            for r in p["requests"]
        ):
            store.add_request(
                project_id,
                {
                    "id": uuid.uuid4().hex,
                    "title": "Review coordinator information needs",
                    "description": "; ".join(needs)[:1000],
                    "kind": "review",
                    "required": True,
                    "stage_id": "spec",
                    "options": [
                        {
                            "id": "clarified",
                            "label": "I have clarified the mission",
                            "description": "Record the clarification in the note and update the draft configuration.",
                        },
                        {
                            "id": "bounded-scope",
                            "label": "Use supported scope only",
                            "description": "Proceed with the registered recipe, excluding unsupported requirements.",
                        },
                    ],
                },
            )
        return proposal

    @app.get("/api/v1/examples/classifier.csv")
    def example_csv():
        rows = ["signal,temperature,outcome"]
        for i in range(180):
            signal = ((i * 17) % 101) / 100
            rows.append(f"{signal:.2f},{10 + i % 30},{int(signal > 0.48)}")
        return Response(
            "\n".join(rows) + "\n",
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=custom-classifier.csv"
            },
        )

    @app.post("/api/v1/plans")
    def plans(spec: MissionSpec):
        data = spec.model_dump()
        if spec.recipe_id == "custom-csv":
            ds = store.dataset(spec.dataset_id)
            if not ds:
                raise api_error("dataset_not_found", "Selected dataset does not exist")
            cols = json.loads(ds["columns_json"])
            if spec.target_column not in cols or any(
                x not in cols for x in spec.feature_columns
            ):
                raise api_error(
                    "invalid_columns",
                    "Target and feature columns must exist in the uploaded dataset",
                )
            if len(set(spec.feature_columns)) != len(spec.feature_columns):
                raise api_error("invalid_columns", "Feature columns must be unique")
            if spec.target_column in spec.feature_columns:
                raise api_error(
                    "invalid_columns", "Target must be excluded from features"
                )
            with open(ds["path"], newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            try:
                targets = {
                    float(r[spec.target_column])
                    for r in rows
                    if r[spec.target_column] != ""
                }
                for col in spec.feature_columns:
                    for r in rows:
                        if r[col] != "" and not __import__("math").isfinite(
                            float(r[col])
                        ):
                            raise ValueError()
            except (ValueError, KeyError):
                raise api_error(
                    "invalid_numeric_data",
                    "Selected features and target must contain numeric values",
                )
            if not targets or not targets.issubset({0.0, 1.0}):
                raise api_error(
                    "invalid_target", "Target column must contain binary 0/1 values"
                )
        pid = uuid.uuid4().hex
        store.save_plan(pid, data)
        return {
            "plan_id": pid,
            "spec": data,
            "stages": [
                {"id": i, "name": n, "dependencies": [STAGES[k - 1][0]] if k else []}
                for k, (i, n) in enumerate(STAGES)
            ],
            "mode": "public_benchmark"
            if spec.recipe_id == "flood-benchmark"
            else "user_dataset"
            if spec.recipe_id == "custom-csv"
            else "synthetic_fixture",
            "limitations": [
                "Benchmark, fixture and uploaded evidence have distinct release scopes; operational validation is separate.",
                "Public benchmark downloads real source rasters. Live AI calls run only when explicitly enabled and configured.",
            ],
        }

    @app.post("/api/v1/runs", status_code=202)
    def create_run(
        body: RunRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        project_id = body.project_id
        plan_id = body.plan_id
        if project_id:
            project = store.project(project_id)
            if not project:
                raise api_error(
                    "project_not_found", "Project does not exist", status=404
                )
            if not project["spec"] or not project["_plan_id"]:
                raise api_error(
                    "project_not_configured", "Configure a valid mission before launch"
                )
            if store.pending_required(project_id, configuration_only=True):
                raise api_error(
                    "project_configuration_pending",
                    "Resolve required project configuration before launch",
                )
            if plan_id and plan_id != project["_plan_id"]:
                raise api_error(
                    "stale_project_plan",
                    "Plan does not match the project's current configuration",
                )
            plan_id = project["_plan_id"]
        if not plan_id:
            raise api_error(
                "plan_required", "plan_id or configured project_id is required"
            )
        spec = store.get_plan(plan_id)
        if not spec:
            raise api_error("plan_not_found", "Plan does not exist", status=404)
        if idempotency_key and len(idempotency_key) > 200:
            raise api_error("invalid_idempotency_key", "Idempotency-Key is too long")
        try:
            rid, created = store.create_run(
                uuid.uuid4().hex, plan_id, spec, idempotency_key, project_id=project_id
            )
        except RuntimeError as e:
            raise api_error("queue_full", str(e), retryable=True, status=429)
        if not created and store.run_plan_id(rid) != plan_id:
            raise api_error(
                "idempotency_conflict",
                "Idempotency-Key was already used for a different plan",
                status=409,
            )
        return store.snapshot(rid)

    def launch_registered_workflow(workflow, idempotency_key):
        if idempotency_key and len(idempotency_key) > 200:
            raise api_error("invalid_idempotency_key", "Idempotency-Key is too long")
        store.ensure_registered_project(
            workflow.PROJECT_ID, workflow.PLAN_ID, workflow.SPEC
        )
        snap = create_run(RunRequest(project_id=workflow.PROJECT_ID), idempotency_key)
        return {"project_id": snap["project_id"], "run_id": snap["run_id"]}

    @app.post("/api/workflows/amboseli/runs", status_code=202)
    @app.post("/api/v1/workflows/amboseli/runs", status_code=202)
    def launch_amboseli(
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        return launch_registered_workflow(amboseli_workflow, idempotency_key)

    @app.post("/api/workflows/amboseli-trained/runs", status_code=202)
    @app.post("/api/v1/workflows/amboseli-trained/runs", status_code=202)
    def launch_trained_amboseli(
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        return launch_registered_workflow(trained_workflow, idempotency_key)

    @app.get("/api/v1/runs")
    def runs():
        return {"runs": store.list_runs()}

    def get_run(rid):
        snap = store.snapshot(rid)
        if not snap:
            raise api_error("run_not_found", "Run does not exist", status=404)
        return snap

    @app.get("/api/v1/runs/{rid}")
    def run(rid: str):
        return get_run(rid)

    @app.get("/api/v1/runs/{rid}/events")
    def events(rid: str, after: int = 0):
        get_run(rid)
        if after < 0:
            raise api_error("invalid_cursor", "after must be nonnegative")
        return {"events": store.events(rid, after)}

    def completed_result_path(rid):
        snap = get_run(rid)
        if not snap["result_available"]:
            raise api_error(
                "result_not_ready",
                "Run result is not available",
                retryable=True,
                status=409,
            )
        p = base / "runs" / rid / "result.json"
        if not p.is_file():
            attempts = sorted(
                (base / "runs" / rid).glob("attempt-*/result.json"),
                key=lambda p: int(p.parent.name.split("-")[-1]),
            )
            p = attempts[-1] if attempts else p
        if not p.is_file():
            raise api_error(
                "result_missing",
                "Persisted result is missing",
                retryable=True,
                status=500,
            )
        return p

    @app.get("/api/v1/runs/{rid}/results")
    def results(rid: str):
        return json.loads(completed_result_path(rid).read_text(encoding="utf-8"))

    @app.get("/api/runs/{rid}/road-exposure")
    @app.get("/api/v1/runs/{rid}/road-exposure")
    def road_exposure(rid: str):
        snap = get_run(rid)
        workflow = {
            amboseli_workflow.RECIPE_ID: amboseli_workflow,
            trained_workflow.RECIPE_ID: trained_workflow,
        }.get(snap["spec"].get("recipe_id"))
        if workflow is None:
            raise api_error(
                "road_exposure_not_found",
                "Run has no road exposure workflow",
                status=404,
            )
        if snap["status"] == "failed":
            raise api_error(
                "road_exposure_withheld",
                "Run did not release road exposure",
                status=409,
            )
        result_path = completed_result_path(rid)
        if snap["status"] != "succeeded":
            raise api_error(
                "result_not_ready",
                "Run result is not available",
                retryable=True,
                status=409,
            )
        invalid = api_error(
            "road_exposure_integrity",
            "Released road exposure failed integrity verification",
            status=500,
        )

        def verified_output(metadata, filename):
            path = (result_path.parent / filename).resolve()
            if (
                metadata.get("filename") != filename
                or metadata not in result["artifacts"]
                or not path.is_relative_to(result_path.parent.resolve())
            ):
                raise invalid
            raw = path.read_bytes()
            if len(raw) != metadata.get("size_bytes") or hashlib.sha256(
                raw
            ).hexdigest() != metadata.get("sha256"):
                raise invalid
            return raw

        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            release = result["release"]
            if release["decision"] != workflow.RELEASED:
                raise api_error(
                    "road_exposure_withheld",
                    "Run did not release road exposure",
                    status=409,
                )
            raw = verified_output(release["artifact"], workflow.ARTIFACT_NAME)
            payload = json.loads(raw)
            if not workflow.release_metadata_is_valid(payload, rid):
                raise invalid
            if workflow is trained_workflow:
                model = payload["model"]
                model_entry = next(
                    (
                        entry
                        for entry in result["artifacts"]
                        if entry["filename"] == model["filename"]
                    ),
                    None,
                )
                if (
                    model_entry is None
                    or model["id"] != release["model_id"]
                    or model["sha256"] != release["model_sha256"]
                    or model_entry["sha256"] != model["sha256"]
                    or release["benchmark_decision"] != "benchmark_pass"
                ):
                    raise invalid
                verified_output(model_entry, model["filename"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise invalid
        return Response(
            raw, media_type="application/json", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/v1/runs/{rid}/artifacts/{filename}")
    def artifact(rid: str, filename: str):
        if filename == amboseli_workflow.ARTIFACT_NAME:
            return road_exposure(rid)
        snap = get_run(rid)
        if not snap["result_available"]:
            raise api_error(
                "result_not_ready",
                "Run artifacts are not available",
                retryable=True,
                status=409,
            )
        if filename in {".", ".."} or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", filename
        ):
            raise api_error("invalid_artifact", "Artifact filename is invalid")
        root = (base / "runs" / rid).resolve()
        candidates = [
            root / filename,
            *sorted(
                root.glob("attempt-*/" + filename),
                key=lambda p: int(p.parent.name.split("-")[-1]),
            ),
        ]
        path = next((p.resolve() for p in reversed(candidates) if p.is_file()), None)
        if (
            path is None
            or not path.is_relative_to(root)
            or filename in {"result.json.tmp"}
        ):
            raise api_error("artifact_not_found", "Artifact does not exist", status=404)
        if filename not in {"result.json"}:
            try:
                result_path = path.parent / "result.json"
                if not result_path.is_file():
                    result_path = root / "result.json"
                result = json.loads(result_path.read_text(encoding="utf-8"))
                allowed = {
                    a.get("filename")
                    for a in result.get("artifacts", [])
                    if isinstance(a, dict)
                }
            except Exception:
                allowed = set()
            if filename not in allowed:
                raise api_error(
                    "artifact_not_found",
                    "Artifact is not listed in the run manifest",
                    status=404,
                )
        return FileResponse(path, filename=filename)

    @app.post("/api/v1/runs/{rid}/retry", status_code=202)
    def retry(rid: str):
        previous = get_run(rid)
        if previous["status"] != "failed":
            raise api_error(
                "invalid_retry", "Only failed runs can be retried", status=409
            )
        old = store.get_spec(rid)
        if not old:
            raise api_error("run_not_found", "Run does not exist", status=404)
        spec, pid = old
        new = uuid.uuid4().hex
        try:
            store.create_run(
                new, pid, spec, retry_of=rid, project_id=previous.get("project_id")
            )
        except RuntimeError as e:
            raise api_error("queue_full", str(e), retryable=True, status=429)
        return store.snapshot(new)

    @app.post("/api/v1/datasets")
    def upload_dataset(body: DatasetUpload):
        raw = body.csv.encode("utf-8")
        if len(raw) > 2 * 1024 * 1024:
            raise api_error("dataset_too_large", "CSV must be at most 2 MB")
        try:
            text = raw.decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text, newline=""))
            columns = reader.fieldnames
            if (
                not columns
                or len(columns) > 100
                or any(not c or len(c) > 120 for c in columns)
                or len(set(columns)) != len(columns)
            ):
                raise ValueError("CSV must have unique, non-empty column headers")
            rows = []
            for row in reader:
                if len(rows) >= 5000:
                    raise ValueError("CSV must contain at most 5000 data rows")
                if None in row or any(v is None for v in row.values()):
                    raise ValueError("CSV rows must match the header width")
                rows.append(row)
            if not rows:
                raise ValueError("CSV must contain at least one data row")
        except (UnicodeDecodeError, csv.Error, ValueError) as e:
            raise api_error("invalid_csv", str(e))
        did = uuid.uuid4().hex
        digest = hashlib.sha256(raw).hexdigest()
        datasets = base / "datasets"
        datasets.mkdir(parents=True, exist_ok=True)
        path = datasets / (did + ".csv")
        path.write_bytes(raw)
        rec = {
            "id": did,
            "name": body.name.strip(),
            "path": str(path),
            "row_count": len(rows),
            "columns": columns,
            "sha256": digest,
        }
        if not rec["name"]:
            path.unlink(missing_ok=True)
            raise api_error("invalid_name", "Dataset name cannot be blank")
        store.add_dataset(rec)
        return {
            "dataset_id": did,
            "name": rec["name"],
            "row_count": len(rows),
            "columns": columns,
            "sha256": digest,
        }

    def public_project(project_id):
        project = store.project(project_id)
        if not project:
            raise api_error("project_not_found", "Project does not exist", status=404)
        project.pop("_plan_id", None)
        return project

    @app.get("/api/v1/projects")
    def list_projects(workspace_only: bool = False):
        return {
            "projects": [
                {k: v for k, v in p.items() if k != "_plan_id"}
                for p in store.list_projects(workspace_only=workspace_only)
            ]
        }

    @app.post("/api/v1/projects")
    def create_project(body: ProjectCreate):
        req = {
            "id": uuid.uuid4().hex,
            "title": "Choose mission direction",
            "description": "Select which evidence and recipe should drive this project.",
            "kind": "direction",
            "required": True,
            "stage_id": "spec",
            "options": [
                {
                    "id": "flood-benchmark",
                    "label": "Public flood benchmark",
                    "description": "Real hand-labelled radar evidence with event-disjoint evaluation.",
                },
                {
                    "id": "surface-water",
                    "label": "Surface water",
                    "description": "Replay the surface water fixture.",
                },
                {
                    "id": "canopy-stress",
                    "label": "Canopy stress",
                    "description": "Replay the canopy stress fixture.",
                },
                {
                    "id": "custom-csv",
                    "label": "Custom CSV",
                    "description": "Configure a user-supplied dataset.",
                },
            ],
        }
        project = store.create_project(
            uuid.uuid4().hex, body.name.strip(), body.brief.strip(), req
        )
        return public_project(project["project_id"])

    @app.get("/api/v1/projects/{project_id}")
    def get_project(project_id: str):
        return public_project(project_id)

    @app.post("/api/v1/projects/{project_id}/configure")
    def configure_project(project_id: str, spec: MissionSpec):
        p = store.project(project_id)
        if not p:
            raise api_error("project_not_found", "Project does not exist", status=404)
        if project_id in {amboseli_workflow.PROJECT_ID, trained_workflow.PROJECT_ID}:
            raise api_error(
                "registered_workflow",
                "Launch the registered Amboseli workflow directly",
                status=409,
            )
        plan = plans(spec)
        direction = next(
            (
                r
                for r in reversed(p["requests"])
                if r["kind"] == "direction" and r["answer"]
            ),
            None,
        )
        if direction and direction["answer"]["option_id"] != spec.recipe_id:
            # Reviewing a new configuration is an explicit direction revision.
            # Record a new decision rather than mutating the old answer or
            # making the recipe selector unusable before the first run.
            store.add_request(
                project_id,
                {
                    "id": uuid.uuid4().hex,
                    "title": "Revised mission direction",
                    "description": f"Mission configuration changed from {direction['answer']['option_id']} to {spec.recipe_id}.",
                    "kind": "direction",
                    "required": True,
                    "stage_id": "spec",
                    "options": [
                        {
                            "id": r["id"],
                            "label": r["name"],
                            "description": r["description"],
                        }
                        for r in RECIPES
                    ],
                },
            )
        project = store.configure_project(
            project_id, spec.model_dump(), plan["plan_id"]
        )
        return public_project(project_id)

    @app.post("/api/v1/projects/{project_id}/requests/{request_id}/answer")
    def answer_project_request(project_id: str, request_id: str, body: RequestAnswer):
        p = store.project(project_id)
        if not p:
            raise api_error("project_not_found", "Project does not exist", status=404)
        req = next((r for r in p["requests"] if r["id"] == request_id), None)
        if not req:
            raise api_error(
                "request_not_found", "Coordinator request does not exist", status=404
            )
        if body.option_id not in {x["id"] for x in req["options"]}:
            raise api_error("invalid_option", "Select one of the listed options")
        if req["status"] == "resolved":
            if req["answer"] == body.model_dump():
                return public_project(project_id)
            raise api_error(
                "request_already_resolved",
                "Resolved coordinator requests cannot be changed",
                status=409,
            )
        if req["kind"] == "dataset" and body.option_id == "configure-dataset":
            return public_project(project_id)
        updated = store.answer_request(project_id, request_id, body.model_dump())
        return public_project(project_id)

    @app.post("/api/v1/projects/{project_id}/requests")
    def add_project_request(project_id: str, body: OperatorRequest):
        if not store.project_row(project_id):
            raise api_error("project_not_found", "Project does not exist", status=404)
        if body.stage_id not in {x[0] for x in STAGES}:
            raise api_error("invalid_stage", "stage_id must match a pipeline stage")
        if any(
            not o.get("id")
            or len(o.get("id", "")) > 80
            or not o.get("label")
            or len(o.get("label", "")) > 120
            or len(o.get("description", "")) > 400
            or set(o) - {"id", "label", "description"}
            for o in body.options
        ):
            raise api_error(
                "invalid_options",
                "Option ids, labels, and descriptions exceed their limits or contain unsupported fields",
            )
        if len({o["id"] for o in body.options}) != len(body.options):
            raise api_error("invalid_options", "Option ids must be unique")
        body.options = [
            {
                "id": o["id"],
                "label": o["label"],
                "description": o.get("description", ""),
            }
            for o in body.options
        ]
        req = body.model_dump()
        req["id"] = uuid.uuid4().hex
        return public_project(store.add_request(project_id, req)["project_id"])

    @app.get("/api/v1/datasets/{dataset_id}")
    def dataset_metadata(dataset_id: str):
        row = store.dataset(dataset_id)
        if not row:
            raise api_error("dataset_not_found", "Dataset does not exist", status=404)
        return {
            "dataset_id": row["id"],
            "name": row["name"],
            "row_count": row["row_count"],
            "columns": json.loads(row["columns_json"]),
            "sha256": row["sha256"],
            "label_review": store.label_review(dataset_id),
        }

    @app.post("/api/v1/datasets/{dataset_id}/review")
    def review_labels(dataset_id: str, body: LabelReview):
        row = store.dataset(dataset_id)
        if not row:
            raise api_error("dataset_not_found", "Dataset does not exist", status=404)
        review = {
            **body.model_dump(),
            "dataset_sha256": row["sha256"],
            "status": "reviewer_attested",
            "independently_validated": False,
        }
        store.save_label_review(dataset_id, review)
        return dataset_metadata(dataset_id)

    @app.get("/api/v1/integrations")
    def integrations():
        definitions = [
            (
                "openai",
                "OpenAI",
                "OPENAI_API_KEY",
                "One senior training shortlist selection and one evidence synthesis per enabled run. OpenAI-only deployments also use it for the one explicit brief-plan call and cheap proposals. Presence only.",
            ),
            (
                "shisa",
                "Shisa",
                "SHISA_API_KEY",
                "One explicit brief-plan call plus up to three parallel training-design recommendations and three investigation proposals per enabled run. Official Shisa endpoint; presence only.",
            ),
        ]
        return {
            "hosting": {
                "provider": "huggingface_spaces"
                if os.environ.get("SPACE_ID", "").strip()
                else "local",
                "status": "running_in_space"
                if os.environ.get("SPACE_ID", "").strip()
                else "local_backend",
                "space_detected": bool(os.environ.get("SPACE_ID", "").strip()),
                "credential_required_for_local_runs": False,
                "detail": "Hosting is identified from this server process environment; provider credentials are never returned.",
            },
            "ai": __import__(
                "orbitforge.agents", fromlist=["configuration"]
            ).configuration(),
            "integrations": [
                {
                    "id": i,
                    "name": n,
                    "status": "available" if os.environ.get(env) else "missing",
                    "environment_variable": env,
                    "required": False,
                    "description": d,
                }
                for i, n, env, d in definitions
            ],
        }

    dist = (
        Path(web_dist)
        if web_dist
        else Path(__file__).resolve().parents[2] / "web" / "dist"
    )
    if dist.is_dir():
        assets = dist / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            if path.startswith("api/"):
                raise api_error("not_found", "Not found", status=404)
            candidate = (dist / path).resolve()
            if candidate.parent == dist.resolve() and candidate.is_file():
                return FileResponse(candidate)
            index = dist / "index.html"
            return FileResponse(index) if index.is_file() else Response(status_code=404)

    return app


app = create_app()
