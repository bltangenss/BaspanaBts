"""Baspana local web application: real model, catalog and saved valuations.

This single-user teaching application binds to loopback. It is separate from
Predas and never imports its application, databases or credentials.
"""
from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager, closing
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any
import uuid

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
ALLOWED_ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in (8765, 5178, int(os.environ.get("BASPANA_PORT", "8765")))}
NUMERIC = ["area_m2", "rooms", "current_floor", "total_floors", "year_of_construction"]
CATEGORICAL = ["district", "building_type", "apartment_condition"]
ALIASES = {"current_floor": "floor", "year_of_construction": "year_built", "apartment_condition": "condition"}
LABELS = {
    "area_m2": ("Жалпы ауданы", "Общая площадь", "м²"),
    "rooms": ("Бөлме саны", "Количество комнат", ""),
    "current_floor": ("Қабат", "Этаж", ""),
    "total_floors": ("Үйдегі қабат саны", "Этажность дома", ""),
    "year_of_construction": ("Салынған жылы", "Год постройки", ""),
    "district": ("Аудан", "Район", ""),
    "building_type": ("Үйдің түрі", "Тип дома", ""),
    "apartment_condition": ("Пәтердің жағдайы", "Состояние квартиры", ""),
}
CATEGORY_KK = {
    "Астана, Алматы р-н": "Алматы ауданы",
    "Астана, Есильский р-н": "Есіл ауданы",
    "Астана, Нура р-н": "Нұра ауданы",
    "Астана, Сарайшык р-н": "Сарайшық ауданы",
    "Астана, Сарыарка р-н": "Сарыарқа ауданы",
    "Астана, р-н Байконур": "Байқоңыр ауданы",
    "иной": "Басқа",
    "кирпичный": "Кірпіш",
    "монолитный": "Монолит",
    "панельный": "Панель",
    "не новый, но аккуратный ремонт": "Бұрын жөнделген, ұқыпты",
    "свежий ремонт": "Жаңа жөнделген",
    "свободная планировка": "Еркін жоспарлау",
    "требует ремонта": "Жөндеуді қажет етеді",
    "черновая отделка": "Бастапқы әрлеу",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def finite_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def verify_bundle(root, predictor, metadata, results, dale, source):
    """Refuse mixed or accidentally edited inference/research artifacts."""
    if metadata != predictor.metadata or source != metadata["source"]:
        raise RuntimeError("Baspana metadata does not match the loaded checkpoint")
    if any(item.get("model_id") != metadata["model_id"] for item in (results, dale)):
        raise RuntimeError("Baspana artifacts belong to different model versions")
    for key in ("metrics", "interval", "split", "training"):
        if results[key] != metadata[key]:
            raise RuntimeError(f"Baspana research does not match checkpoint: {key}")
    data_hash = hashlib.sha256((root / "data/data.csv").read_bytes()).hexdigest()
    if data_hash != results["data_sha256"] or data_hash != source["sanitized_sha256"]:
        raise RuntimeError("Baspana dataset checksum mismatch")
    for filename in ("model.pt", "metadata.json", "predictions.csv", "calibration_predictions.csv", "split_indices.json", "dale.json"):
        actual = hashlib.sha256((root / "artifacts" / filename).read_bytes()).hexdigest()
        if actual != results["artifact_sha256"].get(filename):
            raise RuntimeError(f"Baspana artifact checksum mismatch: {filename}")


class PredictionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any]


class SaveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction_id: str = Field(min_length=1, max_length=64)
    title: str = Field(default="", max_length=120)


class Runtime:
    def __init__(self):
        from ml.predictor import load_model
        self.predictor = load_model(ROOT / "artifacts/model.pt")
        self.metadata = read_json(ROOT / "artifacts/metadata.json")
        self.results = read_json(ROOT / "artifacts/results.json")
        self.dale = read_json(ROOT / "artifacts/dale.json")
        self.source = read_json(ROOT / "data/metadata.json")
        verify_bundle(ROOT, self.predictor, self.metadata, self.results, self.dale, self.source)
        path = ROOT / "data/data.csv"
        self.records = []
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                features = {}
                for key in NUMERIC:
                    value = row.get(key, row.get(ALIASES.get(key, key)))
                    features[key] = None if value in (None, "", "null") else float(value)
                    if key != "area_m2" and features[key] is not None:
                        features[key] = int(features[key])
                for key in CATEGORICAL:
                    features[key] = row.get(key, row.get(ALIASES.get(key, key), ""))
                self.records.append({"id": str(row.get("id", row.get("source_id"))), "features": features,
                                     "price_kzt": float(row.get("price_kzt", row.get("price")))})
        self.by_id = {item["id"]: item for item in self.records}
        training_ids = set(map(str, self.metadata["training_ids"]))
        self.comparable_records = [item for item in self.records if item["id"] in training_ids]
        if not self.comparable_records:
            raise RuntimeError("Training reference is unavailable")
        self.comparable_vectors = self.predictor.transform_rows([item["features"] for item in self.comparable_records])

    def comparables(self, features):
        vector = self.predictor.transform_rows([features])[0]
        distance = np.mean((self.comparable_vectors - vector) ** 2, axis=1)
        indices = np.argsort(distance, kind="stable")[:3]
        return [{**self.comparable_records[int(index)], "distance": float(np.sqrt(distance[index]))} for index in indices]


def initialize_database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_version(version INTEGER NOT NULL)")
        version = conn.execute("SELECT version FROM schema_version").fetchall()
        if version and version != [(1,)]:
            raise RuntimeError("Unsupported Baspana storage version")
        if not version:
            conn.execute("INSERT INTO schema_version VALUES(1)")
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, idempotency_key TEXT UNIQUE,
            payload_hash TEXT NOT NULL, result_json TEXT NOT NULL,
            title TEXT, saved_at TEXT)
        """)


def create_app(storage: Path | None = None, runtime_factory=Runtime):
    storage = Path(storage or os.environ.get("BASPANA_DATABASE", str(ROOT / ".cache/baspana.sqlite")))
    sessions: dict[str, tuple[str, float]] = {}
    session_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        initialize_database(storage)
        app.state.runtime = runtime_factory()
        yield

    app = FastAPI(title="Baspana", version="1.0.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.middleware("http")
    async def protect_local_writes(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "CROSS_SITE_REQUEST"}, status_code=403)
            origin = request.headers.get("origin")
            if origin and origin not in ALLOWED_ORIGINS:
                return JSONResponse({"detail": "ORIGIN_NOT_ALLOWED"}, status_code=403)
            if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                cookie = request.cookies.get("baspana_session", "")
                with session_lock:
                    state = sessions.get(cookie)
                token = request.headers.get("x-csrf-token", "")
                if not state or state[1] < time.time() or not secrets.compare_digest(token, state[0]):
                    return JSONResponse({"detail": "SESSION_EXPIRED"}, status_code=403)
                if not origin:
                    return JSONResponse({"detail": "ORIGIN_REQUIRED"}, status_code=403)
                if request.headers.get("content-type", "").split(";")[0] != "application/json":
                    return JSONResponse({"detail": "JSON_REQUIRED"}, status_code=415)
                if len(await request.body()) > 32768:
                    return JSONResponse({"detail": "REQUEST_TOO_LARGE"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def runtime():
        return app.state.runtime

    @contextmanager
    def db():
        connection = sqlite3.connect(storage, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def get_saved(row):
        result = json.loads(row["result_json"])
        return {**result, "title": row["title"] or "", "saved_at": row["saved_at"]}

    @app.get("/api/health")
    def health():
        return {"status": "ready", "model": runtime().metadata["model_id"]}

    @app.get("/api/session")
    def session(request: Request, response: Response):
        cookie = request.cookies.get("baspana_session", "")
        with session_lock:
            now = time.time()
            for key, value in list(sessions.items()):
                if value[1] < now:
                    sessions.pop(key, None)
            existing = sessions.get(cookie)
            if existing:
                token = existing[0]
            else:
                cookie, token = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
                sessions[cookie] = (token, now + 43200)
        response.set_cookie("baspana_session", cookie, httponly=True, samesite="strict", max_age=43200, path="/api")
        return {"csrf_token": token}

    @app.get("/api/meta")
    def meta():
        rt = runtime()
        features = []
        for field in rt.metadata["features"]:
            field = dict(field)
            key = field["name"]
            if field["type"] == "category":
                field["type"] = "select"
            label_kk, label_ru, unit = LABELS[key]
            field.update(label_kk=label_kk, label_ru=label_ru, unit=unit,
                         step=0.1 if key == "area_m2" else 1, group="main" if key in ("area_m2", "rooms", "district") else "details")
            field.setdefault("required", True)
            if field["type"] == "select":
                def option_label(option):
                    if isinstance(option, dict):
                        return option
                    if option == "Не указано":
                        return {"value": option, "label_kk": "Көрсетілмеген", "label_ru": "Не указано"}
                    if key == "district" and option == "Астана":
                        return {"value": option, "label_kk": "Аудан көрсетілмеген", "label_ru": "Район не указан"}
                    return {"value": option, "label_kk": CATEGORY_KK.get(option, option), "label_ru": option}
                field["options"] = [option_label(option) for option in field["options"]]
            features.append(field)
        return {"app_name": "Baspana", "dataset": {
            "title": "Astana real estate", "country": "Kazakhstan", "city": "Астана", "currency": "KZT",
            "count": len(rt.records), "period": "2026-03", "source_url": "https://www.kaggle.com/datasets/turarr/astana-real-estate-dataset",
            "license": "CC0 Public Domain", "target_label_kk": "Хабарландырудағы баға", "target_label_ru": "Цена объявления",
            "description_kk": "Астана пәтерлері · 2026 жылғы наурыздағы ашық хабарландырулар",
            "description_ru": "Квартиры Астаны · открытые объявления за март 2026 года"},
            "features": features, "stats": {"count": len(rt.records), "median_price_kzt": float(np.median([r["price_kzt"] for r in rt.records])),
                "median_area_m2": float(np.median([r["features"]["area_m2"] for r in rt.records])),
                "district_count": len({r["features"]["district"] for r in rt.records if r["features"]["district"] not in ("Астана", "Не указано", "")})},
            "model": {"version": rt.metadata["model_id"], "architecture": rt.metadata.get("architecture", []), "ready": True}}

    @app.get("/api/properties")
    def properties(page: int = 1, page_size: int = 12, district: str = "", rooms: int | None = None,
                   min_area: float | None = None, max_area: float | None = None, sort: str = "price_asc"):
        if page < 1 or not 1 <= page_size <= 60 or sort not in {"price_asc", "price_desc", "area_asc", "area_desc"}:
            raise HTTPException(422, "INVALID_FILTER")
        if any(value is not None and (not math.isfinite(value) or value < 0) for value in (min_area, max_area)):
            raise HTTPException(422, "INVALID_AREA")
        if min_area is not None and max_area is not None and min_area > max_area:
            raise HTTPException(422, "INVALID_AREA_RANGE")
        items = [r for r in runtime().records if (not district or r["features"]["district"] == district)
                 and (rooms is None or r["features"]["rooms"] == rooms)
                 and (min_area is None or r["features"]["area_m2"] >= min_area)
                 and (max_area is None or r["features"]["area_m2"] <= max_area)]
        items.sort(key=lambda r: (r["price_kzt"] if sort.startswith("price") else r["features"]["area_m2"], r["id"]), reverse=sort.endswith("desc"))
        return {"items": items[(page - 1) * page_size:page * page_size], "total": len(items), "page": page, "page_size": page_size}

    @app.get("/api/properties/{property_id}")
    def property_detail(property_id: str):
        item = runtime().by_id.get(property_id)
        if item is None:
            raise HTTPException(404, "PROPERTY_NOT_FOUND")
        return item

    @app.post("/api/predict")
    def predict(body: PredictionBody, request: Request):
        if set(body.features) != set(NUMERIC + CATEGORICAL):
            raise HTTPException(422, "FEATURE_SCHEMA_MISMATCH")
        for key, value in body.features.items():
            if key in NUMERIC:
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise HTTPException(422, f"INVALID_FEATURE:{key}")
            elif not isinstance(value, str) or len(value) > 100:
                raise HTTPException(422, f"INVALID_FEATURE:{key}")
        payload_hash = hashlib.sha256(finite_json(dict(sorted(body.features.items()))).encode()).hexdigest()
        idem = request.headers.get("idempotency-key")
        if idem is not None and (not 8 <= len(idem) <= 100 or not idem.isascii()):
            raise HTTPException(422, "INVALID_IDEMPOTENCY_KEY")
        if idem:
            with db() as conn:
                prior = conn.execute("SELECT * FROM predictions WHERE idempotency_key=?", (idem,)).fetchone()
            if prior:
                if prior["payload_hash"] != payload_hash:
                    raise HTTPException(409, "IDEMPOTENCY_CONFLICT")
                return get_saved(prior)
        rt = runtime()
        try:
            measured = rt.predictor.predict_one(body.features)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)[:300]) from None
        warnings = []
        for warning in measured.get("warnings", []):
            if isinstance(warning, dict):
                warnings.append(warning)
            else:
                feature = str(warning).removeprefix("outside_training_range:")
                if feature in LABELS:
                    warnings.append({"code": "OUTSIDE_TRAINING_RANGE", "message_kk": f"«{LABELS[feature][0]}» оқыту деректерінің ауқымынан тыс. Болжам аралығы көрсетілмейді.",
                                     "message_ru": f"«{LABELS[feature][1]}» за пределами обучающих данных. Интервал прогноза не показывается."})
                elif warning == "outside_target_scope":
                    warnings.append({"code": "OUTSIDE_TARGET_SCOPE",
                                     "message_kk": "Болжанған баға зерттелген баға ауқымынан тыс. Болжам аралығы көрсетілмейді.",
                                     "message_ru": "Прогноз выходит за исследованный диапазон цен. Интервал не рассчитан."})
                else:
                    warnings.append({"code": "MODEL_WARNING", "message_kk": str(warning), "message_ru": str(warning)})
        interval = rt.results.get("interval", {})
        result = {"id": str(uuid.uuid4()), "created_at": utc_now(), "features": body.features,
                  "prediction": {"price_kzt": float(measured["price_kzt"]),
                                 "interval80_low_kzt": float(measured["interval80_low_kzt"]) if measured["interval80_low_kzt"] is not None else None,
                                 "interval80_high_kzt": float(measured["interval80_high_kzt"]) if measured["interval80_high_kzt"] is not None else None,
                                 "nominal_coverage": .8 if measured["interval80_low_kzt"] is not None else None, "empirical_coverage": interval.get("test_coverage")},
                  "warnings": warnings, "comparables": rt.comparables(body.features), "model_version": rt.metadata["model_id"]}
        encoded = finite_json(result)
        with db() as conn:
            conn.execute("INSERT OR IGNORE INTO predictions(id,created_at,idempotency_key,payload_hash,result_json) VALUES(?,?,?,?,?)",
                         (result["id"], result["created_at"], idem, payload_hash, encoded))
            if idem:
                prior = conn.execute("SELECT * FROM predictions WHERE idempotency_key=?", (idem,)).fetchone()
                if prior["payload_hash"] != payload_hash:
                    raise HTTPException(409, "IDEMPOTENCY_CONFLICT")
                return get_saved(prior)
        return result

    @app.post("/api/valuations")
    def save(body: SaveBody):
        title = body.title.strip()
        if any(ord(c) < 32 for c in title):
            raise HTTPException(422, "INVALID_TITLE")
        with db() as conn:
            row = conn.execute("SELECT * FROM predictions WHERE id=?", (body.prediction_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "PREDICTION_NOT_FOUND")
            conn.execute("UPDATE predictions SET title=?,saved_at=? WHERE id=? AND saved_at IS NULL", (title, utc_now(), body.prediction_id))
            row = conn.execute("SELECT * FROM predictions WHERE id=?", (body.prediction_id,)).fetchone()
            if row["title"] != title:
                raise HTTPException(409, "SAVED_TITLE_CONFLICT")
        return get_saved(row)

    @app.get("/api/valuations")
    def history():
        with db() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE saved_at IS NOT NULL ORDER BY saved_at DESC LIMIT 200").fetchall()
            total = conn.execute("SELECT count(*) FROM predictions WHERE saved_at IS NOT NULL").fetchone()[0]
        return {"items": [get_saved(row) for row in rows], "total": total}

    @app.get("/api/valuations/{prediction_id}/export")
    def export(prediction_id: str):
        with db() as conn:
            row = conn.execute("SELECT * FROM predictions WHERE id=? AND saved_at IS NOT NULL", (prediction_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "VALUATION_NOT_FOUND")
        item = get_saved(row)
        item["source"] = {"city": "Астана", "period": "2026-03", "target": "asking_price_not_transaction", "currency": "KZT"}
        return Response(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="baspana-{row["id"]}.json"'})

    @app.get("/api/research")
    def research():
        return research_response(runtime())

    dist = ROOT / "frontend/dist"
    if (dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/favicon.svg")
    def favicon():
        return FileResponse(dist / "favicon.svg", media_type="image/svg+xml")

    @app.get("/")
    def index():
        if not (dist / "index.html").exists():
            return JSONResponse({"detail": "Build frontend or open http://127.0.0.1:5178"}, status_code=503)
        return FileResponse(dist / "index.html")

    return app


def research_response(rt):
    results = rt.results
    metrics = []
    for name, row in results["metrics"].items():
        metrics.append({"model": name, "mae_kzt": row["mae_kzt"], "rmse_kzt": row["rmse_kzt"], "r2": row["r2"], "mape": row.get("mape")})
    dale_source = rt.dale.get("features", rt.dale)
    curves = [{"feature": name, "label_kk": LABELS[name][0], "label_ru": LABELS[name][1],
               "edges": item["edges"], "effects": item.get("effects", item.get("centered_effect_edges_kzt")),
               "counts": item["counts"], "status": item["status"]} for name, item in dale_source.items() if name in LABELS]
    split = results.get("split", {})
    training = results.get("training", {})
    interval = results.get("interval", {})
    return {"metrics": metrics, "split": {name: split.get(name, {}).get("n", split.get(name)) if isinstance(split.get(name), dict) else split.get(name) for name in ("train", "validation", "calibration", "test")}
            | {"method": split.get("method", "grouped random split")},
            "model": {"architecture": rt.metadata.get("architecture", []), "epochs": training.get("epochs_executed"),
                      "best_epoch": training.get("best_epoch"), "parameters": training.get("parameter_count")},
            "coverage": {"nominal": .8, "empirical": interval.get("test_coverage")}, "dale": curves,
            "data_quality": {"input_rows": rt.source.get("raw_rows"), "accepted_rows": len(rt.records),
                             "excluded_rows": rt.source.get("total_excluded_rows"),
                             "notes_kk": ["«Бастап» бағалары, жетіспейтін сандық белгілер және қайталанатын хабарландырулар алынып тасталды.", "Аудандар бастапқы деректен алынды. Белгісіз санаттар ашық көрсетілген."],
                             "notes_ru": ["Исключены цены «от», пропуски числовых признаков и повторные объявления.", "Районы восстановлены из исходных данных. Неизвестные категории показаны явно."]},
            "limitations_kk": ["2026 жылғы наурыздағы хабарландыру бағалары. Сатып алу мәмілесінің бағасы емес.",
                               "Кездейсоқ бөлу болашақ кезеңдегі немесе басқа қаладағы сапаны дәлелдемейді.",
                               "DALE модельдің орташа әсерін сипаттайды, себеп-салдар байланысын емес.",
                               "80% аралық жекелеген пәтер үшін кепілдік бермейді."],
            "limitations_ru": ["Цены объявлений за март 2026 года, а не цены совершённых сделок.",
                               "Случайное разбиение не подтверждает точность в будущем или другом городе.",
                               "DALE описывает средний эффект в модели, а не причинную связь.",
                               "80% интервал не является гарантией для отдельной квартиры."]}


app = create_app()
