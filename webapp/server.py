"""Baspana local web application: real model, catalog and saved valuations.

This single-user teaching application binds to loopback. It is separate from
Predas and never imports its application, databases or credentials.
"""
from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager, closing
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any, Literal
import uuid

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
DISPLAY_FX = json.loads((ROOT / "display_fx.json").read_text(encoding="utf-8"))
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


def prediction_provenance(rt):
    """Capture evidence now; saved views never consult a later runtime."""
    interval = rt.results.get("interval", {})
    return {
        "source": {
            "city": rt.metadata.get("city_kk"),
            # This verified bundle is the author's March 2026 snapshot.
            "period": "2026-03" if rt.metadata.get("snapshot") == "March 2026" else None,
            "snapshot": rt.source.get("source_snapshot"),
            "target": "asking_price_not_transaction" if rt.metadata.get("target") == "asking_price" else rt.metadata.get("target"),
            "currency": rt.metadata.get("currency"),
            "url": rt.source.get("source_page"),
            "license_declared": rt.source.get("license_declared_on_kaggle"),
            "data_sha256": rt.source.get("sanitized_sha256"),
        },
        "provenance": {
            "model_id": rt.metadata.get("model_id"),
            "inference_fingerprint": rt.metadata.get("inference_fingerprint"),
            "interval": {key: interval.get(key) for key in ("method", "calibration_n", "test_n", "nominal_coverage", "validity")},
        },
        "provenance_status": "captured",
    }


def valuation_report(item, lang):
    """A self-contained printable view of immutable saved JSON, never inference."""
    kk = lang == "kk"
    labels = {
        "report": ("Бағалау есебі", "Отчёт об оценке"),
        "print": ("Басып шығару немесе PDF сақтау үшін Ctrl+P басыңыз.", "Для печати или сохранения PDF нажмите Ctrl+P."),
        "snapshot": ("Сақталған есептің көшірмесі. Баға қайта есептелмеген.", "Копия сохранённого расчёта. Цена не пересчитывалась."),
        "price": ("Модельдің баға болжамы", "Прогноз цены модели"),
        "interval": ("Болжам аралығы", "Прогнозный интервал"),
        "unavailable": ("Есептелмеген — осы болжам үшін калибрленген аралық берілмейді.", "Не рассчитан — калиброванный интервал для этого прогноза не предоставляется."),
        "unknown": ("Сақталмаған", "Не сохранено"),
        "not_applicable": ("Қолданылмайды", "Не применяется"),
        "nominal": ("Номинал қамту", "Номинальное покрытие"),
        "empirical": ("Модель тестіндегі өлшенген қамту", "Измеренное покрытие на тесте модели"),
        "features": ("Пәтердің енгізілген сипаттамалары", "Введённые характеристики квартиры"),
        "warnings": ("Осы есептің ескертулері", "Предупреждения этого расчёта"),
        "no_warnings": ("Сақталған есепте қосымша ескерту жоқ.", "В сохранённом расчёте дополнительных предупреждений нет."),
        "comparables": ("Сақталған ұқсас ұсыныстар", "Сохранённые похожие предложения"),
        "comparison_note": ("Оқыту жиынындағы сипаттамалары жақын ұсыныстар. Бұл расталған мәмілелер немесе болжамның кепілдігі емес.", "Близкие по характеристикам предложения из обучающей выборки. Это не подтверждённые сделки и не гарантия прогноза."),
        "asking": ("Хабарландырудағы сұралған баға", "Запрашиваемая цена объявления"),
        "distance": ("Белгілер кеңістігіндегі қашықтық", "Расстояние в пространстве признаков"),
        "empty_comparables": ("Ұқсас ұсыныстар сақталмаған.", "Похожие предложения не сохранены."),
        "evidence": ("Есептің шығу тегі", "Происхождение расчёта"),
        "id": ("Есеп идентификаторы", "Идентификатор расчёта"),
        "created": ("Есептелген уақыт (UTC)", "Время расчёта (UTC)"),
        "saved": ("Сақталған уақыт (UTC)", "Время сохранения (UTC)"),
        "model": ("Модель нұсқасы", "Версия модели"),
        "fingerprint": ("Есептеу параметрлерінің хеші", "Хеш параметров вычисления"),
        "dataset_hash": ("Деректердің SHA-256 хеші", "SHA-256 данных"),
        "city": ("Қала", "Город"),
        "period": ("Дерек кезеңі", "Период данных"),
        "currency": ("Валюта", "Валюта"),
        "target": ("Нысаналы шама", "Целевая величина"),
        "source": ("Дереккөз", "Источник"),
        "license": ("Автор жариялаған лицензия", "Лицензия, указанная автором"),
        "method": ("Аралық әдісі", "Метод интервала"),
        "calibration_n": ("Калибрлеу бақылаулары", "Наблюдения калибровки"),
        "test_n": ("Тест бақылаулары", "Наблюдения теста"),
        "limits": ("Түсіндіру және қолданылу шегі", "Интерпретация и ограничения"),
        "legacy": ("Ескі жазбада деректердің шығу тегі сақталмаған. Қазіргі модельдің дереккөзі бұл есепке тағайындалмайды.", "Происхождение данных не сохранено в старой записи. Источник текущей модели не присваивается этому расчёту."),
        "asking_limit": ("Бұл мұрағаттық хабарландырудың ұсыныс бағасы; расталған мәміле құны немесе қазіргі нарықтың бағасы емес.", "Это цена предложения в архивном объявлении, а не подтверждённая стоимость сделки или оценка текущего рынка."),
        "coverage_limit": ("Қамту пайызы бағаның дәлдігі емес. Аралық жеке пәтерге кепілдік бермейді; топтық іріктеу мен тәуелді қалдықтар алмасымдылық шартын бұзуы мүмкін.", "Процент покрытия не является точностью цены. Интервал не гарантирует результат отдельной квартиры; групповая выборка и зависимые остатки могут нарушать условие обменности."),
        "scope_limit": ("Оқыту ауқымынан тыс болжам үшін аралық көрсетілмейді. Белгілердің жеке ауқымда болуы олардың бірлескен үйлесімі жақсы ұсынылғанын дәлелдемейді.", "За пределами обучающего диапазона интервал не показывается. Попадание отдельных признаков в диапазон не доказывает достаточную представленность их сочетания."),
        "advice_limit": ("Бұл оқу моделінің есебі. Нәтиже кәсіби бағалау немесе сатып алу туралы шешімнің жалғыз негізі бола алмайды.", "Это отчёт учебной модели. Результат не заменяет профессиональную оценку и не служит единственным основанием решения о покупке."),
    }

    def label(key):
        return labels[key][0 if kk else 1]

    def e(value):
        return escape(str(value), quote=True)

    def shown(value):
        return e(label("unknown") if value is None or value == "" else value)

    def number(value, decimals=None, grouped=True):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return shown(value)
        if decimals is None:
            raw = str(int(value)) if float(value).is_integer() else format(Decimal(str(value)), "f")
            whole, dot, fraction = raw.partition(".")
            whole_display = f"{int(whole):,}".replace(",", "\u00a0") if grouped else whole
            return e(whole_display + ("," + fraction if dot else ""))
        return e(f"{value:,.{decimals}f}".replace(",", "\u00a0").replace(".", ","))

    def money(value):
        return number(value / DISPLAY_FX["kzt_per_usd"], 2) + " USD" if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else shown(value)

    def percent(value):
        return number(100 * value, 2) + "%" if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else shown(value)

    def feature_rows(features):
        rows = []
        for key in NUMERIC + CATEGORICAL:
            value = features.get(key)
            if key in CATEGORICAL:
                if value == "Не указано":
                    value = "Көрсетілмеген" if kk else value
                elif key == "district" and value == "Астана":
                    value = "Аудан көрсетілмеген" if kk else "Район не указан"
                elif kk and isinstance(value, str):
                    value = CATEGORY_KK.get(value, value)
                display = shown(value)
            else:
                display = number(value, grouped=key != "year_of_construction") + (" м²" if key == "area_m2" and value is not None else "")
            rows.append(f"<tr><th scope='row'>{e(LABELS[key][0 if kk else 1])}</th><td>{display}</td></tr>")
        return "".join(rows)

    def evidence_row(key, value):
        return f"<tr><th scope='row'>{e(label(key))}</th><td>{shown(value)}</td></tr>"

    prediction = item.get("prediction") or {}
    source = item.get("source") or {}
    provenance = item.get("provenance") or {}
    interval_evidence = provenance.get("interval") or {}
    low, high = prediction.get("interval80_low_kzt"), prediction.get("interval80_high_kzt")
    interval_text = f"{money(low)} – {money(high)}" if low is not None and high is not None else e(label("unavailable"))
    nominal_text = e(label("not_applicable")) if prediction.get("nominal_coverage") is None and item.get("provenance_status") == "captured" else percent(prediction.get("nominal_coverage"))
    warning_items = []
    for warning in item.get("warnings", []):
        if isinstance(warning, dict):
            message = warning.get(f"message_{lang}") or warning.get("code") or label("unknown")
        else:
            message = warning
        warning_items.append(f"<li>{e(message)}</li>")
    warnings_html = "<ul>" + "".join(warning_items) + "</ul>" if warning_items else f"<p>{e(label('no_warnings'))}</p>"
    comparable_html = []
    for comparable in item.get("comparables", []):
        comparable_html.append(f"<article class='comparable'><h3>{shown(comparable.get('id'))}</h3>"
                               f"<p><strong>{e(label('asking'))}: {money(comparable.get('price_kzt'))}</strong></p>"
                               f"<table><tbody>{feature_rows(comparable.get('features') or {})}</tbody></table>"
                               f"<p class='muted'>{e(label('distance'))}: {number(comparable.get('distance'), 4)}</p></article>")
    comparisons = "".join(comparable_html) if comparable_html else f"<p>{e(label('empty_comparables'))}</p>"
    period = source.get("period")
    if period == "2026-03":
        period = "2026 жылғы наурыз (2026-03)" if kk else "Март 2026 года (2026-03)"
    target = label("asking") if source.get("target") == "asking_price_not_transaction" else source.get("target")
    evidence = "".join(evidence_row(key, value) for key, value in (
        ("id", item.get("id")), ("created", item.get("created_at")), ("saved", item.get("saved_at")),
        ("model", item.get("model_version")), ("fingerprint", provenance.get("inference_fingerprint")),
        ("city", source.get("city")), ("period", period), ("currency", source.get("currency")),
        ("target", target), ("source", source.get("url")), ("license", source.get("license_declared")),
        ("dataset_hash", source.get("data_sha256")), ("method", interval_evidence.get("method")),
        ("calibration_n", interval_evidence.get("calibration_n")), ("test_n", interval_evidence.get("test_n")),
    ))
    legacy = f"<p class='notice'>{e(label('legacy'))}</p>" if item.get("provenance_status") == "legacy_missing" else ""
    limitation_keys = ["coverage_limit", "scope_limit", "advice_limit"]
    if source.get("target") == "asking_price_not_transaction":
        limitation_keys.insert(0, "asking_limit")
    limits = "".join(f"<li>{e(label(key))}</li>" for key in limitation_keys)
    title = item.get("title") or label("report")
    return f"""<!doctype html>
<html lang='{lang}'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>
<title>{e(title)} — Baspana</title><style>
@page {{ size: A4; margin: 18mm 16mm; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #f7f8fb; color: #172239; font: 16px/1.55 Arial, sans-serif; }}
main {{ max-width: 210mm; margin: 24px auto; padding: 18mm 16mm; background: white; }}
header {{ border-bottom: 2px solid #2563eb; padding-bottom: 18px; margin-bottom: 24px; }}
.brand {{ font-size: 14px; font-weight: 700; letter-spacing: .15em; color: #2563eb; }}
h1 {{ font-size: 28px; line-height: 1.25; margin: 12px 0; overflow-wrap: anywhere; }}
h2 {{ font-size: 18px; margin: 28px 0 12px; break-after: avoid; }}
h3 {{ font-size: 14px; margin: 14px 0 8px; overflow-wrap: anywhere; }}
p {{ margin: 8px 0; }} .muted {{ color: #65758b; font-size: 14px; }}
.print-help {{ max-width: 210mm; margin: 20px auto 0; padding: 0 16mm; font-size: 14px; }}
.price {{ font-size: 32px; font-weight: 700; margin: 4px 0 16px; font-variant-numeric: tabular-nums; }}
.summary {{ border-bottom: 1px solid #e5e9f1; padding-bottom: 18px; }}
.notice {{ border-left: 3px solid #98611d; padding-left: 12px; }}
table {{ width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 14px; table-layout: fixed; }}
th, td {{ border-bottom: 1px solid #e5e9f1; padding: 7px 9px; text-align: left; vertical-align: top; overflow-wrap: anywhere; }}
th {{ width: 43%; font-weight: 500; color: #52657e; }} tr {{ break-inside: avoid; }}
ul {{ padding-left: 20px; }} li {{ margin: 7px 0; }}
.comparables {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
.comparable {{ break-inside: avoid; border-top: 1px solid #e5e9f1; padding-top: 8px; min-width: 0; }}
footer {{ margin-top: 24px; border-top: 1px solid #e5e9f1; padding-top: 12px; overflow-wrap: anywhere; }}
@media screen and (max-width: 600px) {{ main {{ margin: 0; padding: 24px 16px; }}
.print-help {{ margin: 0; padding: 16px; }} .price {{ font-size: 28px; overflow-wrap: anywhere; }} }}
@media print {{ body {{ background: white; font-size: 10pt; }} main {{ max-width: none; margin: 0; padding: 0; }}
.print-help {{ display: none; }} h1 {{ font-size: 22pt; }} .price {{ font-size: 24pt; }}
table {{ font-size: 9pt; }} h2 {{ font-size: 13pt; }} .muted {{ font-size: 9pt; }} p, li {{ orphans: 3; widows: 3; }}
.comparables-section, .evidence-section {{ break-before: page; }}
.comparables-section h2, .evidence-section h2 {{ margin-top: 0; }}
.comparables {{ grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4mm; align-items: start; }}
.comparable {{ font-size: 9pt; line-height: 1.35; }} .comparable h3 {{ font-size: 9pt; margin-top: 8px; }}
.comparable table {{ font-size: 9pt; line-height: 1.35; }} .comparable th, .comparable td {{ padding: 5px 3px; }}
.comparable th {{ width: 48%; }} .comparable .muted {{ line-height: 1.35; }}
.evidence-section table {{ line-height: 1.35; }} .evidence-section th, .evidence-section td {{ padding: 4px 7px; }}
.limits-section {{ break-inside: avoid; font-size: 9pt; line-height: 1.4; }}
.limits-section h2 {{ margin-top: 18px; }} .limits-section li {{ margin: 5px 0; }}
}}
</style></head><body><p class='print-help'>{e(label('print'))}</p><main>
<header><div class='brand'>BASPANA</div><h1>{e(title)}</h1><p>{e(label('report'))}</p><p class='muted'>{e(label('snapshot'))}</p><p class='muted'>USD · 1 USD = {e(DISPLAY_FX['kzt_per_usd'])} KZT · {e(DISPLAY_FX['date'])} · NBK · {e(DISPLAY_FX['source'])}</p></header>
<section class='summary'><p>{e(label('price'))}</p><div class='price'>{money(prediction.get('price_kzt'))}</div>
<p><strong>{e(label('interval'))}:</strong> {interval_text}</p>
<p>{e(label('nominal'))}: {nominal_text}</p>
<p>{e(label('empirical'))}: {percent(prediction.get('empirical_coverage'))}</p></section>
<section><h2>{e(label('features'))}</h2><table><tbody>{feature_rows(item.get('features') or {})}</tbody></table></section>
<section><h2>{e(label('warnings'))}</h2>{warnings_html}</section>
<section class='comparables-section'><h2>{e(label('comparables'))}</h2><p class='muted'>{e(label('comparison_note'))}</p><div class='comparables'>{comparisons}</div></section>
<section class='evidence-section'><h2>{e(label('evidence'))}</h2>{legacy}<table><tbody>{evidence}</tbody></table></section>
<section class='limits-section'><h2>{e(label('limits'))}</h2><ul>{limits}</ul></section>
<footer class='muted'>Baspana · {shown(item.get('id'))}</footer></main></body></html>"""


def verify_bundle(root, predictor, metadata, results, dale, source, artifact_dir=None):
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
        actual = hashlib.sha256(((artifact_dir or root / "artifacts") / filename).read_bytes()).hexdigest()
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
        self.artifact_dir = ROOT / "artifacts"
        selection = {}
        self.cross_validation = None
        self.error_analysis = None
        active = ROOT / "active_model.json"
        if active.exists():
            selection = read_json(active)
            relative = Path(selection["artifact_dir"])
            candidate = (ROOT / relative).resolve()
            if relative.is_absolute() or not candidate.is_relative_to(ROOT.resolve()):
                raise RuntimeError("Active model must be inside the application bundle")
            actual = hashlib.sha256((candidate / "results.json").read_bytes()).hexdigest()
            if actual != selection.get("results_sha256"):
                raise RuntimeError("Active research checksum mismatch")
            self.artifact_dir = candidate
        self.metadata = read_json(self.artifact_dir / "metadata.json")
        if self.metadata.get("checkpoint_format") == 2:
            from ml.deep_predictor import load_deep_model as load_model
        else:
            from ml.predictor import load_model
        self.predictor = load_model(self.artifact_dir / "model.pt")
        self.results = read_json(self.artifact_dir / "results.json")
        self.dale = read_json(self.artifact_dir / "dale.json")
        self.source = read_json(ROOT / "data/metadata.json")
        verify_bundle(ROOT, self.predictor, self.metadata, self.results, self.dale, self.source, self.artifact_dir)
        if self.metadata.get("checkpoint_format") == 2:
            path = self.artifact_dir / "error_analysis.json"
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.results["artifact_sha256"].get(path.name):
                raise RuntimeError("Error analysis checksum mismatch")
            self.error_analysis = read_json(path)
        if selection.get("cross_validation"):
            evidence = selection["cross_validation"]
            relative = Path(evidence["results_file"])
            path = (ROOT / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(ROOT.resolve()):
                raise RuntimeError("CV results must be inside the application bundle")
            if hashlib.sha256(path.read_bytes()).hexdigest() != evidence.get("results_sha256"):
                raise RuntimeError("CV research checksum mismatch")
            cv = read_json(path)
            protocol = read_json(path.parent / "protocol.json")
            digest = hashlib.sha256(json.dumps(protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if cv.get("protocol_hash") != digest or protocol.get("parent_protocol_hash") != self.results.get("protocol_hash"):
                raise RuntimeError("CV evidence does not match the active experiment")
            if cv.get("used_for_deployment_selection") is not False or len(cv.get("runs", [])) != 30:
                raise RuntimeError("CV evidence is incomplete or changed the deployment selection")
            self.cross_validation = {key: cv[key] for key in ("protocol_hash", "pool_rows", "outer_folds", "neural_seeds", "summary", "used_for_deployment_selection")}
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


def create_app(storage: Path | None = None, runtime_factory=Runtime, photo_predictor_factory=None,
               rag_retriever_factory=None, rag_generator_factory=None):
    storage = Path(storage or os.environ.get("BASPANA_DATABASE", str(ROOT / ".cache/baspana.sqlite")))
    sessions: dict[str, tuple[str, float]] = {}
    session_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        initialize_database(storage)
        app.state.runtime = runtime_factory()
        try:
            yield
        finally:
            app.state.rag_close()

    app = FastAPI(title="Baspana", version="1.0.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    from photo_api import PhotoBodyLimit, photo_router
    app.add_middleware(PhotoBodyLimit)
    app.include_router(photo_router(ROOT / 'artifacts_photo_20261125', photo_predictor_factory))
    from rag_api import rag_router
    assistant_router = rag_router(ROOT, rag_retriever_factory, rag_generator_factory)
    app.state.rag_close = assistant_router.rag_close
    app.include_router(assistant_router)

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
                photo_upload = request.url.path == '/api/photo/predict'
                expected_type = 'multipart/form-data' if photo_upload else 'application/json'
                if request.headers.get("content-type", "").split(";")[0] != expected_type:
                    return JSONResponse({"detail": "JSON_REQUIRED"}, status_code=415)
                if not photo_upload and len(await request.body()) > 32768:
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
        connection.create_function("casefold_contains", 2, lambda value, query: query.casefold() in (value or "").casefold(), deterministic=True)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def get_saved(row):
        result = json.loads(row["result_json"])
        if not isinstance(result.get("source"), dict) or not isinstance(result.get("provenance"), dict):
            result["provenance_status"] = "legacy_missing"
            result.setdefault("source", None)
            result.setdefault("provenance", None)
        return {**result, "title": row["title"] or "", "saved_at": row["saved_at"]}

    def saved_record(prediction_id):
        with db() as conn:
            row = conn.execute("SELECT * FROM predictions WHERE id=? AND saved_at IS NOT NULL", (prediction_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "VALUATION_NOT_FOUND")
        return get_saved(row)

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
                  "warnings": warnings, "comparables": rt.comparables(body.features), "model_version": rt.metadata["model_id"],
                  **prediction_provenance(rt)}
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
    def history(request: Request, page: int = Query(default=1, ge=1), page_size: int = Query(default=20, ge=1, le=100),
                q: str = Query(default="", max_length=120),
                sort: Literal["newest", "oldest", "price_asc", "price_desc"] = "newest"):
        if set(request.query_params) - {"page", "page_size", "q", "sort"} or any(ord(char) < 32 for char in q):
            raise HTTPException(422, "INVALID_HISTORY_QUERY")
        ordering = {
            "newest": "saved_at DESC, id ASC", "oldest": "saved_at ASC, id ASC",
            "price_asc": "CAST(json_extract(result_json, '$.prediction.price_kzt') AS REAL) ASC, id ASC",
            "price_desc": "CAST(json_extract(result_json, '$.prediction.price_kzt') AS REAL) DESC, id ASC",
        }[sort]
        where = "saved_at IS NOT NULL AND casefold_contains(title, ?)"
        with db() as conn:
            # Keep count and page on one read snapshot during concurrent saves.
            conn.execute("BEGIN")
            total = conn.execute(f"SELECT count(*) FROM predictions WHERE {where}", (q,)).fetchone()[0]
            offset = (page - 1) * page_size
            rows = conn.execute(f"SELECT * FROM predictions WHERE {where} ORDER BY {ordering} LIMIT ? OFFSET ?",
                                (q, page_size, offset)).fetchall() if offset < total else []
        return {"items": [get_saved(row) for row in rows], "total": total, "page": page, "page_size": page_size}

    @app.get("/api/valuations/{prediction_id}")
    def valuation_detail(prediction_id: str):
        return saved_record(prediction_id)

    @app.get("/api/valuations/{prediction_id}/report", response_class=HTMLResponse)
    def report(prediction_id: str, lang: Literal["kk", "ru"] = "kk"):
        item = saved_record(prediction_id)
        return HTMLResponse(valuation_report(item, lang), headers={
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            "Content-Disposition": "inline",
        })

    @app.get("/api/valuations/{prediction_id}/export")
    def export(prediction_id: str):
        item = saved_record(prediction_id)
        # The UUID representation makes the header safe even for legacy IDs.
        filename_id = hashlib.sha256(prediction_id.encode()).hexdigest()[:20]
        try:
            filename_id = str(uuid.UUID(prediction_id))
        except ValueError:
            pass
        return Response(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="baspana-{filename_id}.json"'})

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
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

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
            "model": {"version": rt.metadata["model_id"], "metric_key": results.get("primary_metric_key", "mlp"),
                      "name": rt.metadata.get("model_name", "MLP"),
                      "architecture": rt.metadata.get("architecture", []), "epochs": training.get("epochs_executed"),
                      "best_epoch": training.get("best_epoch"), "parameters": training.get("parameter_count")},
            "deep_learning": results.get("deep_learning"),
            "cross_validation": rt.cross_validation,
            "error_analysis": rt.error_analysis,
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
