from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import sqlite3
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import ROOT, Runtime, create_app, verify_bundle


class WebApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Runtime()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.storage = Path(self.temp.name) / "test.sqlite"
        self.client = TestClient(create_app(self.storage, lambda: self.runtime))
        self.client.__enter__()
        token = self.client.get("/api/session").json()["csrf_token"]
        self.headers = {"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": token}
        self.features = self.runtime.comparable_records[0]["features"].copy()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def predict(self, features=None, key=None):
        headers = {**self.headers, **({"Idempotency-Key": key} if key else {})}
        return self.client.post("/api/predict", json={"features": features or self.features}, headers=headers)

    def count(self):
        with closing(sqlite3.connect(self.storage)) as conn:
            return conn.execute("SELECT count(*) FROM predictions").fetchone()[0]

    def seed_history(self, count=235):
        """Isolated legacy-schema fixture; no model calls for each stored row."""
        base = self.predict().json()
        records = []
        with closing(sqlite3.connect(self.storage)) as conn, conn:
            for index in range(count):
                item = deepcopy(base)
                item["id"] = f"saved-{index:04d}"
                item["created_at"] = "2026-11-22T10:00:00+00:00"
                item["prediction"]["price_kzt"] = 30_000_000 + index % 7 * 1_000_000
                saved_at = f"2026-11-22T12:00:{index // 5:02d}+00:00"
                title = f"Бағалау {index}"
                conn.execute("INSERT INTO predictions(id,created_at,payload_hash,result_json,title,saved_at) VALUES(?,?,?,?,?,?)",
                             (item["id"], item["created_at"], "fixture", json.dumps(item, ensure_ascii=False), title, saved_at))
                records.append({**item, "title": title, "saved_at": saved_at})
        return records

    def saved_prediction(self, title="Сақталған бағалау", features=None):
        prediction = self.predict(features).json()
        saved = self.client.post("/api/valuations", json={"prediction_id": prediction["id"], "title": title}, headers=self.headers)
        self.assertEqual(saved.status_code, 200, saved.text)
        return saved.json()

    def test_metadata_and_real_catalog(self):
        meta = self.client.get("/api/meta").json()
        self.assertEqual(meta["dataset"]["count"], len(self.runtime.records))
        self.assertEqual(meta["dataset"]["currency"], "KZT")
        self.assertEqual({f["type"] for f in meta["features"]}, {"number", "select"})
        data = self.client.get("/api/properties", params={"rooms": 2, "min_area": 50, "max_area": 80, "page_size": 5}).json()
        self.assertTrue(data["items"])
        for item in data["items"]:
            self.assertEqual(item["features"]["rooms"], 2)
            self.assertTrue(50 <= item["features"]["area_m2"] <= 80)
        self.assertEqual([r["price_kzt"] for r in data["items"]], sorted(r["price_kzt"] for r in data["items"]))
        self.assertEqual(self.client.get("/api/properties", params={"district": "does-not-exist"}).json()["total"], 0)

    def test_startup_rejects_mixed_model_metadata(self):
        rt = self.runtime
        metadata = deepcopy(rt.metadata)
        metadata["model_id"] = "another-model"
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            verify_bundle(ROOT, rt.predictor, metadata, rt.results, rt.dale, rt.source, rt.artifact_dir)
        results = deepcopy(rt.results)
        results["metrics"][results.get("primary_metric_key", "mlp")]["r2"] = 1
        with self.assertRaisesRegex(RuntimeError, "metrics"):
            verify_bundle(ROOT, rt.predictor, rt.metadata, results, rt.dale, rt.source, rt.artifact_dir)

    def test_startup_rejects_changed_data_and_dale_files(self):
        rt = self.runtime
        root = Path(self.temp.name) / "bundle"
        (root / "data").mkdir(parents=True)
        artifact_dir = root / "selected_bundle"
        artifact_dir.mkdir()
        shutil.copyfile(ROOT / "data/data.csv", root / "data/data.csv")
        for name in rt.results["artifact_sha256"]:
            shutil.copyfile(rt.artifact_dir / name, artifact_dir / name)
        verify_bundle(root, rt.predictor, rt.metadata, rt.results, rt.dale, rt.source, artifact_dir)
        path = artifact_dir / "dale.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(RuntimeError, "dale.json"):
            verify_bundle(root, rt.predictor, rt.metadata, rt.results, rt.dale, rt.source, artifact_dir)
        path = root / "data/data.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "dataset checksum"):
            verify_bundle(root, rt.predictor, rt.metadata, rt.results, rt.dale, rt.source, artifact_dir)

    def test_invalid_catalog_filters(self):
        for params in ({"page": 0}, {"page_size": 1000}, {"sort": "SQL"}, {"min_area": 100, "max_area": 20}):
            with self.subTest(params=params):
                self.assertEqual(self.client.get("/api/properties", params=params).status_code, 422)

    def test_real_prediction_and_training_comparables(self):
        response = self.predict()
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        expected = self.runtime.predictor.predict_one(self.features)
        self.assertAlmostEqual(result["prediction"]["price_kzt"], expected["price_kzt"], places=6)
        self.assertEqual(len(result["comparables"]), 3)
        self.assertTrue(all(r["id"] in self.runtime.metadata["training_ids"] for r in result["comparables"]))
        self.assertLessEqual(result["prediction"]["interval80_low_kzt"], result["prediction"]["price_kzt"])
        self.assertEqual(self.client.get("/api/valuations").json()["total"], 0)

    def test_save_export_and_restart_preserve_evidence(self):
        result = self.predict().json()
        body = {"prediction_id": result["id"], "title": "Тест бағалау"}
        saved = self.client.post("/api/valuations", json=body, headers=self.headers)
        replay = self.client.post("/api/valuations", json=body, headers=self.headers)
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json(), replay.json())
        self.assertEqual(self.client.get("/api/valuations").json()["total"], 1)
        with TestClient(create_app(self.storage, lambda: self.runtime)) as restarted:
            item = restarted.get("/api/valuations").json()["items"][0]
            self.assertEqual(item["prediction"], result["prediction"])
            export = restarted.get(f'/api/valuations/{result["id"]}/export')
            self.assertEqual(export.status_code, 200)
            self.assertEqual(export.json()["source"]["target"], "asking_price_not_transaction")

    def test_anti_csrf_and_origin_protect_writes(self):
        for headers in ({}, {"Origin": "http://evil.invalid", "X-CSRF-Token": self.headers["X-CSRF-Token"]},
                        {"X-CSRF-Token": self.headers["X-CSRF-Token"]}, {**self.headers, "Sec-Fetch-Site": "cross-site"}):
            with self.subTest(headers=list(headers)):
                response = self.client.post("/api/predict", json={"features": self.features}, headers=headers)
                self.assertEqual(response.status_code, 403)
        self.assertEqual(self.count(), 0)

    def test_invalid_input_changes_no_rows(self):
        invalid = [dict(self.features, area_m2=True), dict(self.features, rooms=2.3),
                   dict(self.features, current_floor=30, total_floors=4), dict(self.features, district="unseen"),
                   dict(self.features, price_per_m2=123), dict(self.features, year_of_construction=2030)]
        for features in invalid:
            with self.subTest(features=features):
                response = self.predict(features)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.count(), 0)

    def test_outside_training_range_has_no_fabricated_interval(self):
        features = dict(self.features, area_m2=450)
        response = self.predict(features)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIsNone(result["prediction"]["interval80_low_kzt"])
        self.assertIsNone(result["prediction"]["interval80_high_kzt"])
        self.assertIsNone(result["prediction"]["nominal_coverage"])
        self.assertTrue(result["warnings"])

    def test_idempotent_prediction_and_conflict(self):
        first = self.predict(key="same-command-0001")
        second = self.predict(key="same-command-0001")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["id"], second.json()["id"])
        conflict = self.predict(dict(self.features, area_m2=self.features["area_m2"] + 1), key="same-command-0001")
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(self.count(), 1)

    def test_concurrent_retries_create_one_prediction(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(lambda _: self.predict(key="concurrent-command-001"), range(2)))
        self.assertTrue(all(r.status_code == 200 for r in replies), [r.text for r in replies])
        self.assertEqual(replies[0].json()["id"], replies[1].json()["id"])
        self.assertEqual(self.count(), 1)

    def test_research_reports_actual_measurements(self):
        response = self.client.get("/api/research")
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual({row["model"] for row in result["metrics"]}, set(self.runtime.results["metrics"]))
        primary_key = self.runtime.results.get("primary_metric_key", "mlp")
        self.assertEqual(result["model"]["metric_key"], primary_key)
        self.assertIn(primary_key, {row["model"] for row in result["metrics"]})
        self.assertEqual(result["data_quality"]["accepted_rows"], len(self.runtime.records))
        self.assertEqual(result["data_quality"]["input_rows"], 5003)
        self.assertTrue(result["dale"])
        self.assertTrue(all(sum(curve["counts"]) > 0 for curve in result["dale"]))
        self.assertIsNotNone(result["coverage"]["empirical"])
        self.assertEqual(sum(result["split"][key] for key in ("train", "validation", "calibration", "test")), len(self.runtime.records))

    def test_history_pages_cover_more_than_two_hundred_rows_with_stable_ties(self):
        records = self.seed_history()
        first = self.client.get("/api/valuations").json()
        self.assertEqual((first["total"], first["page"], first["page_size"], len(first["items"])), (235, 1, 20, 20))
        for sort in ("newest", "oldest", "price_asc", "price_desc"):
            with self.subTest(sort=sort):
                expected = sorted(records, key=lambda row: row["id"])
                expected.sort(key=lambda row: row["prediction"]["price_kzt"] if sort.startswith("price") else row["saved_at"],
                              reverse=sort in ("newest", "price_desc"))
                actual = []
                for page in range(1, 8):
                    response = self.client.get("/api/valuations", params={"sort": sort, "page": page, "page_size": 37})
                    self.assertEqual(response.status_code, 200, response.text)
                    data = response.json()
                    self.assertEqual(data["total"], 235)
                    self.assertEqual((data["page"], data["page_size"]), (page, 37))
                    actual.extend(item["id"] for item in data["items"])
                self.assertEqual(actual, [item["id"] for item in expected])
                self.assertEqual(len(set(actual)), 235)
        beyond = self.client.get("/api/valuations", params={"page": 10**25, "page_size": 100}).json()
        self.assertEqual(beyond["total"], 235)
        self.assertEqual(beyond["items"], [])

    def test_history_search_is_literal_unicode_case_insensitive_and_filters_total(self):
        self.seed_history(12)
        titles = {"saved-0000": "ҚЫЗЫЛ ҮЙ 100%_ ' есеп", "saved-0001": "қызыл үй ABc", "saved-0002": "Қызыл Үй 100XX"}
        with closing(sqlite3.connect(self.storage)) as conn, conn:
            for key, title in titles.items():
                conn.execute("UPDATE predictions SET title=? WHERE id=?", (title, key))
        search = self.client.get("/api/valuations", params={"q": "қЫзЫл үй", "page_size": 2, "page": 2}).json()
        self.assertEqual(search["total"], 3)
        self.assertEqual(len(search["items"]), 1)
        for query in ("100%_", "' есеп", "%", "_"):
            with self.subTest(q=query):
                data = self.client.get("/api/valuations", params={"q": query}).json()
                self.assertEqual(data["total"], 1)
                self.assertEqual(data["items"][0]["id"], "saved-0000")
        self.assertEqual(self.client.get("/api/valuations", params={"q": "' OR 1=1 --"}).json()["total"], 0)
        self.assertEqual(self.client.get("/api/valuations", params={"q": "absent"}).json()["items"], [])

    def test_invalid_history_parameters_are_rejected(self):
        for params in ({"page": 0}, {"page": -1}, {"page": "no"}, {"page": "1.5"},
                       {"page_size": 0}, {"page_size": 101}, {"page_size": "1.2"},
                       {"q": "қ" * 121}, {"q": "bad\nquery"}, {"sort": "price"}, {"extra": "ignored"}):
            with self.subTest(params=params):
                self.assertEqual(self.client.get("/api/valuations", params=params).status_code, 422)

    def test_detail_report_and_export_are_saved_only(self):
        unsaved = self.predict().json()
        for item_id in (unsaved["id"], "unknown"):
            for suffix in ("", "/report", "/export"):
                with self.subTest(item_id=item_id, suffix=suffix):
                    response = self.client.get(f"/api/valuations/{item_id}{suffix}")
                    self.assertEqual(response.status_code, 404)
        saved = self.saved_prediction()
        detail = self.client.get(f'/api/valuations/{saved["id"]}')
        self.assertEqual(detail.json(), saved)
        self.assertEqual(detail.headers["cache-control"], "no-store")
        self.assertEqual(self.client.get(f'/api/valuations/{saved["id"]}/report', params={"lang": "en"}).status_code, 422)

    def test_saved_evidence_survives_different_runtime_and_export(self):
        saved = self.saved_prediction()
        self.assertEqual(saved["source"]["data_sha256"], self.runtime.source["sanitized_sha256"])
        self.assertEqual(saved["source"]["period"], "2026-03")
        self.assertEqual(saved["provenance"]["inference_fingerprint"], self.runtime.metadata["inference_fingerprint"])
        self.assertEqual(saved["provenance"]["interval"]["calibration_n"], 359)
        self.assertEqual(saved["provenance"]["interval"]["test_n"], 537)
        # All saved views must work without consulting any running predictor.
        with patch.object(self.client.app.state, "runtime", object()):
            detail = self.client.get(f'/api/valuations/{saved["id"]}').json()
            export = self.client.get(f'/api/valuations/{saved["id"]}/export').json()
            report = self.client.get(f'/api/valuations/{saved["id"]}/report?lang=ru')
            self.assertEqual(detail, saved)
            self.assertEqual(export, saved)
            self.assertEqual(self.client.get("/api/valuations").json()["items"], [saved])
        self.assertEqual(report.status_code, 200, report.text)
        self.assertIn(saved["model_version"], report.text)
        self.assertIn(saved["source"]["data_sha256"], report.text)
        self.assertIn("Март 2026 года", report.text)
        self.assertIn("не подтверждённая стоимость сделки", report.text)
        self.assertIn(saved["created_at"], report.text)
        self.assertIn(saved["saved_at"], report.text)

    def test_report_escapes_every_saved_text_and_has_no_active_or_external_content(self):
        title = '<img src="https://bad.invalid/x" onerror="alert(1)"> & есеп'
        saved = self.saved_prediction(title=title, features=dict(self.features, district="Астана, Нура р-н"))
        hostile = '<script>alert("saved")</script> &'
        stored = deepcopy(saved)
        stored["warnings"] = [{"message_kk": hostile, "message_ru": hostile, "code": "TEST"}]
        stored["comparables"][0]["id"] = hostile
        stored["comparables"][0]["features"]["building_type"] = hostile
        with closing(sqlite3.connect(self.storage)) as conn, conn:
            conn.execute("UPDATE predictions SET result_json=? WHERE id=?", (json.dumps(stored, ensure_ascii=False), saved["id"]))
        response = self.client.get(f'/api/valuations/{saved["id"]}/report')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertIn("default-src 'none'", response.headers["content-security-policy"])
        self.assertIn(escape(title, quote=True), response.text)
        self.assertIn(escape(hostile, quote=True), response.text)
        self.assertIn("Нұра ауданы", response.text)
        self.assertIn("2026 жылғы наурыз", response.text)
        coverage = saved["prediction"]["empirical_coverage"]
        self.assertIn(f"{coverage * 100:.2f}".replace(".", ",") + "%", response.text)
        self.assertIn("80,00%", response.text)
        self.assertIn("size: A4", response.text)
        self.assertIn("Ctrl+P", response.text)
        self.assertIn("class='comparables-section'", response.text)
        self.assertIn("class='evidence-section'", response.text)
        self.assertIn(f"<td>{int(saved['features']['year_of_construction'])}</td>", response.text)
        for value in saved["features"].values():
            if isinstance(value, (int, float)):
                self.assertIn(str(int(value)) if float(value).is_integer() else str(value).replace(".", ","), response.text.replace("\u00a0", ""))

        class Tags(HTMLParser):
            def __init__(self):
                super().__init__()
                self.tags = []
            def handle_starttag(self, tag, attrs):
                self.tags.append((tag, attrs))
        parsed = Tags()
        parsed.feed(response.text)
        for tag, attrs in parsed.tags:
            self.assertNotIn(tag, {"script", "img", "iframe", "object", "link", "form"})
            self.assertFalse(any(key.startswith("on") or key in {"src", "href"} for key, _ in attrs))

    def test_report_usd_conversion_preserves_original_saved_amounts(self):
        from server import DISPLAY_FX
        saved = self.saved_prediction()
        url = f'/api/valuations/{saved["id"]}'
        original = self.client.get(url).json()
        rate = DISPLAY_FX["kzt_per_usd"]
        for lang in ("kk", "ru"):
            report = self.client.get(url + f"/report?lang={lang}").text
            expected = f"{original['prediction']['price_kzt'] / rate:,.2f}".replace(",", "\u00a0").replace(".", ",")
            self.assertIn(expected + " USD", report)
            self.assertIn(DISPLAY_FX["date"], report)
            self.assertIn(str(rate), report)
        self.assertEqual(self.client.get(url).json(), original)
        self.assertEqual(self.client.get(url + "/export").json()["prediction"]["price_kzt"], original["prediction"]["price_kzt"])

    def test_report_null_interval_and_legacy_source_are_explicit(self):
        saved = self.saved_prediction(features=dict(self.features, area_m2=450))
        url = f'/api/valuations/{saved["id"]}'
        report = self.client.get(url + "/report?lang=ru")
        self.assertIn("Не рассчитан", report.text)
        self.assertIn("Номинальное покрытие: Не применяется", report.text)
        self.assertIn("Номинал қамту: Қолданылмайды", self.client.get(url + "/report?lang=kk").text)
        self.assertIn("за пределами обучающих данных", report.text)
        self.assertNotIn("0,00 ₸ – 0,00 ₸", report.text)
        self.assertIsNone(self.client.get(url).json()["prediction"]["interval80_low_kzt"])
        legacy = {key: value for key, value in saved.items() if key not in {"source", "provenance", "provenance_status", "title", "saved_at"}}
        with closing(sqlite3.connect(self.storage)) as conn, conn:
            conn.execute("UPDATE predictions SET result_json=? WHERE id=?", (json.dumps(legacy, ensure_ascii=False), saved["id"]))
            before = conn.execute("SELECT result_json FROM predictions WHERE id=?", (saved["id"],)).fetchone()[0]
        detail = self.client.get(url).json()
        self.assertEqual(detail["provenance_status"], "legacy_missing")
        self.assertIsNone(detail["source"])
        self.assertIsNone(detail["provenance"])
        self.assertEqual(self.client.get(url + "/export").json(), detail)
        report = self.client.get(url + "/report?lang=ru")
        self.assertIn("Происхождение данных не сохранено в старой записи", report.text)
        self.assertNotIn("2026-03", report.text)
        self.assertNotIn("Март 2026", report.text)
        self.assertNotIn(self.runtime.source["sanitized_sha256"], report.text)
        self.assertNotIn(self.runtime.metadata["inference_fingerprint"], report.text)
        with closing(sqlite3.connect(self.storage)) as conn:
            self.assertEqual(before, conn.execute("SELECT result_json FROM predictions WHERE id=?", (saved["id"],)).fetchone()[0])
            self.assertEqual(conn.execute("SELECT version FROM schema_version").fetchall(), [(1,)])


if __name__ == "__main__":
    unittest.main()
