from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import shutil
import sys
import tempfile
import unittest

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
            verify_bundle(ROOT, rt.predictor, metadata, rt.results, rt.dale, rt.source)
        results = deepcopy(rt.results)
        results["metrics"]["mlp"]["r2"] = 1
        with self.assertRaisesRegex(RuntimeError, "metrics"):
            verify_bundle(ROOT, rt.predictor, rt.metadata, results, rt.dale, rt.source)

    def test_startup_rejects_changed_data_and_dale_files(self):
        rt = self.runtime
        root = Path(self.temp.name) / "bundle"
        (root / "data").mkdir(parents=True)
        (root / "artifacts").mkdir()
        shutil.copyfile(ROOT / "data/data.csv", root / "data/data.csv")
        for name in rt.results["artifact_sha256"]:
            shutil.copyfile(ROOT / "artifacts" / name, root / "artifacts" / name)
        verify_bundle(root, rt.predictor, rt.metadata, rt.results, rt.dale, rt.source)
        path = root / "artifacts/dale.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(RuntimeError, "dale.json"):
            verify_bundle(root, rt.predictor, rt.metadata, rt.results, rt.dale, rt.source)
        path = root / "data/data.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "dataset checksum"):
            verify_bundle(root, rt.predictor, rt.metadata, rt.results, rt.dale, rt.source)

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
        self.assertEqual(len(result["metrics"]), 4)
        self.assertEqual(result["data_quality"]["accepted_rows"], len(self.runtime.records))
        self.assertEqual(result["data_quality"]["input_rows"], 5003)
        self.assertTrue(result["dale"])
        self.assertTrue(all(sum(curve["counts"]) > 0 for curve in result["dale"]))
        self.assertIsNotNone(result["coverage"]["empirical"])
        self.assertEqual(sum(result["split"][key] for key in ("train", "validation", "calibration", "test")), len(self.runtime.records))


if __name__ == "__main__":
    unittest.main()
