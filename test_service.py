import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import requests

from app import create_app
from pm25 import FEATURES, TARGET, load_model, payload_frame, train

SAMPLE = dict(zip(FEATURES, [23.4, 30.3, 19, 59, 0, 6.3, 4.3, 5.4], strict=True))


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name) / "model.json"
        cls.csv = Path(folder.name) / "rows.csv"
        pd.DataFrame([{**SAMPLE, "H": i, TARGET: i + 2} for i in range(30)]).to_csv(
            cls.csv, index=False
        )
        cls.metrics = train(cls.csv, cls.path)
        cls.client = create_app(cls.path).test_client()

    def test_real_model_round_trip_and_order(self):
        self.assertEqual(self.metrics["test_rows"], 6)
        expected = load_model(self.path).predict(payload_frame(SAMPLE))[0]
        data = dict(reversed(list(SAMPLE.items())))
        self.assertEqual(self.client.get("/ready").status_code, 200)
        self.assertAlmostEqual(
            self.client.post("/v1/predict", json=data).json["pm2_5"], float(expected)
        )
        self.assertAlmostEqual(
            float(self.client.post("/predict", json=data).json), float(expected)
        )

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            train(self.csv, self.path)

    def test_invalid_values(self):
        for bad in [
            {},
            [],
            {**SAMPLE, "H": 101},
            {**SAMPLE, "V": -1},
            {**SAMPLE, "T": -30},
            {**SAMPLE, "H": True},
            {**SAMPLE, "T": float("nan")},
            {**SAMPLE, "V": 1e50},
            {**SAMPLE, "T": 10**400},
            {**SAMPLE, "unexpected": 1},
        ]:
            with self.subTest(bad=bad):
                self.assertEqual(
                    self.client.post("/predict", json=bad).status_code, 400
                )

    def test_readiness(self):
        client = create_app(self.path.with_name("absent.json")).test_client()
        self.assertEqual(client.get("/ready").status_code, 503)
        self.assertEqual(client.post("/v1/predict", json=SAMPLE).status_code, 503)
        self.assertIn(b"disabled", client.get("/aqi-frontend").data)
        self.assertEqual(
            self.client.get("/aqi-frontend").data.count(b'type="number"'), 8
        )

    @patch.dict(os.environ, API_KEY="")
    def test_city_config(self):
        self.assertEqual(self.client.get("/city").status_code, 400)
        self.assertEqual(self.client.get("/city?city=Delhi").status_code, 503)

    @patch.dict(os.environ, API_KEY="dummy-secret")
    @patch("app.requests.get")
    def test_upstream_errors(self, get):
        get.side_effect = requests.Timeout("dummy-secret")
        response = self.client.get("/city?city=Delhi")
        self.assertEqual(response.status_code, 504)
        self.assertNotIn(b"dummy-secret", response.data)
        get.side_effect = None
        get.return_value.status_code = 404
        self.assertEqual(self.client.get("/city?city=Delhi").status_code, 404)
        get.return_value.status_code = 500
        self.assertEqual(self.client.get("/city?city=Delhi").status_code, 502)
