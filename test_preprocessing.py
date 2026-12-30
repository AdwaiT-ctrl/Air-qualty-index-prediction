import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from aqi_preprocessing import AqiPreprocessing
from pm25 import FEATURES
from web_scrapper import WebScrapper, parse_month


class DataTests(unittest.TestCase):
    def test_missing_values_and_calendar(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "aqi2020.csv"
            frame = pd.DataFrame(
                {"PM2.5": ["NoData"] * 48 + [0, 4] + [2] * (366 * 24 - 50)}
            )
            frame.to_csv(path, index=False)
            yearly = AqiPreprocessing().preprocess([path])
            dates = pd.date_range("2020-01-01", periods=366)
            weather = pd.DataFrame({"H": 50}, index=dates[::-1])
            merged = WebScrapper().combine_features_with_target(weather, yearly)
            self.assertTrue(pd.isna(merged.PM_2_5.iloc[0]))
            self.assertEqual(merged.PM_2_5.iloc[2], 2)
            self.assertEqual(len(AqiPreprocessing().clean_combined_data(merged)), 364)
            with self.assertRaisesRegex(ValueError, "dates differ"):
                WebScrapper().combine_features_with_target(weather.iloc[:-1], yearly)
            frame.iloc[:-1].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "per hour"):
                AqiPreprocessing().preprocess([path])

    def test_month_requires_every_date(self):
        head = (
            '<table class="medias mensuales numspan"><tr><th>Day</th>'
            + "".join(f"<th>{f}</th>" for f in FEATURES)
            + "</tr>"
        )
        rows = [f"<tr><td>{d}</td>" + "<td>1</td>" * 8 + "</tr>" for d in range(1, 30)]
        html = (head + "".join(rows) + "</table>").encode()
        self.assertEqual(parse_month(html, 2020, 2).shape, (29, 8))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            parse_month(html, 2021, 2)
