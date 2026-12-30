"""Read daily weather by column name, checking calendar coverage before joining."""

from calendar import monthrange
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from pm25 import FEATURES


def parse_month(html: bytes, year: int, month: int) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.select_one("table.medias.mensuales.numspan")
    if table is None:
        raise ValueError(f"Missing daily weather table for {year}-{month:02}")
    rows = [
        [cell.get_text(strip=True) for cell in row.select("th,td")]
        for row in table.select("tr")
    ]
    if not rows or not set(FEATURES).issubset(rows[0]):
        raise ValueError("Weather table columns changed")
    values = [row for row in rows[1:] if row and row[0].isdigit()]
    dates = pd.date_range(f"{year}-{month:02}-01", periods=monthrange(year, month)[1])
    if [int(row[0]) for row in values] != dates.day.tolist() or any(
        len(row) != len(rows[0]) for row in values
    ):
        raise ValueError(f"Incomplete weather calendar for {year}-{month:02}")
    return pd.DataFrame(values, columns=rows[0], index=dates)[FEATURES]


class WebScrapper:
    def retrieve_html_for_years(self, years_range: list) -> None:
        for year in years_range:
            folder = Path("data/html_data") / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            for month in range(1, 13):
                url = (
                    f"https://en.tutiempo.net/climate/{month:02}-{year}/ws-432950.html"
                )
                response = requests.get(url, timeout=(5, 20))
                response.raise_for_status()
                parse_month(response.content, year, month)
                (folder / f"{month}-{year}.html").write_bytes(response.content)

    def parse_html_for_years(self, years_range: list) -> pd.DataFrame:
        return pd.concat(
            [
                parse_month(
                    Path(f"data/html_data/{year}/{month}-{year}.html").read_bytes(),
                    year,
                    month,
                )
                for year in years_range
                for month in range(1, 13)
            ]
        )

    def combine_features_with_target(
        self, features: pd.DataFrame, yearly_dict: dict
    ) -> pd.DataFrame:
        parts = []
        for name, values in yearly_dict.items():
            year = int(Path(name).stem.removeprefix("aqi"))
            dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
            parts.append(pd.Series(values, index=dates))
        target = pd.concat(parts, verify_integrity=True)
        if not features.index.is_unique or not features.index.sort_values().equals(
            target.index.sort_values()
        ):
            raise ValueError("Weather dates and daily PM2.5 dates differ")
        return features.assign(PM_2_5=target).sort_index()
