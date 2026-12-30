"""Convert complete, ordered annual hourly files into daily PM2.5 values."""

from calendar import isleap
from pathlib import Path

import numpy as np
import pandas as pd


class AqiPreprocessing:
    def preprocess(self, filenames: list) -> dict:
        daily = {}
        for name in filenames:
            year = int(Path(name).stem.removeprefix("aqi"))
            hours = pd.read_csv(name)
            expected = pd.date_range(
                f"{year}-01-01", periods=24 * (365 + isleap(year)), freq="h"
            )
            if len(hours) != len(expected):
                raise ValueError(f"{name} must contain one row per hour in {year}")
            if "Date" in hours:
                timestamps = pd.to_datetime(hours["Date"], errors="raise")
                if not timestamps.dt.normalize().eq(expected.normalize()).all():
                    raise ValueError(f"Dates out of sequence in {name}")
            readings = pd.to_numeric(hours["PM2.5"], errors="coerce")
            readings = readings.where(np.isfinite(readings) & (readings >= 0))
            daily[name] = readings.groupby(expected.normalize()).mean().tolist()
        return daily

    def clean_combined_data(self, combined_data: pd.DataFrame) -> pd.DataFrame:
        numeric = combined_data.apply(pd.to_numeric, errors="coerce")
        cleaned = numeric.replace([np.inf, -np.inf], np.nan).dropna()
        if cleaned.empty:
            raise ValueError("No complete weather and PM2.5 rows")
        return cleaned

    def save_combined_data(
        self, combined_data: pd.DataFrame, folder_name: str, file_name: str
    ) -> None:
        folder = Path(folder_name)
        folder.mkdir(exist_ok=True, parents=True)
        combined_data.to_csv(folder / file_name, index=False)
