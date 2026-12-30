"""Train and validate a weather-to-PM2.5 regression model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

FEATURES = ["T", "TM", "Tm", "H", "PP", "VV", "V", "VM"]
TARGET = "PM_2_5"
DEFAULT_PATH = Path(__file__).with_name("pm25.json")


def validate(frame: pd.DataFrame) -> None:
    values = frame[FEATURES].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (np.abs(values) > np.finfo(np.float32).max).any()
    ):
        raise ValueError(
            "All weather values must be finite numbers within float32 range."
        )
    if not frame["H"].between(0, 100).all():
        raise ValueError("Humidity must be between 0 and 100.")
    if (frame[["PP", "VV", "V", "VM"]] < 0).any().any():
        raise ValueError(
            "Precipitation, visibility and wind values must be nonnegative."
        )
    if ((frame.Tm > frame["T"]) | (frame["T"] > frame.TM)).any():
        raise ValueError("Temperature must be between the daily minimum and maximum.")


def payload_frame(data: object) -> pd.DataFrame:
    if not isinstance(data, dict) or set(data) != set(FEATURES):
        raise ValueError("Expected exactly these fields: " + ", ".join(FEATURES))
    if any(type(value) not in (int, float) for value in data.values()):
        raise ValueError("Each weather value must be a JSON number.")
    try:
        row = pd.DataFrame([[float(data[key]) for key in FEATURES]], columns=FEATURES)
    except OverflowError as exc:
        raise ValueError("Number outside supported range.") from exc
    validate(row)
    return row


def train(csv: Path, output: Path):
    """Use chronologically ordered input, holding out the final fifth."""
    if output.suffix != ".json":
        raise ValueError("Choose a .json model path")
    data = pd.read_csv(csv, usecols=[*FEATURES, TARGET]).apply(pd.to_numeric)
    validate(data)
    y = data[TARGET]
    if not np.isfinite(y).all() or (y < 0).any() or len(data) < 10:
        raise ValueError(
            "Expected at least ten rows of finite, nonnegative PM_2_5 targets"
        )
    boundary = len(data) * 4 // 5
    X = data[FEATURES]
    model = XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
        objective="reg:squarederror",
    )
    model.fit(X.iloc[:boundary], y.iloc[:boundary])
    actual = y.iloc[boundary:]
    predictions = model.predict(X.iloc[boundary:]).clip(min=0)
    metrics = {
        "train_rows": boundary,
        "test_rows": len(actual),
        "median_mae": float((actual - y.iloc[:boundary].median()).abs().mean()),
        "model_mae": mean_absolute_error(actual, predictions),
    }
    model.get_booster().set_attr(target=TARGET)
    with output.open("xb") as fp:
        fp.write(model.get_booster().save_raw(raw_format="json"))
    return metrics


def load_model(path: Path) -> XGBRegressor:
    model = XGBRegressor(n_jobs=1)
    model.load_model(path)
    booster = model.get_booster()
    if booster.feature_names != FEATURES or booster.attr("target") != TARGET:
        raise ValueError("Unexpected feature schema or prediction target")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    try:
        print(train(args.csv, args.output))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
