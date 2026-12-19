"""
crowd.py - shared helper functions for the Campus Crowd Prediction project.

Used by:
    src/train.py           -> trains the final model and saves it
    app/streamlit_app.py   -> "Best Time to Visit" web app

The notebook (notebooks/Campus_Crowd_Prediction.ipynb) explains every step
of this logic in detail. This file is the same logic, packaged for reuse.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "gym_crowdedness.csv"
MODEL_PATH = ROOT / "models" / "crowd_model.joblib"

TARGET = "number_people"
DATA_START = pd.Timestamp("2015-08-14")   # first day in the dataset

# The columns the model learns from. All of them are known in advance,
# so we can predict crowd levels for any future date and time.
FEATURES = [
    "time_of_day",           # e.g. 17.5 = 5:30 pm
    "hour_sin",              # time of day as a point on a circle
    "hour_cos",              # (so 11 pm and 12 am count as close together)
    "day_of_week",           # 0 = Monday ... 6 = Sunday
    "is_weekend",
    "is_holiday",
    "is_start_of_semester",
    "is_during_semester",
    "month",
    "temp_c",                # temperature in Celsius
    "days_since_start",      # trend: the gym slowly got less busy over time
]

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_data(path=DATA_PATH):
    """Read the CSV and turn the date text into real dates (local time)."""
    df = pd.read_csv(path)
    # Dates look like "2015-08-14 17:00:11-07:00". We keep the local time part.
    df["date"] = pd.to_datetime(df["date"].str.slice(0, 19))
    return df.sort_values("date").reset_index(drop=True)


def add_features(df):
    """Create the extra columns the model needs (works for raw data and app input)."""
    df = df.copy()
    df["time_of_day"] = df["timestamp"] / 3600.0                    # seconds -> hours
    df["hour_sin"] = np.sin(2 * np.pi * df["time_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["time_of_day"] / 24)
    if "temp_c" not in df.columns:
        df["temp_c"] = ((df["temperature"] - 32) * 5 / 9).round(1)    # Fahrenheit -> Celsius
    if "days_since_start" not in df.columns:
        df["days_since_start"] = (df["date"] - DATA_START).dt.total_seconds() / 86400
    return df


def make_day_schedule(day_of_week, month, temp_c, days_since_start,
                      is_holiday=0, is_start_of_semester=0, is_during_semester=1,
                      open_hour=6, close_hour=24, step_minutes=30):
    """One row per time slot for a single day, ready for model.predict()."""
    minutes = np.arange(open_hour * 60, close_hour * 60, step_minutes)
    slots = pd.DataFrame({
        "timestamp": minutes * 60,
        "day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "is_holiday": int(is_holiday),
        "is_start_of_semester": int(is_start_of_semester),
        "is_during_semester": int(is_during_semester),
        "month": month,
        "temp_c": temp_c,
        "days_since_start": days_since_start,
    })
    slots = add_features(slots)
    slots["time_label"] = [f"{m // 60:02d}:{m % 60:02d}" for m in minutes]
    return slots


def predict_day(model, slots, quiet_below=25, busy_from=35):
    """Predict the crowd for every slot and label it Quiet / Moderate / Busy."""
    slots = slots.copy()
    slots["predicted_people"] = model.predict(slots[FEATURES]).clip(min=0).round().astype(int)
    slots["crowd_level"] = pd.cut(
        slots["predicted_people"], [-1, quiet_below - 0.5, busy_from - 0.5, 10_000],
        labels=["Quiet", "Moderate", "Busy"]).astype(str)
    return slots


def crowd_thresholds(df, since="2016-09-01"):
    """Quiet = quietest third of recent daytime readings, Busy = busiest third."""
    recent = df[(df["date"] >= since) & df["hour"].between(8, 22)][TARGET]
    quiet_below, busy_from = recent.quantile([1 / 3, 2 / 3]).round().astype(int)
    return int(quiet_below), int(busy_from)
