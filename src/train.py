"""
train.py - train the final crowd model from the command line.

    python src/train.py

1. Tests the model honestly: trains on data before 1 Nov 2016, tests on the months after.
2. Retrains on ALL the data and saves it to models/crowd_model.joblib (used by the web app).
"""

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from crowd import (DATA_PATH, DATA_START, FEATURES, MODEL_PATH, TARGET,
                   add_features, crowd_thresholds, load_data)

SPLIT_DATE = "2016-11-01"


def make_model():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=42)


def main():
    df = add_features(load_data(DATA_PATH))
    print(f"Loaded {len(df):,} readings ({df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y})")

    # 1) Honest test: train on the past, test on the future
    train, test = df[df["date"] < SPLIT_DATE], df[df["date"] >= SPLIT_DATE]
    model = make_model().fit(train[FEATURES], train[TARGET])
    pred = np.clip(model.predict(test[FEATURES]), 0, None)
    mae = mean_absolute_error(test[TARGET], pred)
    print(f"Test on {len(test):,} unseen readings: MAE {mae:.2f} people | "
          f"R² {r2_score(test[TARGET], pred):.3f} | "
          f"within ±10 people {np.mean(np.abs(test[TARGET] - pred) <= 10):.0%}")

    # 2) Final model on all data
    final_model = make_model().fit(df[FEATURES], df[TARGET])
    quiet_below, busy_from = crowd_thresholds(df)
    bundle = {
        "model": final_model,
        "features": FEATURES,
        "latest_day": float(df["days_since_start"].max()),
        "data_start": str(DATA_START.date()),
        "trained_on": f"{df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}",
        "test_mae": float(mae),
        "quiet_below": quiet_below,
        "busy_from": busy_from,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"Saved final model to {MODEL_PATH.relative_to(MODEL_PATH.parents[1])}")


if __name__ == "__main__":
    main()
