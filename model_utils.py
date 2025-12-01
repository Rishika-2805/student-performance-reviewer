# model_utils.py
import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["avg_score_last3","attendance_rate_30d","missed_assignments","prev_grade"]

def featurize(df):
    # ensure columns exist
    for c in NUMERIC_FEATURES:
        if c not in df.columns:
            df[c] = 0
    X = df[NUMERIC_FEATURES].fillna(0).astype(float)
    # simple derived feature: score-attendance interaction
    X["score_attendance"] = X["avg_score_last3"] * X["attendance_rate_30d"]
    return X

