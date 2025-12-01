# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
from model_utils import featurize

# load
df = pd.read_csv("sample_students.csv")

# If dataset lacks 'at_risk', synthesize with a rule for demo:
if "at_risk" not in df.columns:
    # rule: avg_score < 50 OR attendance < 0.7 or missed_assignments > 2 => at risk
    df["at_risk"] = ((df["avg_score_last3"] < 50) | (df["attendance_rate_30d"] < 0.70) | (df["missed_assignments"] > 2)).astype(int)

X = featurize(df)
y = df["at_risk"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(clf, "model.joblib")
print("Saved model.joblib")
