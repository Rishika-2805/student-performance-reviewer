# app.py
from flask import Flask, request, render_template, jsonify
import pandas as pd
import joblib
from model_utils import featurize
import os


app = Flask(__name__)
MODEL_PATH = "model.joblib"
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    print("Warning: model.joblib not found. Train model first with train_model.py")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predict_csv", methods=["POST"])
def predict_csv():
    """
    Accepts CSV file upload (form-data 'file') with columns including:
    student_id, first_name, last_name, avg_score_last3, attendance_rate_30d, missed_assignments, prev_grade, teacher_comments
    """
    if "file" not in request.files:
        return jsonify({"error":"no file"}), 400
    f = request.files["file"]
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({"error":"invalid csv", "details": str(e)}), 400

    if model is None:
        return jsonify({"error":"model not loaded. Train model.joblib first."}), 500

    X = featurize(df)
    proba = model.predict_proba(X)[:,1]
    pred = model.predict(X)
    df["risk_proba"] = (proba * 100).round(1)
    df["at_risk"] = pred.astype(int)
    # Map to label
    df["risk_label"] = df["risk_proba"].apply(lambda p: "High" if p>60 else ("Medium" if p>35 else "Low"))
    # Generate a tiny auto-review
    def tiny_review(row):
        reasons = []
        if row["avg_score_last3"] < 50: reasons.append("low scores")
        if row["attendance_rate_30d"] < 0.7: reasons.append("poor attendance")
        if row["missed_assignments"] > 2: reasons.append("missed assignments")
        if len(reasons)==0:
            return "Performance fine. Keep monitoring."
        return "Risk drivers: " + ", ".join(reasons) + ". Suggest tutor/extra practice."
    df["auto_review"] = df.apply(tiny_review, axis=1)
    # select columns to return
    out = df[["student_id","first_name","last_name","avg_score_last3","attendance_rate_30d","missed_assignments","risk_proba","risk_label","auto_review"]].to_dict(orient="records")
    return jsonify({"count": len(out), "results": out})

if __name__ == "__main__":
    app.run(debug=True, port=5000)


