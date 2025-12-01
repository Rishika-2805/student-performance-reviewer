# generate_sample.py
import pandas as pd
import numpy as np

np.random.seed(42)
n = 120
students = []
for i in range(1, n+1):
    avg_score = np.clip(np.random.normal(65, 15), 20, 100)
    attendance = np.clip(np.random.normal(0.87, 0.12), 0.4, 1.0)
    missed = int(np.random.poisson(1.2) if attendance>0.75 else np.random.poisson(3))
    prev_grade = int(np.clip(np.round(avg_score/10), 1, 10))
    comments = np.random.choice([
        "Shows good progress", "Needs improvement", "Frequently absent", "Excellent participation",
        "Missing assignments", "Struggles with math", "Strong in theory", "Incomplete homework"
    ])
    students.append({
        "student_id": i,
        "first_name": f"Stu{i}",
        "last_name": "Test",
        "class": "10A" if i%2==0 else "10B",
        "avg_score_last3": round(avg_score,1),
        "attendance_rate_30d": round(attendance,2),
        "missed_assignments": missed,
        "prev_grade": prev_grade,
        "teacher_comments": comments
    })

df = pd.DataFrame(students)
df.to_csv("sample_students.csv", index=False)
print("Wrote sample_students.csv with", len(df), "rows")
