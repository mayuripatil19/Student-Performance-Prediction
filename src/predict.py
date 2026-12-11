from pathlib import Path
import joblib
import pandas as pd

MODEL = Path(__file__).resolve().parents[1] / "student_performance_model.joblib"

def predict(study_hours_per_day, attendance_percentage, previous_score, assignment_average):
    if not MODEL.exists():
        raise FileNotFoundError("Run `python src/train.py` first.")
    model = joblib.load(MODEL)
    sample = pd.DataFrame([{
        "study_hours_per_day": study_hours_per_day,
        "attendance_percentage": attendance_percentage,
        "previous_score": previous_score,
        "assignment_average": assignment_average
    }])
    return model.predict(sample)[0]

if __name__ == "__main__":
    print(predict(4, 85, 72, 80))
