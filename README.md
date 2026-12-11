# Student Performance Prediction

A beginner-friendly Python machine-learning project that classifies a student's result as
`Pass` or `At Risk` using study hours, attendance, previous score, and assignment average.

## Important data note
`data/student_performance.csv` is a **synthetic sample dataset generated for learning**.
It is not real student or institutional data. Model metrics are for demonstration only and
should not be presented as real-world performance.

## Tech stack
Python, Pandas, NumPy, scikit-learn, Random Forest, train/test split, classification metrics,
joblib, unittest.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Train and evaluate
```bash
python src/train.py
```
This prints accuracy, confusion matrix, and precision/recall/F1 report, then saves a local model.

## Make a sample prediction
```bash
python src/predict.py
```

## Run tests
```bash
python -m unittest discover -s tests -v
```

## Suggested next improvements
- Replace the synthetic CSV with a properly licensed real dataset.
- Compare Logistic Regression and Random Forest using cross-validation.
- Add input validation and a small Flask interface.
- Document limitations, class balance, and model errors.
