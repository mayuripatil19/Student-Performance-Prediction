from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "student_performance.csv"
MODEL = ROOT / "student_performance_model.joblib"

def train():
    df = pd.read_csv(DATA)
    X = df.drop(columns="result")
    y = df["result"]
    numeric = X.columns.tolist()
    prep = ColumnTransformer([("numeric", StandardScaler(), numeric)])
    model = Pipeline([
        ("preprocessing", prep),
        ("classifier", RandomForestClassifier(n_estimators=150, random_state=42,
                                              class_weight="balanced"))
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print("Confusion matrix:\\n", confusion_matrix(y_test, pred))
    print("Classification report:\\n", classification_report(y_test, pred))
    joblib.dump(model, MODEL)
    print(f"Saved model to: {MODEL}")

if __name__ == "__main__":
    train()
