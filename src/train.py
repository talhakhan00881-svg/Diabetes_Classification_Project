import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

def main():
    train = pd.read_csv(DATA / "train_smote.csv")
    test = pd.read_csv(DATA / "test_scaled.csv")
    target = "diabetes"
    X_train, y_train = train.drop(columns=target), train[target]
    X_test, y_test = test.drop(columns=target), test[target]

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "support_vector_machine": SVC(kernel="rbf", random_state=42)
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results.append({
            "Model": name.replace("_", " ").title(),
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0)
        })
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        print(f"Saved {name}.joblib")

    results_df = pd.DataFrame(results)
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    (REPORT_DIR / "model_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("\\nModel comparison:")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\\nModels saved in models/; results saved in reports/")

if __name__ == "__main__":
    main()
