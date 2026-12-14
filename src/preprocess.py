import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "synthetic_diabetes.xlsx"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_excel(RAW_FILE)
    target = "diabetes"
    X = df.drop(columns=[target])
    y = df[target]

    # Stratified split: preserve the original class proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Save split before scaling.
    pd.concat([X_train, y_train], axis=1).to_csv(OUT / "train_original.csv", index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(OUT / "test_original.csv", index=False)

    # Fit scaler ONLY on training features; apply the same scaler to test features.
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    train_scaled[target] = y_train.reset_index(drop=True)
    test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    test_scaled[target] = y_test.reset_index(drop=True)
    train_scaled.to_csv(OUT / "train_scaled.csv", index=False)
    test_scaled.to_csv(OUT / "test_scaled.csv", index=False)

    # SMOTE is applied to training data ONLY. Test data stays untouched.
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    train_smote = pd.DataFrame(X_train_balanced, columns=X.columns)
    train_smote[target] = y_train_balanced
    train_smote.to_csv(OUT / "train_smote.csv", index=False)

    print("Dataset:", df.shape)
    print("Train/test:", X_train.shape, X_test.shape)
    print("Original training class counts:")
    print(y_train.value_counts().sort_index())
    print("SMOTE training class counts:")
    print(pd.Series(y_train_balanced).value_counts().sort_index())
    print("Test class counts (unchanged):")
    print(y_test.value_counts().sort_index())
    print("Preprocessing complete. Files saved in data/processed/")

if __name__ == "__main__":
    main()
