# Diabetes Classification using Scikit-learn, Git and DVC

## Dataset
The supplied `synthetic_diabetes.xlsx` contains 5,000 rows and 16 columns. The target is `diabetes` (0 = class 0, 1 = class 1). The feature columns are all columns except `diabetes`.

## Environment setup (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Workflow
1. `src/preprocess.py` reads the Excel file and uses an 80/20 stratified split (`random_state=42`).
2. `MinMaxScaler` is fitted only on training features. The fitted scaler transforms both train and test data.
3. SMOTE is fitted/applied only to the scaled training data. The test set is never resampled.
4. `src/train.py` trains Logistic Regression, Random Forest and Support Vector Machine.
5. All models are evaluated on the original, untouched test labels/features using accuracy, precision and recall. Positive class is `1`.
6. Models are saved as `.joblib`; metrics are saved in `reports/model_comparison.csv`.

## Run
```powershell
python src/preprocess.py
python src/train.py
```

## DVC tracking
Initialize DVC once:
```powershell
dvc init
```
Track the source dataset:
```powershell
dvc add data/raw/synthetic_diabetes.xlsx
```
Track processed dataset versions:
```powershell
dvc add data/processed/train_original.csv
dvc add data/processed/test_original.csv
dvc add data/processed/train_scaled.csv
dvc add data/processed/test_scaled.csv
dvc add data/processed/train_smote.csv
```
After running training, track all trained models:
```powershell
dvc add models/logistic_regression.joblib
dvc add models/random_forest.joblib
dvc add models/support_vector_machine.joblib
```
DVC creates `.dvc` pointer files. Commit those pointer files to Git; the large data/model contents stay in DVC cache (and can be pushed to a configured remote).

## GitHub
```powershell
git init
git add .
git commit -m "Initial diabetes classification project"
```
Create an empty repository on GitHub, then connect it (replace the URL with your own):
```powershell
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/diabetes-classification-dvc.git
git push -u origin main
```

## Evidence for submission
Capture screenshots showing:
- `dvc status` (no changes after tracking)
- `dvc list` is not a general local listing command; show the `.dvc` files in Explorer instead.
- `git status` and the GitHub repository page with source code, README and `.dvc` pointer files.
- If a DVC remote is configured: `dvc push` output and remote configuration.

## Important
Do not apply SMOTE to the test set. Do not fit the scaler on the complete dataset. The test set is used only for final evaluation.

## Reference run results

The included pipeline was run on the supplied dataset with `random_state=42`:

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 0.9600 | 0.9856 | 0.9520 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 |
| Support Vector Machine | 0.9580 | 0.9809 | 0.9536 |

The Random Forest result is unusually high (1.0000 on all three metrics) for this synthetic dataset. Report the measured result honestly; do not claim this guarantees real-world performance.
