# Diabetes Classification Using Scikit-learn, Git and DVC

## 1. Project Overview

This project implements a machine learning pipeline for diabetes classification using Python and Scikit-learn.

The project demonstrates data preprocessing, class imbalance handling, machine learning model training, model evaluation, version control with Git and dataset/model tracking with DVC.

## 2. Dataset Description

- Dataset: `synthetic_diabetes.xlsx`
- Total records: 5,000
- Total columns: 16
- Target column: `diabetes`
- Class 0: Non-diabetic
- Class 1: Diabetic

The remaining columns are used as input features.

**Note:** This project uses a synthetic dataset for educational purposes.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Git and GitHub
- DVC (Data Version Control)
- Joblib

## 4. Data Preprocessing Workflow

The project follows these preprocessing steps:

1. Load the synthetic diabetes dataset.
2. Separate input features and target variable.
3. Split the dataset into training and testing sets using an 80/20 stratified split.
4. Apply Min-Max Scaling to normalize the feature values.
5. Apply SMOTE only to the scaled training data to handle class imbalance.
6. Keep the original test dataset unchanged for final evaluation.

**Important:** The scaler is fitted only on training data, and SMOTE is never applied to the test dataset.

## 5. Machine Learning Models

Three classification algorithms are implemented:

1. Logistic Regression
2. Random Forest Classifier
3. Support Vector Machine (SVM)

Each model is trained using the processed training data.

The trained models are saved in Joblib format.

## 6. Model Evaluation

All three models are evaluated using the original, untouched test dataset.

The evaluation metrics include:

- Accuracy
- Precision
- Recall

### Evaluation Results

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 96.00% | 98.56% | 95.20% |
| Random Forest | 100.00% | 100.00% | 100.00% |
| Support Vector Machine | 95.80% | 98.09% | 95.36% |

The Random Forest classifier achieved the highest reported performance on this synthetic dataset.

**Note:** The 100% Random Forest result should be interpreted cautiously. Performance on synthetic data does not guarantee similar results on real-world medical data.

Detailed results are available in:

- `reports/model_comparison.csv`
- `reports/model_comparison.json`

## 7. Project Structure

```text
diabetes_classification_project/
│
├── data/
│   ├── raw/
│   │   ├── synthetic_diabetes.xlsx
│   │   ├── synthetic_diabetes.xlsx.dvc
│   │   └── .gitignore
│   │
│   └── processed/
│       └── processed.dvc
│
├── models/
│   └── models.dvc
│
├── reports/
│   ├── model_comparison.csv
│   └── model_comparison.json
│
├── src/
│   ├── preprocess.py
│   └── train.py
│
├── Diabetes_Classification.ipynb
├── requirements.txt
├── README.md
└── .dvc/
```

## 8. Environment Setup

Open Windows PowerShell in the project directory.

Create a virtual environment:

```powershell
py -m venv .venv
```

Activate the environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install project dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 9. Run the Project

Run preprocessing:

```powershell
python src/preprocess.py
```

Train and evaluate the models:

```powershell
python src/train.py
```

The processed datasets, trained models and evaluation reports are saved in their respective directories.

## 10. Git and GitHub Version Control

Git is used to maintain project source code and documentation.

GitHub repository:

https://github.com/talhakhan00881-svg/Diabetes_Classification_Project

Useful commands:

```powershell
git status
git add .
git commit -m "Update diabetes classification project"
git push origin main
```

## 11. DVC Data and Model Tracking

DVC is used to track datasets and trained machine learning models.

The project tracks:

- Raw dataset: `data/raw/synthetic_diabetes.xlsx`
- Processed datasets: `data/processed/`
- Trained models: `models/`

DVC tracking commands used:

```powershell
dvc init
dvc add data/raw/synthetic_diabetes.xlsx
dvc add data/processed
dvc add models
```

DVC generates `.dvc` metadata files and corresponding `.gitignore` entries.

The metadata files are maintained in Git, while the actual data and model contents are stored in the local DVC cache.

Check DVC tracking status:

```powershell
dvc status
```

To upload tracked data to a configured DVC remote:

```powershell
dvc push
```

A DVC remote must be configured and authenticated before this upload command can succeed.

## 12. Evidence for Assignment Submission

The following evidence should be included:

1. Screenshot of successful `dvc status` output.
2. Screenshot showing DVC metadata files.
3. Screenshot of `git status` showing a clean working tree.
4. GitHub repository screenshot showing source code, README and DVC metadata files.
5. DVC remote upload evidence, if remote storage is required by the instructor.

## 13. Conclusion

This project demonstrates an end-to-end diabetes classification workflow using Scikit-learn, including data preprocessing, class imbalance handling, model training and evaluation.

Git and GitHub are used for source code version control, while DVC is used to track datasets and trained machine learning models.

The project provides practical experience with essential machine learning and MLOps concepts.