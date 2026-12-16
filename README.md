# Diabetes 30-Day Readmission: Decision Support System

A machine learning decision-support system that flags diabetic patients at high risk of being readmitted to hospital within 30 days of discharge, so the hospital follow-up team can prioritise them.

Semester project, Data Mining & Machine Learning, Computer Engineering, An-Najah National University.

## Problem and decision

| | |
| --- | --- |
| **User** | Hospital follow-up (care-transition) team |
| **Decision** | Schedule post-discharge follow-up (call, early appointment, medication review) for high-risk patients |
| **Target** | `1` = readmitted within 30 days, `0` = not readmitted or readmitted after 30 days |
| **Cost of errors** | Missing a readmission (false negative) is assumed to cost **5×** an unnecessary follow-up (false positive) |

Because only 11.4% of encounters are readmitted within 30 days, accuracy is misleading: a model that never flags anyone reaches 88.6% accuracy. Models are compared with ROC-AUC, precision, recall, F1 and the cost of errors, and the decision threshold is chosen on validation data.

## Dataset

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI Machine Learning Repository, Strack et al., 2014): 101,766 hospital encounters, 50 columns.

The data files are not stored in this repository. Download the dataset from UCI and place `diabetic_data.csv` and `IDS_mapping.csv` in the project root.

## Setup

```bash
python -m pip install -r requirements.txt
```

Tested with Python 3.12 and scikit-learn 1.6.1. All random steps use `SEED = 42`.

## How to run

Run the scripts from the project root, in order. Each script prints its results and saves tables and figures to `results/`.

| Script | Purpose |
| --- | --- |
| `common.py` | Shared code: cleaning rules, stratified group split by patient, preprocessing pipeline |
| `knn_scratch.py` | KNN implemented from scratch with NumPy (run it to see a small hand-traceable example) |
| `01_eda.py` | Missing values, class balance, outliers, repeated patients, data dictionary |
| `02_knn_verification.py` | From-scratch KNN vs scikit-learn on the same inputs |
| `03_experiment1_scaling.py` | Experiment 1: raw vs scaled features |
| `04_experiment2_features.py` | Experiment 2: all features vs SelectKBest vs PCA |
| `06_baseline_models.py` | Baseline and five classifiers |
| `07_hyperparameter_tuning.py` | Experiment 3: tuning with grouped 5-fold cross-validation, underfitting/overfitting |
| `08_roc_threshold.py` | Experiment 4: ROC curves, confusion matrices, cost-based threshold |
| `09_robustness.py` | Experiment 5: missing values, noise and distribution shift |
| `10_final_evaluation.py` | Final evaluation on the untouched test set |
| `11_train_app_model.py` | Trains the final model on the full training set and saves `app/model.joblib` |

Run the app:

```bash
python 11_train_app_model.py
cd app
python -m streamlit run app.py
```

## Leakage prevention

- Rows of patients who died or were discharged to hospice are removed (they cannot be readmitted).
- `readmitted`, `encounter_id` and `patient_nbr` are never used as features.
- Train/test (80/20) and train/validation splits are **grouped by patient** and stratified, so no patient appears on both sides (69,990 patients, 16,341 with several visits).
- Imputation, scaling, one-hot encoding, feature selection and PCA are inside scikit-learn pipelines and are fitted on training folds only.
- The test set is used once, in `10_final_evaluation.py`, after the model and threshold were fixed on validation data.

## Key results

| Step | Result |
| --- | --- |
| KNN from scratch | Identical to scikit-learn on 500 validation points for k = 1, 5, 15, 51 |
| Experiment 1 | Scaling raised validation ROC-AUC by about 0.05 for KNN and SVM; Decision Tree unchanged |
| Experiment 2 | Top 30 features (ANOVA F) improved KNN from 0.611 to 0.624; strongest feature: `number_inpatient` |
| Experiment 3 | Best cross-validated ROC-AUC: Random Forest (max_depth = 10) 0.666, Logistic Regression 0.663 |
| Experiment 4 | Threshold 0.14 chosen on validation; at 0.5 the Random Forest detected no readmissions |
| Final test (Random Forest, threshold 0.14) | ROC-AUC 0.668, recall 0.369, precision 0.225, F1 0.280, accuracy 0.789 |

## Limitations

- Predictive power is modest (ROC-AUC ≈ 0.67): about 37% of readmissions are detected at the chosen threshold.
- The risk score is not a calibrated probability.
- The 5:1 cost ratio is an assumption; a different ratio changes the threshold.
- Data are from US hospitals, 1999-2008, and may not transfer to other settings.
- The app asks for 10 inputs and fills the other features with the most common training values.

## Team

- **Noora Odeh**: data preparation, EDA, KNN from scratch and verification, Experiments 1-2, Streamlit app
- **Mala' Raie**: baseline and model comparison, Experiments 3-5, final evaluation
