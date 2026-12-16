# Experiment Log

Chronological record of experiments, decisions and unsuccessful trials. Validation numbers are ROC-AUC unless stated. N = Noora Odeh, M = Mala' Raie.

## Data preparation

| Date | Who | Step / trial | Result | Decision |
| --- | --- | --- | --- | --- |
| 14 Dec | N | First read of `diabetic_data.csv` with default `pd.read_csv` | `?` was read as text, not as missing; missing values were invisible | Read with `na_values="?"` |
| 14 Dec | N | Re-read with `na_values="?"` but default NA handling | pandas also turned the string `None` in `max_glu_serum` and `A1Cresult` into missing, although it means "test not performed" | Added `keep_default_na=False` so `None` stays a category |
| 14 Dec | N | Missing-value check | weight 96.9%, medical_specialty 49.1%, payer_code 39.6%, race 2.2% | Dropped weight and payer_code; kept the others with a "Missing" category |
| 14 Dec | N | Remove expired / hospice encounters (discharge codes 11, 13, 14, 19, 20, 21) | 2,423 rows removed | Kept: these patients cannot be readmitted (leakage of a trivial rule) |
| 14 Dec | N | Repeated-patient check | 69,990 patients, 16,341 with several visits, max 40 | Use a stratified **group** split by `patient_nbr` |
| 14 Dec | N | Stratified group split 80/20 | Train 79,625, test 19,718, 0 shared patients, positive rate 11.46% / 11.10% | Test set frozen until final evaluation |
| 14 Dec | N | Diagnosis grouping (716 / 748 / 789 ICD-9 codes) | 9 categories + Missing | Kept |
| 14 Dec | N | Constant columns | `examide`, `citoglipton` | Dropped |
| 14 Dec | N | IQR outlier check | Up to 16.5% flagged in visit counts, because the IQR of mostly-zero columns is 0 | No outliers removed (valid clinical values) |
| 14 Dec | N | **Unsuccessful:** running Colab cells out of order (new cells were inserted above older ones) | `NameError` / `KeyError` (`df` not defined, columns already dropped) | Rebuilt the notebook in a fixed order; later moved to scripts |

## KNN from scratch and Experiments 1-2

| Date | Who | Step / trial | Result | Decision |
| --- | --- | --- | --- | --- |
| 14 Dec | N | Toy example (3 points), hand-checked | Distances 1, 5.83, 1.41; k = 2 → 1.0, k = 3 → 0.667 | Implementation logic confirmed |
| 14 Dec | N | Verification vs scikit-learn, 5,000 train / 500 validation, k = 15 | 500/500 identical, max probability difference 0.0 | Extended to k = 1, 5, 15, 51: all identical |
| 14 Dec | N | Exp. 1 raw vs scaled (10,000-row sample) | KNN 0.560 → 0.611, SVM 0.541 → 0.593, Tree 0.633 → 0.633 | Scaling kept for distance-based models |
| 14 Dec | N | Exp. 2 SelectKBest(30) / PCA(20) | KNN 0.611 → 0.624 (KBest), 0.607 (PCA); LR 0.645 → 0.652 / 0.646 | **Negative result:** PCA did not help and loses interpretability |
| 14 Dec | N | Provisional app model: LR + SelectKBest, threshold 0.20 | Working app | Replaced later by the final model |
| 15 Dec | N | Moved from the Colab notebook to Python scripts (`common.py`, `01`-`05`) | All numbers identical to Colab (seed 42) | Scripts are the reproducible version |

## Models and Experiments 3-5

| Date | Who | Step / trial | Result | Decision |
| --- | --- | --- | --- | --- |
| 15 Dec | M | Baseline + 5 classifiers at threshold 0.5 | RF accuracy 0.882 with recall 0.002; NB recall 0.967 with accuracy 0.158 | Accuracy rejected as selection metric |
| 16 Dec | M | **Unsuccessful:** Exp. 3 tuning on a single validation split | Worked, but the brief requires cross-validation | Replaced by grouped 5-fold CV |
| 16 Dec | M | Exp. 3 grouped 5-fold CV | Best: RF depth 10 (0.666), LR C = 0.1 (0.663), Tree depth 6 (0.646), KNN k = 201 (0.638) | Tree and RF settings unchanged; LR C changed 0.01 → 0.1 |
| 16 Dec | M | **Slow trial:** RF with `max_depth=None` inside 5-fold CV | About 15 minutes on a laptop; CV 0.642 (overfits) | Kept in results as evidence of overfitting |
| 16 Dec | M | Exp. 4 thresholds 0.00-1.00, cost 5 × FN + FP | RF at 0.5: recall 0.000; at 0.14: recall 0.367, cost 9,505 → 8,409 | RF threshold 0.14 |
| 16 Dec | M | Exp. 4 re-run after LR change | RF unchanged (0.14); LR threshold 0.16 → 0.14 | Updated |
| 16 Dec | M | Exp. 5 robustness, first run | Used the old LR settings (C = 0.01, threshold 0.16) | Re-run with C = 0.1, threshold 0.14 |
| 16 Dec | M | Exp. 5 final | Noise: no effect; missing values: AUC −0.026 (RF), false positives 2,389 → 4,004; age ≥ 65: AUC −0.02 | Missing values documented as the main failure case |
| 16 Dec | M | Final test evaluation (single use of the test set) | RF @ 0.14: ROC-AUC 0.668, recall 0.369, precision 0.225, cost 9,681 | Matches validation; final model |
| 16 Dec | N | App switched to final RF + threshold 0.14 (`11_train_app_model.py`) | Default patient 10.1% (low), high-risk patient 28.0% (high) | Final app |

## Repository and process issues

| Date | Who | Issue | Fix |
| --- | --- | --- | --- |
| 15 Dec | N | First commits went to `main` before a personal branch existed | Later work on `name/task` branches with pull requests |
| 15 Dec | N | Branch `noora/data-prep-knn` could not be pushed while a branch named `noora` existed | Deleted `noora`, pushed again |
| 16 Dec | N | PR #1 was merged after only its first commit; later commits stayed on the branch | Opened a second PR for the remaining commits |
| 16 Dec | M | Model scripts numbered 03-07 clashed with existing 03-05 | Renamed to 06-10 |
| 16 Dec | N | Temporary review copies (`review_*.py`) committed by mistake | Removed before merging |
