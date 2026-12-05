# Section 3: Classification and model evaluation

Status: implemented and validated on the synthetic educational track.

## Purpose

Predict the binary main-venue group:

- 0 = Campus main venue
- 1 = Fu Tai main venue

This is a method demonstration. High performance reflects patterns built into the
synthetic generator, not the predictive accuracy that would be obtained with real Lingnan
students.

## Data split

| Partition | Campus | Fu Tai | Total |
|---|---:|---:|---:|
| Training | 112 | 257 | 369 |
| Test | 28 | 64 | 92 |

The same stratified split is used by Sections 2 and 3.

## Validation protocol

- Stratified 5-fold cross-validation on the training set only.
- Fold-specific preprocessing: no scaling for Decision Tree, standardization for k-NN, and min-max scaling for SVM.
- Hyperparameters selected by mean CV accuracy.
- Main comparison metrics: Accuracy, Precision, Sensitivity, F1-score, and ROC-AUC.
- Positive class is Campus (=0), with the default 0.50 decision threshold.
- The test set is evaluated only after model selection.

## Compared models

Lecture 7 specifies Decision Tree, k-NN, and SVM as the model-comparison set. A majority baseline is retained only as a reference point.

| Model | Accuracy | Precision | Sensitivity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0.9348 | 0.8438 | 0.9643 | 0.9000 | 0.9869 |
| k-NN | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

All metrics use Campus as the positive class. A majority baseline is retained as a reference but is not part of the Decision Tree / k-NN / SVM comparison.

- Decision Tree preprocessing: median/mode imputation and one-hot encoding; numeric scaling is unnecessary.
- k-NN preprocessing: median/mode imputation, one-hot encoding, and numeric standardization.
- SVM preprocessing: median/mode imputation, one-hot encoding, and numeric min-max scaling, as recommended in Lecture 7.
- All preprocessing is fitted inside each CV training fold only.

Decision-tree test metrics:

- Accuracy: 0.9348
- Precision (Campus): 0.8438
- Sensitivity (Campus): 0.9643
- F1-score (Campus): 0.9000
- ROC-AUC: 0.9869
- Confusion matrix: 27/1 for Campus and 5/59 for Fu Tai

## Interpretation

k-NN reaches 100% across every tested k and both distances, and SVM reaches 100% on the held-out test set. These are diagnostic signals that the synthetic profiles are almost perfectly separable, not evidence that real students can be classified perfectly. The Decision Tree is the primary interpretable model; k-NN and SVM are predictive comparators.
Satisfaction ratings, meal spend, venue labels, comments, timestamps, and identifiers remain
excluded from the predictors.

## Run

```powershell
python stages/stage_03_classification_model_evaluation/scripts/run_classification_models.py
python -m unittest discover -s tests -v
```

## Main outputs

- `outputs/pilot_seeded_demo/stage3_classification_report.md`
- `outputs/pilot_seeded_demo/classification_cv_decision_tree.csv`
- `outputs/pilot_seeded_demo/classification_cv_knn.csv`
- `outputs/pilot_seeded_demo/classification_cv_svm.csv`
- `outputs/pilot_seeded_demo/classification_test_metrics.csv`
- `outputs/pilot_seeded_demo/classification_five_metric_comparison.csv`
- `outputs/pilot_seeded_demo/classification_five_metric_comparison.md`
- `outputs/pilot_seeded_demo/decision_tree.png`
- `outputs/pilot_seeded_demo/classification_confusion_matrix.png`
- `outputs/pilot_seeded_demo/classification_model_comparison.png`
