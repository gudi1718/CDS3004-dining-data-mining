# Section 3: Classification and Model Evaluation

**Synthetic demonstration only. The classifiers can recover patterns built into the simulation; this is not empirical evidence about Lingnan students.**

## 3.1 Classification data

- Target: `venue_group_binary_futai`
  - 0 = Campus main venue
  - 1 = Fu Tai main venue
- Training rows: **369**
  - Campus: **112**
  - Fu Tai: **257**
- Test rows: **92**
  - Campus: **28**
  - Fu Tai: **64**
- Predictors: 9 numeric, 3 categorical, 14 binary (26 raw predictors; 33 encoded model inputs)
- Excluded: exact venue labels, satisfaction ratings, meal spend, comments, timestamps, identifiers

The pre-existing stratified split is reused, so the test rows remain the same across Sections 2 and 3.

## 3.2 Validation protocol

- **Stratified 5-fold cross-validation on the training set only**
- Fold-specific median/mode imputation and one-hot encoding
- Decision Tree uses no numeric scaling; k-NN standardizes numeric features; SVM min-max scales numeric features
- Hyperparameters selected by mean CV accuracy, following the course template
- The 92-row test set is evaluated only after model selection
- Positive class for precision, sensitivity, F1-score, and ROC-AUC is **Campus (=0)**
- Primary comparison models: **Decision Tree, k-NN, and SVM**

## 3.3 Decision-tree selection

Following Lecture 5, both Gini and entropy criteria are evaluated. Candidate depths are 2 through 8. Selection uses 5-fold mean accuracy; precision, sensitivity, F1-score, and ROC-AUC are also reported. Lower depth wins when CV scores tie.

| Criterion | Depth | CV accuracy | CV precision | CV sensitivity | CV F1 | CV ROC-AUC | Selected |
|---|---:|---:|---:|---:|---:|---|
| entropy | 2 | 0.8808 +/- 0.0356 | 0.7432 | 0.9466 | 0.8301 | 0.9040 |  |
| entropy | 3 | 0.8754 +/- 0.0412 | 0.7351 | 0.9466 | 0.8245 | 0.9282 |  |
| entropy | 4 | 0.9322 +/- 0.0243 | 0.8619 | 0.9285 | 0.8933 | 0.9331 | YES |
| entropy | 5 | 0.9240 +/- 0.0282 | 0.8650 | 0.8925 | 0.8771 | 0.9216 |  |
| entropy | 6 | 0.9240 +/- 0.0255 | 0.8777 | 0.8747 | 0.8751 | 0.9091 |  |
| entropy | 7 | 0.9294 +/- 0.0266 | 0.8929 | 0.8747 | 0.8829 | 0.9139 |  |
| entropy | 8 | 0.9294 +/- 0.0266 | 0.8929 | 0.8747 | 0.8829 | 0.9139 |  |
| gini | 2 | 0.8808 +/- 0.0356 | 0.7432 | 0.9466 | 0.8301 | 0.9040 |  |
| gini | 3 | 0.8808 +/- 0.0356 | 0.7432 | 0.9466 | 0.8301 | 0.9276 |  |
| gini | 4 | 0.9214 +/- 0.0233 | 0.8414 | 0.9198 | 0.8775 | 0.9165 |  |
| gini | 5 | 0.9186 +/- 0.0260 | 0.8450 | 0.9020 | 0.8701 | 0.9145 |  |
| gini | 6 | 0.9267 +/- 0.0240 | 0.8697 | 0.8929 | 0.8799 | 0.9159 |  |
| gini | 7 | 0.9240 +/- 0.0308 | 0.8746 | 0.8747 | 0.8731 | 0.9105 |  |
| gini | 8 | 0.9294 +/- 0.0341 | 0.9012 | 0.8656 | 0.8813 | 0.9113 |  |

Selected tree: **criterion=entropy, max_depth=4**.

## 3.4 k-NN selection

k-NN is the nearest-neighbour comparator from Lecture 7. Candidate k values are 3, 5, 7, 9, 11, 15, and 21; Euclidean and Manhattan distances are both checked with uniform weights. Selection uses mean CV accuracy, with smaller k breaking ties.

| k | Metric | CV accuracy | CV precision | CV sensitivity | CV F1 | CV ROC-AUC | Selected |
|---:|---|---:|---:|---:|---:|---|
| 3 | euclidean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | YES |
| 5 | euclidean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 7 | euclidean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 9 | euclidean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 11 | euclidean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 15 | euclidean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 21 | euclidean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 3 | manhattan | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 5 | manhattan | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 7 | manhattan | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 9 | manhattan | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 11 | manhattan | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 15 | manhattan | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |
| 21 | manhattan | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |  |

Selected k-NN: **k=3, metric=euclidean**.

## 3.5 SVM selection

SVM is the maximum-margin classifier from Lecture 7. Linear and RBF kernels are compared. The RBF grid checks `C` in {0.1, 1, 10} and `gamma` in {scale, 0.01, 0.1}. Numeric features use min-max scaling inside each CV fold, as recommended in Lecture 7. Selection uses mean CV accuracy; exact ties prefer stronger regularisation (lower C), then a smoother RBF kernel.

| Kernel | C | Gamma | CV accuracy | CV precision | CV sensitivity | CV F1 | CV ROC-AUC | Selected |
|---|---:|---|---:|---:|---:|---:|---|
| linear | 0.1 | scale | 0.9756 +/- 0.0101 | 0.9426 | 0.9822 | 0.9611 | 0.9967 |  |
| linear | 1 | scale | 0.9702 +/- 0.0133 | 0.9336 | 0.9731 | 0.9522 | 0.9953 |  |
| linear | 10 | scale | 0.9620 +/- 0.0159 | 0.9186 | 0.9636 | 0.9392 | 0.9850 |  |
| rbf | 0.1 | scale | 0.9946 +/- 0.0066 | 0.9830 | 1.0000 | 0.9913 | 0.9998 |  |
| rbf | 0.1 | 0.01 | 0.5859 +/- 0.1779 | 0.5286 | 0.4715 | 0.3149 | 0.9822 |  |
| rbf | 0.1 | 0.1 | 0.9919 +/- 0.0066 | 0.9746 | 1.0000 | 0.9870 | 0.9998 |  |
| rbf | 1 | scale | 0.9973 +/- 0.0054 | 0.9913 | 1.0000 | 0.9956 | 1.0000 | YES |
| rbf | 1 | 0.01 | 0.9784 +/- 0.0138 | 0.9356 | 1.0000 | 0.9663 | 0.9981 |  |
| rbf | 1 | 0.1 | 0.9946 +/- 0.0066 | 0.9830 | 1.0000 | 0.9913 | 0.9998 |  |
| rbf | 10 | scale | 0.9946 +/- 0.0066 | 0.9913 | 0.9909 | 0.9909 | 1.0000 |  |
| rbf | 10 | 0.01 | 0.9811 +/- 0.0108 | 0.9499 | 0.9913 | 0.9698 | 0.9979 |  |
| rbf | 10 | 0.1 | 0.9919 +/- 0.0066 | 0.9830 | 0.9909 | 0.9866 | 0.9998 |  |

Selected SVM: **kernel=rbf, C=1, gamma=scale**.

## 3.6 Final held-out model comparison

The primary comparison uses Decision Tree, k-NN, and SVM on the same 92-row held-out synthetic test set. The majority baseline is retained only as a reference point.

| Model | Accuracy | Precision | Sensitivity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0.9348 | 0.8438 | 0.9643 | 0.9000 | 0.9869 |
| k-NN | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Majority baseline | 0.6957 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

### Decision Tree

|  | pred_campus | pred_futai |
|---|---|---|
| true_campus | 27 | 1 |
| true_futai | 5 | 59 |

### k-NN

|  | pred_campus | pred_futai |
|---|---|---|
| true_campus | 28 | 0 |
| true_futai | 0 | 64 |

### SVM

|  | pred_campus | pred_futai |
|---|---|---|
| true_campus | 28 | 0 |
| true_futai | 0 | 64 |

### Majority baseline

|  | pred_campus | pred_futai |
|---|---|---|
| true_campus | 0 | 28 |
| true_futai | 0 | 64 |



## 3.7 Decision-tree interpretation

Top feature importances from the selected tree:

| Feature | Importance |
|---|---:|
| bool__order_western_fast_food | 0.4293 |
| cat__dining_company_自己一個食為主 | 0.2331 |
| num__importance_price | 0.1037 |
| num__importance_speed | 0.0949 |
| bool__order_dim_sum | 0.0415 |
| num__walk_queue_score | 0.0245 |
| num__importance_variety | 0.0224 |
| bool__order_rice_plate | 0.0208 |
| bool__meal_lunch_peak | 0.0156 |
| num__weekly_budget_hkd | 0.0142 |
| cat__year_of_study_Year 1 | 0.0000 |
| cat__year_of_study_Year 3 | 0.0000 |

The full tree rules and feature-importance table are saved with the outputs. Feature importance describes the fitted synthetic model; it does not establish a real-world cause.

## Interpretation

The synthetic profiles are strongly separable. High classification performance therefore demonstrates that the workflow can recover patterns deliberately built into the generator. It does **not** estimate how accurately real Lingnan students can be classified. Decision Tree is the most interpretable model; k-NN and SVM are predictive comparators. Model choice should account for both performance and interpretability, not accuracy alone.

## Reproduce

```powershell
python stages/stage_03_classification_model_evaluation/scripts/run_classification_models.py
python -m unittest discover -s tests -v
```

## Outputs

- `classification_cv_decision_tree.csv`
- `classification_cv_knn.csv`
- `classification_cv_svm.csv`
- `classification_model_comparison.csv`
- `classification_test_metrics.csv`
- `classification_test_predictions.csv`
- `classification_confusion_matrices.json`
- `decision_tree_feature_importance.csv`
- `decision_tree_rules.txt`
- `decision_tree.png`
- `classification_model_comparison.png`
- `classification_confusion_matrix.png`
- `classification_manifest.json`
