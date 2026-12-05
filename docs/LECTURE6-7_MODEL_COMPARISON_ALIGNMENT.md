# Lecture 6-7 alignment: validation and three-model comparison

Sources:

- `L6_Classification-III.pdf` (52 slides)
- `L7_Classification-IV.pdf` (36 slides)

## What the lectures require

| Lecture | Requirement | Project implementation |
|---|---|---|
| L6 pp.20-24 | Select models with validation or cross-validation | Stratified 5-fold CV on 369 training rows |
| L6 pp.23, 47 | Do not tune on the final test set | Test set evaluated once after model selection |
| L6 pp.29-40 | Report accuracy, precision, recall, F1, and confusion matrix | Accuracy, precision, sensitivity, F1-score, ROC-AUC, class report, and confusion matrices |
| L6 pp.42-50 | Use holdout and cross-validation correctly | Pre-existing 369/92 stratified split; training-only CV |
| L7 p.5 | Focus comparison on Decision Tree, k-NN, and SVM | All three compared on the same test set |
| L7 pp.9-14 | Tune k and scale numeric features for k-NN | k in {3,5,7,9,11,15,21}; Euclidean and Manhattan; standardization |
| L7 pp.16-25 | Tune SVM C, kernel, and gamma; scale inputs | Linear/RBF; C in {0.1,1,10}; gamma in {scale,0.01,0.1}; min-max scaling |
| L7 pp.33-35 | Fair comparison: same data, same metrics, no leakage | Same split and metrics; preprocessing fitted inside every training fold |
| L7 pp.27-32 | Threshold and ROC trade-off | ROC-AUC reported for every model |

## Fair comparison protocol

```text
461 analysis-ready synthetic rows
        |
        v
369 training rows + 92 held-out rows
        |
        v
Stratified 5-fold CV on training rows only
        |
        v
Tune Decision Tree, k-NN, and SVM independently
        |
        v
Refit each selected model on all 369 training rows
        |
        v
Evaluate all three once on the same 92 test rows
```

Selection metric: mean 5-fold CV accuracy. Precision, sensitivity, F1-score, and ROC-AUC are also reported. The positive class is Campus (=0).

## Preprocessing by model

| Model | Numeric preprocessing | Categorical preprocessing | Why |
|---|---|---|---|
| Decision Tree | Median imputation; no scaling | Most-frequent imputation; one-hot encoding | Trees split on thresholds and do not need scaling |
| k-NN | Median imputation; standardization | Most-frequent imputation; one-hot encoding | Distances are scale-sensitive |
| SVM | Median imputation; min-max scaling | Most-frequent imputation; one-hot encoding | Lecture 7 recommends scaling all attributes for SVM |

All preprocessing is fitted inside each CV training fold only.

## CV grids and selected settings

### Decision Tree

- Criteria: Gini and entropy
- Maximum depth: 2 through 8
- Selected: **entropy, max_depth=4**
- Mean CV accuracy: **0.9322**

### k-NN

- k: 3, 5, 7, 9, 11, 15, 21
- Distances: Euclidean and Manhattan
- Selected: **k=3, Euclidean, uniform weights**
- Mean CV accuracy: **1.0000**

### SVM

- Kernels: linear and RBF
- C: 0.1, 1, 10
- Gamma: scale, 0.01, 0.1 for RBF
- Selected: **RBF, C=1, gamma=scale**
- Mean CV accuracy: **0.9973**

## Held-out results

| Model | Accuracy | Precision | Sensitivity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0.9348 | 0.8438 | 0.9643 | 0.9000 | 0.9869 |
| k-NN | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Majority baseline | 0.6957 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

Positive class = Campus (=0). Values are held-out test metrics. ROC-AUC is threshold-independent; the other metrics use the default 0.50 threshold. The majority baseline is reference-only.

Test confusion matrices:

| Model | Campus correct | Campus to Fu Tai | Fu Tai to Campus | Fu Tai correct |
|---|---:|---:|---:|---:|
| Decision Tree | 27 | 1 | 5 | 59 |
| k-NN | 28 | 0 | 0 | 64 |
| SVM | 28 | 0 | 0 | 64 |

Test class totals: Campus = 28; Fu Tai = 64.

## Correct interpretation

The synthetic profiles are almost perfectly separable. Consequently:

- k-NN and SVM reaching 100% is a property of the simulation, not evidence that real Lingnan students are perfectly predictable.
- The Decision Tree is the most interpretable model and remains useful for explaining association patterns.
- Model choice should consider interpretability and deployment cost as well as predictive score.
- No result in this section is empirical evidence about real Lingnan students.

## Slide-ready wording

> We compared Decision Tree, k-NN, and SVM using the same stratified 369/92 split. Hyperparameters were selected by mean accuracy in stratified 5-fold cross-validation on the training rows only. The entropy decision tree at depth 4 achieved 93.48% held-out accuracy. k-NN and SVM both achieved 100%, consistent with near-perfect separability in the synthetic data. These results demonstrate the workflow and do not estimate real-world predictability.

## Claims to avoid

- Do not say SVM is universally better than Decision Tree.
- Do not call k-NN or SVM results real student behaviour.
- Do not interpret decision-tree feature importance as a causal effect.
- Do not describe the 100% scores as evidence of perfect real-world classification.
- Do not tune any model on the 92-row test set.

## Reproduce

```powershell
python stages/stage_03_classification_model_evaluation/scripts/run_classification_models.py
python -m unittest discover -s tests -v
```

Current suite: **28/28 tests passed**.

Note: 0.9431 is balanced accuracy, not ROC-AUC. The correct ROC-AUC for the selected Decision Tree is 0.9869.
