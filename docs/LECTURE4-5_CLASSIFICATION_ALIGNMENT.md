# Lecture 4-5 alignment: classification and decision trees

Sources:

- `L4_Classification-I.pdf` (23 slides)
- `L5_Classification-II.pdf` (29 slides)

## Short answer

Yes. Section 3 directly follows Lectures 4 and 5.

- Lecture 4 defines classification, `X` and `y`, training versus test data, decision-tree structure, recursive partitioning, and stopping.
- Lecture 5 defines Hunt's algorithm, Gini impurity, entropy, weighted impurity, information gain, and greedy split selection.

## Lecture mapping

| Lecture | Concept | Project implementation |
|---|---|---|
| L4 p.5 | Classification learns a mapping from `X` to predefined label `y` | Target is Campus versus Fu Tai; 26 raw predictors are used |
| L4 p.8 | Training data build the model; test data estimate unseen performance | 369 stratified training rows and 92 held-out test rows |
| L4 pp.10-16 | A tree follows attribute questions from root to leaf | Selected entropy tree and exported rules |
| L4 pp.20-21 | Recursive partitioning and stopping | `max_depth` candidates 2 through 8 |
| L4 p.23 | A good split creates purer child nodes | Gini and entropy criteria compared |
| L5 pp.6-10 | Hunt's recursive framework | Scikit-learn decision-tree learning on training rows |
| L5 pp.14-20 | Gini impurity, weighted impurity, and gain | Gini criterion included in the CV grid |
| L5 pp.22-25 | Entropy and information gain | Entropy criterion included in the CV grid |
| L5 pp.26-28 | Gini/entropy comparison and greedy tree learning | Best CV depth selected; tree rules and importances exported |

## Selected result

The stratified 5-fold CV selected an **entropy decision tree with `max_depth=4`**.

| Metric | Training CV | Held-out test |
|---|---:|---:|
| Accuracy | 0.9322 | 0.9348 |
| Balanced accuracy | 0.9311 | 0.9431 |
| Macro-F1 | 0.9218 | 0.9258 |
| ROC-AUC | 0.9331 | 0.9869 |

Test confusion matrix:

| Truth \ Prediction | Campus | Fu Tai |
|---|---:|---:|
| Campus | 27 | 1 |
| Fu Tai | 5 | 59 |

## k-NN connection

k-NN is not a decision-tree method from Lectures 4-5, but it is a natural classification extension of Lecture 3's similarity and nearest-neighbour material. It is included only as a similarity-based comparator.

All tested k-NN settings reached 100% CV and test scores. This indicates that the synthetic profiles are almost perfectly separable; it is not evidence that real Lingnan students could be classified perfectly.

## Correct wording

> We compared Gini and entropy decision trees over depths 2-8 using stratified 5-fold cross-validation on the 369 training rows. The entropy tree at depth 4 achieved the best mean CV accuracy. We then refitted it on the full training set and evaluated it once on the 92 held-out synthetic rows. The broader model comparison adds k-NN and SVM under the fair protocol in Lectures 6-7.

See `LECTURE6-7_MODEL_COMPARISON_ALIGNMENT.md` for the completed three-model comparison.

## Claims to avoid

- Do not claim that the tree identifies causal drivers of student behaviour.
- Do not report 93.5% as real-world predictive accuracy.
- Do not describe feature importance as proof that a measured factor causes Fu Tai choice.
- Do not use the k-NN 100% result as evidence that real students are perfectly separable.
