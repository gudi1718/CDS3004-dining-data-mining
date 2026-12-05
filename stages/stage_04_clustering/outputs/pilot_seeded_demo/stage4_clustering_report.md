# Section 4: Clustering

**Synthetic demonstration only. These clusters describe patterns in the simulation and are not empirical segments of Lingnan students.**

## 4.1 Research purpose

Explore whether the synthetic respondents form interpretable dining-preference and constraint profiles. Clustering is unsupervised: venue choice is excluded from all clustering inputs.

## 4.2 Feature policy

Included:

- Weekly dining budget, log-transformed
- Walk/queue tolerance
- Crowd-transfer behaviour
- Six importance ratings: price, taste, convenience, speed, variety, ambience
- Dining company

Excluded:

- Venue target and all venue-derived fields
- Satisfaction, meal spend, comments, identifiers, timestamps
- Order-item indicators, because they are close proxies of venue choice
- Year of study and residence from the primary segmentation, to avoid demographic dominance

The final clustering input has 10 raw features: 9 numeric and 1 categorical.

## 4.3 Preprocessing

- Numeric: median imputation and standardization after log1p budget.
- Categorical: most-frequent imputation and one-hot encoding.
- The transformed matrix has 461 rows and 11 columns.

## 4.4 Method selection

### K-Means

Candidate k = 2 through 8. The largest marginal inertia reduction occurs from k=2 to k=3 (**549.8**, **17.3%**), after which reductions diminish. The elbow is useful but **not sharply defined**. Silhouette is highest at k=3 (**0.343**), which indicates moderate rather than strong separation. The selected solution therefore relies primarily on the silhouette peak, with the elbow as supporting evidence. Both plots are saved as `kmeans_model_selection.png`.

### Ward hierarchical clustering

Ward is the primary hierarchical linkage because it minimizes the increase in within-cluster sum of squares and is suitable for compact groups in standardized feature space. Candidate k = 2 through 6; the selected solution is **k = 3**. Linkage sensitivity is recorded in `hierarchical_linkage_comparison.csv`.

### DBSCAN

MinPts = **10** after checking a grid from 4 to 20. The 10-nearest-neighbour distance curve is inspected and eps is set to the **95% percentile** of those distances: **eps = 1.999**. This yields **3 clusters** and **12 noise rows**. MinPts=8 gives the same 3-cluster structure at this eps; MinPts=10 is the more conservative density threshold, not a uniquely optimal value.

## 4.5 Comparison

| Method | Clusters | Noise | Silhouette | Stability (mean ARI) | CH | DB |
|---|---:|---:|---:|---:|---:|---:|
| K-Means | 3 | 0 | 0.343 | 0.999 | 147.69 | 1.05 |
| Ward | 3 | 0 | 0.338 | 0.946 | 143.36 | 1.03 |
| DBSCAN | 3 | 12 | 0.361 | 0.887 | 141.15 | 0.89 |

DBSCAN's internal indices use 449 non-noise rows only, so its silhouette is not directly comparable with methods that retain every row.

### Cross-method agreement

| Method pair | Adjusted Rand index | Normalised mutual information | Noise handling |
|---|---:|---:|---|
| K-Means vs Ward | 0.967 | 0.935 | All rows assigned |
| K-Means vs DBSCAN | 0.749 | 0.690 | DBSCAN noise treated as a separate label |
| Ward vs DBSCAN | 0.738 | 0.704 | DBSCAN noise treated as a separate label |

K-Means and Ward recover almost the same partition. DBSCAN agrees substantially but is less congruent because it labels 12 rows as noise and moves some high-budget cases into the large convenience/value group. These values quantify agreement, but they do not prove that an algorithm is correct because there is no ground-truth cluster label.

**Selected primary method: K-Means, k = 3.** It retains all 461 rows, has the highest subsample stability (0.999), and largely reproduces the Ward partition (ARI 0.967). DBSCAN provides partial triangulation (ARI 0.749). K-Means is the most suitable descriptive segmentation here, not a universally superior algorithm.

## 4.6 Selected K-Means profiles

| Profile | n | Share | Weekly budget | Walk/queue | Crowd transfer | Price | Taste | Convenience | Speed | Variety | Ambience |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| High-budget experience-sensitive | 80 | 17.4% | 1131 | 2.34 | 2.89 | 3.69 | 4.61 | 1.43 | 2.06 | 3.30 | 4.62 |
| Convenience-and-value oriented | 349 | 75.7% | 528 | 0.68 | 1.52 | 4.30 | 4.26 | 4.14 | 3.67 | 4.56 | 4.08 |
| Budget-constrained low-involvement | 32 | 6.9% | 194 | 2.03 | 2.91 | 2.03 | 1.91 | 1.91 | 2.91 | 3.09 | 2.06 |

Dining-company composition of the selected profiles:

| Profile | Mostly alone | Small group (2-3) | Large group (4+) |
|---|---:|---:|---:|
| High-budget experience-sensitive | 62.5% | 2.5% | 35.0% |
| Convenience-and-value oriented | 30.9% | 53.0% | 16.0% |
| Budget-constrained low-involvement | 3.1% | 93.8% | 3.1% |

The cluster sizes are uneven: the convenience/value profile contains 75.7% of rows, while the low-budget profile contains only 6.9%. The dining-company feature is descriptive and should not be interpreted as a causal segment driver.

Descriptive labels:

- **Budget-constrained low-involvement:** lowest budget and generally lower importance ratings; highest campus-canteen concentration in the post-hoc table.
- **Convenience-and-value oriented:** strong price, convenience, speed, and variety importance with low crowd transfer.
- **High-budget experience-sensitive:** highest budget, high taste and ambience importance, but low convenience importance and greater walk/crowd tolerance.

The labels are descriptive summaries, not fixed personality types. The smallest group contains only 32 synthetic rows, so its profile should be treated cautiously.

## 4.7 Post-hoc venue association

| Profile | Campus canteen | Campus restaurant | Fu Tai rice shop | Fu Tai chain fast food | Fu Tai cafe / noodle / small shop |
|---|---|---|---|---|---|
| Budget-constrained low-involvement | 90.6% | 6.2% | 0.0% | 0.0% | 3.1% |
| Convenience-and-value oriented | 22.1% | 1.1% | 29.8% | 29.2% | 17.8% |
| High-budget experience-sensitive | 0.0% | 35.0% | 3.8% | 1.2% | 60.0% |

Venue choice was not used to create or select clusters. This table is a descriptive check of whether the profiles align with different reported venues.

Post-hoc normalised mutual information: **0.271**. This is not a clustering performance score and was not used for model selection.

## 4.8 Figures

- `kmeans_model_selection.png`: elbow and silhouette across k
- `ward_dendrogram.png`: Ward hierarchy with the 3-cluster cut
- `dbscan_k_distance.png`: 10-NN curve and chosen eps
- `cluster_method_comparison.png`: internal validity and stability
- `cluster_pca_comparison.png`: PCA display of the three methods
- `cluster_profile_heatmap.png`: selected K-Means profile centroids
- `cluster_venue_association.png`: post-hoc venue composition
- `cluster_method_agreement.png`: ARI and NMI agreement across method pairs
- `stage4_dashboard.png`: one-page summary of model selection, method comparison, profiles, and post-hoc association
- `stage4_slide_outline.md`: slide-ready messages and speaker notes

## 4.9 Limitations

- The data are synthetic; clusters are generator-consistent patterns, not real student segments.
- Clustering has no ground-truth labels; internal indices and stability are heuristics, not accuracy, and no held-out predictive test applies.
- The 3-cluster solution is stable under K-Means, but the smallest group is small and the overall silhouette is moderate.
- DBSCAN discards noise, so its scores are not coverage-equivalent to K-Means or Ward.
- Profile labels are interpretive summaries and should not be presented as causal findings.
- Venue association is post-hoc and descriptive only.

## Reproduce

```powershell
python stages/stage_04_clustering/scripts/run_clustering_analysis.py
python -m unittest discover -s tests -v
```
