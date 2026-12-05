# Lecture 8-9 alignment: clustering

Sources:

- `L8_Clustering-I.pdf` (37 slides)
- `L9_Clustering-II (1).pdf` (54 slides)

## Short answer

Yes. Section 4 should compare **K-Means, hierarchical clustering, and DBSCAN**. Clustering has no ground-truth class label, so there is no "accuracy" comparison. The defensible question is which method produces the most stable, internally coherent, complete, and interpretable structure for this feature set.

## Lecture-to-project mapping

| Lecture | Concept | Project implementation |
|---|---|---|
| L8 pp.5-7 | Clustering is unsupervised | Venue labels are excluded from all clustering inputs |
| L8 pp.10-12 | Clustering is exploratory and may have no unique answer | Method selection uses several criteria, not one score |
| L8 pp.13-17 | Centroid, hierarchical, and density approaches | K-Means, Ward, and DBSCAN are all run |
| L8 p.16 | Distance-based clustering requires scaling | Numeric features are standardized |
| L8 pp.19-27 | K-Means assignment, centroid update, convergence | `KMeans`, k=2-8, 50 initialisations; final fit uses 100 |
| L8 pp.28-30 | SSE and elbow are used to choose K | SSE elbow and silhouette are reviewed; silhouette is primary, elbow is supportive but not sharp |
| L8 pp.31-35 | K-Means assumes compact clusters and is noise-sensitive | Limitations acknowledged; DBSCAN and Ward used as alternatives |
| L9 pp.6-11 | Agglomerative clustering merges closest clusters | Ward agglomerative clustering is fitted |
| L9 pp.16-31 | Single, complete, average, and Ward linkage differ | All four linkages are checked from k=2-6 |
| L9 pp.32-35 | Dendrogram supports cutting the hierarchy | Ward dendrogram and 3-cluster cut are exported |
| L9 pp.41-45 | DBSCAN uses core, border, and noise points | DBSCAN is fitted; 12 noise rows are retained and quantified separately |
| L9 p.46 | Use the k-distance graph to choose eps; start MinPts around 4 | 10-NN curve is exported; MinPts grid spans 4-20 |
| L9 pp.47-49 | DBSCAN handles irregular shapes/noise but struggles with varying density | DBSCAN's lower stability, partial cross-method agreement, and excluded noise are explicitly reported |

## Final comparison

| Method | Clusters | Noise | Silhouette | Stability (mean ARI) | CH | DB |
|---|---:|---:|---:|---:|---:|---:|
| K-Means | 3 | 0 | 0.343 | 0.999 | 147.69 | 1.05 |
| Ward | 3 | 0 | 0.338 | 0.946 | 143.36 | 1.03 |
| DBSCAN | 3 | 12 | 0.361 | 0.887 | 141.15 | 0.89 |

DBSCAN's metrics use 449 non-noise rows only. They are not directly coverage-equivalent to K-Means and Ward, which retain all 461 rows.

## Cross-method agreement

| Method pair | ARI | NMI |
|---|---:|---:|
| K-Means vs Ward | 0.967 | 0.935 |
| K-Means vs DBSCAN | 0.749 | 0.690 |
| Ward vs DBSCAN | 0.738 | 0.704 |

DBSCAN noise is treated as a separate label for these calculations. The agreement values are descriptive triangulation, not accuracy.

## Why K-Means is the primary segmentation

1. It retains all 461 rows.
2. It has the strongest repeated-subsample stability: mean ARI 0.999, minimum ARI 0.978.
3. Silhouette peaks at k=3 (0.343), with the elbow as supporting rather than decisive evidence.
4. Ward recovers an almost identical partition (ARI 0.967); DBSCAN agrees substantially
   (ARI 0.749) after treating its 12 noise rows as a separate label.
5. Its centroid profiles are the easiest to interpret and present.

This does not mean K-Means is universally superior. It is the most suitable choice for this specific descriptive segmentation.

## Selected K-Means profiles

| Profile | n | Share | Budget (HKD/week) | Price | Taste | Convenience | Speed | Variety | Ambience |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| High-budget experience-sensitive | 80 | 17.4% | 1131 | 3.69 | 4.61 | 1.43 | 2.06 | 3.30 | 4.62 |
| Convenience-and-value oriented | 349 | 75.7% | 528 | 4.30 | 4.26 | 4.14 | 3.67 | 4.56 | 4.08 |
| Budget-constrained low-involvement | 32 | 6.9% | 194 | 2.03 | 1.91 | 1.91 | 2.91 | 3.09 | 2.06 |

Dining-company composition of the same three profiles:

| Profile | Mostly alone | Small group (2-3) | Large group (4+) |
|---|---:|---:|---:|
| High-budget experience-sensitive | 62.5% | 2.5% | 35.0% |
| Convenience-and-value oriented | 30.9% | 53.0% | 16.0% |
| Budget-constrained low-involvement | 3.1% | 93.8% | 3.1% |

## DBSCAN parameter honesty

- MinPts grid: 4, 6, 8, 10, 12, 15, 20.
- eps grid uses the 75th to 99th percentile of each k-NN distance curve.
- Final display: MinPts=10, eps=1.999, 3 clusters, 12 noise rows.
- MinPts=8 gives the same 3-cluster structure at a similar eps.
- MinPts=10 is a more conservative density threshold, not a uniquely optimal value.

The 10-NN curve shows a sharp rise near the far-right tail. The 95th-percentile value is used as a documented heuristic and is shown on the figure.

## Post-hoc venue association

Venue was not used in clustering. It is examined only after the K-Means solution is fixed.

| Profile | Campus canteen | Campus restaurant | Fu Tai rice shop | Fu Tai chain fast food | Fu Tai cafe/small shop |
|---|---:|---:|---:|---:|---:|
| Budget-constrained low-involvement | 90.6% | 6.2% | 0.0% | 0.0% | 3.1% |
| Convenience-and-value oriented | 22.1% | 1.1% | 29.8% | 29.2% | 17.8% |
| High-budget experience-sensitive | 0.0% | 35.0% | 3.8% | 1.2% | 60.0% |

Post-hoc NMI = 0.271. It is not a clustering accuracy score and was not used to select any model.

## Slide-ready wording

> We compared K-Means, Ward hierarchical clustering, and DBSCAN on the same scaled pre-outcome feature set. K-Means at k=3 retained all observations and was the most stable under repeated subsampling (mean ARI 0.999). Its partition closely matched Ward (ARI 0.967) and agreed substantially with DBSCAN (ARI 0.749) when noise was retained as a separate label. We therefore use K-Means as the primary descriptive segmentation, while treating the other methods as triangulation rather than proof of a uniquely correct clustering.

## Claims to avoid

- Do not call clustering "93% accurate" or assign any accuracy score without labels.
- Do not say K-Means is universally better than Ward or DBSCAN.
- Do not compare DBSCAN's silhouette directly with methods that retain all rows without noting the 12 discarded noise points.
- Do not call the profile labels fixed personality types.
- Do not claim clusters cause venue choice.
- Do not treat synthetic clusters as real Lingnan student segments.

## Current validation

- 37/37 tests passed.
- Outcome excluded from clustering features.
- All three methods and all four hierarchical linkages recorded.
- Cross-method ARI/NMI agreement is exported and tested.
- Required figures and the one-page dashboard exist.
- Slide-ready outline includes the synthetic limitation, post-hoc caveat, and no-accuracy warning.
- Profile shares sum to 1 and assignment covers all 461 rows exactly once.
