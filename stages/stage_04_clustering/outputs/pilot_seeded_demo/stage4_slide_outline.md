# Section 4: Clustering - slide-ready outline

> **Synthetic demonstration only.** These profiles describe assumptions built into the simulation and are not empirical Lingnan student segments.

## Slide 1 - What does clustering add?

**Key message:** Classification predicts the reported venue; clustering asks whether pre-outcome preferences and constraints form distinct profiles.

- 461 synthetic analysis-ready records
- 10 clustering features: 9 numeric and 1 categorical
- Venue is excluded from clustering and used only after the solution is fixed

**Speaker note:** Clustering is exploratory. There is no accuracy score because no ground-truth cluster label exists.

## Slide 2 - Which variables are allowed?

**Key message:** The inputs capture budget, tolerance, behaviour, dining importance, and dining company, while outcome and post-outcome fields are excluded.

- Include: weekly budget, walk/queue tolerance, crowd transfer, six importance ratings, dining company
- Exclude: venue label, satisfaction, meal spend, order items, comments, IDs, timestamps, demographics
- Numeric variables are standardized after log1p budget; categorical variables are one-hot encoded

## Slide 3 - Why three clusters?

**Key message:** K=3 has the highest silhouette, while the elbow is supportive but not sharp.

- Inertia falls by 549.8 (17.3%) from k=2 to k=3
- Silhouette peaks at k=3: **0.343** (moderate separation)
- k=4 silhouette falls to 0.226

![K-Means model selection](kmeans_model_selection.png)

## Slide 4 - Do other methods agree?

**Key message:** Ward largely reproduces the partition; DBSCAN agrees substantially but treats some observations as noise.

| Method | Clusters | Noise | Silhouette | Stability (mean ARI) |
|---|---:|---:|---:|---:|
| K-Means | 3 | 0 | 0.343 | 0.999 |
| Ward | 3 | 0 | 0.338 | 0.946 |
| DBSCAN | 3 | 12 | 0.361 | 0.887 |

- K-Means vs Ward ARI: **0.967**
- K-Means vs DBSCAN ARI: **0.749** (noise treated as a separate label)
- K-Means retains all rows and has the highest subsample stability

![Clustering method comparison](cluster_method_comparison.png)

![Cross-method agreement](cluster_method_agreement.png)

## Slide 5 - What are the three profiles?

**Key message:** The solution separates a large practical-value group, a smaller high-budget experience-oriented group, and a small low-budget/low-importance group.

| Profile | n | Share | Budget (HKD/week) | Main distinction |
|---|---:|---:|---:|---|
| Convenience-and-value oriented | 349 | 75.7% | 528 | High price, convenience, speed, and variety importance |
| High-budget experience-sensitive | 80 | 17.4% | 1131 | Highest taste and ambience importance; low convenience importance |
| Budget-constrained low-involvement | 32 | 6.9% | 194 | Lowest budget and generally lower importance ratings |

**Dining-company composition:**

| Profile | Mostly alone | Small group (2-3) | Large group (4+) |
|---|---:|---:|---:|
| High-budget experience-sensitive | 62.5% | 2.5% | 35.0% |
| Convenience-and-value oriented | 30.9% | 53.0% | 16.0% |
| Budget-constrained low-involvement | 3.1% | 93.8% | 3.1% |

![Selected K-Means profile heatmap](cluster_profile_heatmap.png)

## Slide 6 - Are the profiles associated with venue?

**Key message:** Venue differences are strong descriptively, but they are post-hoc and do not prove that clusters cause venue choice.

- Low-budget/low-involvement: 90.6% Campus canteen
- Convenience/value: 22.1% Campus canteen and 77.9% Fu Tai venues
- High-budget experience-sensitive: 35.0% Campus restaurant and 60.0% Fu Tai cafe/noodle/small shop

![Post-hoc venue association](cluster_venue_association.png)

## Slide 7 - Interpretation and limits

**Key message:** The result demonstrates a defensible clustering workflow on synthetic data, not a discovered population segment structure.

- Silhouette 0.343 is moderate, not proof of naturally separated groups
- The smallest profile contains only 32 rows
- No held-out test applies to unsupervised clustering; stability and internal indices replace accuracy
- DBSCAN's metrics use non-noise rows only
- Profile labels are descriptive summaries, not fixed personality types or causal findings
- Next step: repeat on a larger real sample before making student-facing recommendations

## One-sentence conclusion

> Among the tested methods, K-Means with k=3 provides the most stable and interpretable descriptive segmentation of the synthetic data, but the moderate silhouette and post-hoc venue association do not justify empirical or causal claims about Lingnan students.
