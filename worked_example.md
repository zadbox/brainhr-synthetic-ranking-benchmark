# A qualified candidate excluded by filtering

Mission `r5-eval-00` concerns an Executive Assistant. The generated offer requires Meeting minutes, Microsoft Office, Records management. Candidate `r5-eval-00-c000` presents the role “Senior Executive Assistant”.

| Field | Observed value |
|---|---|
| Generator mandatory qualification (`phi_gt`) | 1 |
| Generator graded relevance (0–4) | 4.0 |
| Pre-ranking eligibility (`eligible`) | 0 |
| Ungated vector score, bonus multiplier zero | 0.2473 |
| Language / rendering template | en / t7 |

This candidate contributes one to the count of **qualified candidates removed**. Both reference labels come from the synthetic generator. We selected the first qualified exclusion in mission/candidate identifier order to illustrate the calculation.

[Full inputs and generated references](dataset/evaluation.jsonl) · [Candidate-level scores](results/interventions.csv) · [Per-mission metrics](results/paired_missions.csv)
