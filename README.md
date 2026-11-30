# BRAINHR synthetic recruitment ranking benchmark

This release contains 60 fictional recruitment missions, 60 offers and 1,500 candidate–offer pairs, with the evaluator and the exact scores used in the revision. The **30 evaluation missions are the statistical units**. Calibration uses another 30 missions. CVs, candidate identities, contact strings and organizations in this benchmark are generated. Relevance and mandatory qualification are generator references. They do not record recruiter decisions. The paper's historical Tables 2 and 3 describe different data.

## Inspect a mission

A [worked candidate example](worked_example.md) shows a qualified profile excluded by the initial gate. Each line in [evaluation.jsonl](dataset/evaluation.jsonl) or [calibration.jsonl](dataset/calibration.jsonl) contains one offer and 25 candidates. For example, line 30 of the evaluation file is mission `r5-eval-29`. Use `cv_text` for original synthetic text and `cv_gold` for the structured generator input used by the pre-ranker. The other candidate fields are for evaluation only. `phi_gt` records satisfaction of mandatory criteria and the experience requirement; `relevance` is the graded balanced generator reference on a 0–4 scale. Shortlist relevance uses grade ≥3. In the archived files `evaluation.csv` and `result.json`, the legacy column `qualified` counts grade ≥3; `interventions.csv:qualified` is the independent mandatory-eligibility label. Neither label is estimated by the evaluated system.

The benchmark includes seven occupational domains, seven profile archetypes and eight CV templates. The [composition](results/composition.json) gives exact counts for each split. Some profiles present equivalent terminology or omit an explicit skills list. Calibration and evaluation share domains and the generator, although their candidate, mission, offer and layout identifiers are disjoint. The [split audit](results/leakage.json) checks exact text and word five-gram Jaccard ≥0.80 across splits. A separate [adapter-training overlap audit](results/adapter_training_overlap.json) compared the 750 test CVs against 4,179 distinct retained training CV texts and the 30 test offers against 211 distinct available training offer texts. There were zero exact matches or five-gram Jaccard matches ≥0.80 in either comparison. Training offer text was available in 4,135/5,994 rows. These checks cannot detect every kind of semantic similarity or overlap with encoder/base-model pretraining.

## Reproduce the analyses

Python 3.13.3 was used for the replay. Run from the repository root with a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python generate.py
python check_split.py
python check_calibration.py
python evaluate.py
python secondary.py
python verifier_control.py
python verify_panels.py
python results/check_counts.py
```

Generation verifies all 1,500 original CV/offer hash pairs and all reference grades. See [synthetic data generator and renderer](src/brainhr_plus/synthetic.py), [normalization](src/brainhr_plus/normalize.py) and [term equivalents](configuration/synonyms.json). Original calibration selected shortlist K=15 and experience bonus multiplier=0, with the eligibility threshold fixed at 0.72. The evaluator uses all 25 candidates to compute ideal DCG, including excluded candidates. Pre-ranking ablations use the same frozen settings. Removing the vector component replaces the section-similarity aggregate with a constant and preserves the criterion gate and the optional-criterion penalty. BM25 uses raw CV text and offer content; IDF is estimated within each mission. The neural pre-ranker receives the generator's structured CV. These input representations and the limited number of missions constrain the comparison.

[Per-mission scores](results/paired_missions.csv) cover nDCG@10, macro Recall@10 at grade ≥3 and both retained-set and top-ten recall of mandatory-qualified candidates. [Contrasts](results/ranking_summary.json) use two-sided paired Wilcoxon signed-rank tests on the 30 mission values, Holm adjustment for three full-versus-comparator comparisons, and 10,000 mission-bootstrap draws for percentile intervals. The omnibus comparison uses Friedman. The intervals are marginal, not simultaneous. Identifiers break score ties.

The compact replay starts from [frozen candidate scores](results/interventions.csv). To re-encode the held-out profiles on CPU, install `encoder-requirements.txt`, obtain `sentence-transformers/all-MiniLM-L6-v2` at commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` in the standard Hugging Face cache, then run `python score.py` before `python evaluate.py`. The scorer verifies the archived admission decision for all 750 candidates and checks each admitted score against its archived value to within 1e-5. Minor differences across inference libraries or platforms may affect tied rankings.

## Downstream and defensive evaluations

- [Downstream pools](results/fusion_inputs.csv) contain 65 archived QLoRA responses summarized numerically across ten synthetic pools. The evaluator compares stored fusion against pre-ranking alone. A separate experimental policy uses the pre-score if any cited quotation fails literal anchoring or if the output cites nothing. This is a policy sensitivity analysis on a scalar-score model. The native sectional verifier analysis uses generator-produced evidence on the held-out shortlist as a positive control. Its zero difference on anchored evidence is a software check. Neither experiment measures human semantic accuracy.
- [Counterfactual observations](results/counterfactual_units.csv) pair each synthetic candidate across marker placements; [summary](results/counterfactual.json) reports both individual movements and aggregate errors. These probes do not identify protected groups in any applicant population.
- [Synthetic document counts](results/R53_document_counts.csv) retain identifiers for document-cluster uncertainty. [Security panels](results/security_panels.json) distinguish the repeated panel from manuscript-reported single-pass panels. For those single-pass panels, the reported exact intervals assume independent documents and can be optimistic for related fixtures. [Archived ranking observations](results/archived_rank_observations.csv) support only deterministic-stage contrasts. [Base-model pilot](results/partial_model_pilot.json) summarizes observed model responses on synthetic inputs. The archives contain no complete, matched four-condition final-ranking panels.
- `compare_rank_logs.py` analyzes existing final-rank logs. CSV columns are `mission,replicate,candidate,input_condition,defence,outcome,final_rank`. Supply the same pool in all four combinations of `clean/modified` and `off/on`. Accepted outcomes are `completed,explicit_refusal,invalid_output,unavailable`. Use a logged deployed fallback rank if one exists; leave the rank blank otherwise. Only complete four-arm pools enter Kendall’s tau and rank-displacement contrasts. The script counts unavailable attempts and explicit whole-task refusals separately. Invalid JSON or a detection flag alone does not establish refusal. No four-arm result is supplied as an empirical result.
- [Eight constructed claim–evidence checks](results/constructed_entailment_checks.csv) cross literal acceptance with the construction label. Four of six claims that were not fully supported passed the literal verifier. The challenge set is deliberately selected.
- [Human annotation guidelines](annotation_guidelines.md) document entailment, material omissions and severity. The reader protocol requires independent responses and documented adjudication. The public release contains no signed ratings or personal reader identifiers.

## Offline replay of the four-role evaluation

The [offline replay](offline_replay/reproducer/replay.py) needs no GPU and only the Python standard library. Run `python offline_replay/reproducer/replay.py`. It checks the code fingerprints in [EXECUTED_CODE_HASHES.json](offline_replay/reproducer/EXECUTED_CODE_HASHES.json) and the frozen evaluator. It then re-scores the 150 raw synthetic Extract generations of [vision75.jsonl](offline_replay/reproducer/vision75.jsonl) (75 per arm, base and adapted). Finally it verifies the 776 recorded call entries of [call_ledger.csv](offline_replay/results/call_ledger.csv) (388 tasks in each of the two arms) against the per-role aggregates in [inference_by_role.csv](offline_replay/results/inference_by_role.csv).

The call ledger is numeric. It holds role, source label, latency, token counts, format acceptance and citation counts, and no CV, offer or model text. The adapted arm scores Vision Extract F1 0.996 and the base arm 0.

`python offline_replay/reproducer/replay_scores.py` replays the false-rejection counts and the 30 mission rankings from stored numeric features. [synthetic_per_mission.csv](offline_replay/results/synthetic_per_mission.csv) lists the per-mission comparison.

[Model configuration](offline_replay/reproducer/config/) records the software versions, the training hyperparameters and the reconstructed command. The [training launcher](offline_replay/reproducer/engine/studies/qlora_nf4_reproduction_20261106/lanceur/lancer_qlora_nf4.py) sets NF4 4-bit quantization with double quantization and BF16 compute. The [frozen corpus record](offline_replay/reproducer/engine/studies/qlora_nf4_reproduction_20261106/evaluation/fusion_reelle_ia/CORPUS_FIGE.json) gives 5,994 training rows.

For this release, execution-budget and hardware details were removed from the configuration files and from launcher comments. The launcher fingerprint was recomputed after that edit; no executable line changed.

## Constructed difficult cases

- [Chronology cases](results/constructed_cases/chronology_cases.csv) and their [review policy](results/constructed_cases/chronology_review_policy.csv) cover 22 constructed date situations: unparsed start dates, unreadable or missing end dates, inverted and future periods, employment gaps, overlaps and declared ongoing roles. Each case has its flags and proposed disposition.
- [Verification trap cases](results/constructed_cases/verify_trap_cases.json) list the eight constructed claims with their text, cited JSON path, construction label and literal-verifier outcome. They include a negated skill, an action attributed to another person, a seniority overstatement, a quotation linked to the wrong path and a quotation absent from the CV. The labels are designer labels, not independent annotations.

## Model and corpus availability

The released [system prompts](configuration/system_prompts.json), [adapter configuration](configuration/adapter_config.json), [observed hyperparameters](configuration/observed_training_run.json) and [version lock](configuration/verrou_original.json) describe the four-role revision adapter. For this benchmark the neural pre-ranking stage uses only the MiniLM encoder. The QLoRA checkpoint participates only in the separate downstream dataset described above.

The [public synthetic training-task release](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/cbe716e1072450c536137054b57dbda80aad1d2d/data) contains 6,000 task rows. The [QLoRA adapter](https://huggingface.co/mounimzad/Llama-3-BrainHR-QLoRA-Fusion-20261110) lists a manual access gate for the weights. The base model is obtained separately. [Aggregate mixed-corpus counts](results/fusion_corpus_composition.json) document all 7,074 revision task rows. Protected applicant documents, raw real-derived predictions and historical judgments are outside this synthetic release. Synthetic cases can reproduce the reported synthetic metrics. They cannot recover the numerical results on other candidates, offers, labels, checkpoints and mission pools.

The [paired marker intervals](results/counterfactual_paired_intervals.json) resample complete missions. The [held-out split evaluator](evaluate.py) also checks that re-encoding leaves the order of all admitted candidates identical to the archived order inside each mission.
