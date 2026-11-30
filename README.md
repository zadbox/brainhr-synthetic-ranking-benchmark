# BrainHR+ ranking benchmark and reproduction materials

Supplementary code and data for the manuscript **ARRAY-D-26-03875** (*Array*), revised version.

This repository holds the evaluation code, the fictional ranking benchmark, the offline replay of the four-role evaluation and the constructed test cases. The synthetic training rows and the completed human-evaluation sheets are in the companion Hugging Face dataset, [mounimzad/brainhr-synthetic-6000-reviewers](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers).

All CVs, candidates, offers, contact strings and organisations in both repositories are fictitious. No real CV and no text derived from a real CV is included.

> **Data availability.** We withhold all 1,074 task examples derived from 490 real CVs, including their reference annotations, to protect candidate confidentiality and minimise the disclosure of personal data under the GDPR. The public dataset contains 6,000 synthetic task examples.

---

## Contents

1. [Where to find each released item](#1-where-to-find-each-released-item)
2. [Repository layout](#2-repository-layout)
3. [Quick start](#3-quick-start)
4. [Benchmark data](#4-benchmark-data)
5. [Ranking evaluation](#5-ranking-evaluation)
6. [Offline replay of the four-role evaluation](#6-offline-replay-of-the-four-role-evaluation)
7. [Constructed difficult cases and defensive evaluations](#7-constructed-difficult-cases-and-defensive-evaluations)
8. [Model, training configuration and corpus](#8-model-training-configuration-and-corpus)
9. [Human evaluation](#9-human-evaluation)
10. [Scope and limitations](#10-scope-and-limitations)
11. [Integrity checks](#11-integrity-checks)

---

## 1. Where to find each released item

The table follows the list of released materials in the manuscript. **HF** is the Hugging Face dataset; **GH** is this repository.

| Released item | Location |
|---|---|
| 6,000 synthetic task rows with rule-generated targets | HF [`data/`](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/main/data) |
| 60 missions of 25 candidates (30 calibration, 30 evaluation) | GH [`dataset/`](dataset/) · HF [`revision_20261125/bench_r5_missions/`](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/main/revision_20261125/bench_r5_missions) |
| Larger bench: 50 missions, 3,750 candidates, seven domains, seven archetypes | HF [`revision_20261125/bench_research/`](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/main/revision_20261125/bench_research) |
| Unreadable, missing, inverted and future dates | GH [`results/constructed_cases/chronology_cases.csv`](results/constructed_cases/chronology_cases.csv) |
| Negated and misattributed quotations | GH [`results/constructed_cases/verify_trap_cases.json`](results/constructed_cases/verify_trap_cases.json) |
| Contradictory degrees, imperative phrasing, injected payloads | HF [`table4_diagnostic_v3/corpus/`](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/main/table4_diagnostic_v3/corpus) · GH [`results/security_panels.json`](results/security_panels.json) |
| Demographic counterfactual pairs | GH [`results/counterfactual_units.csv`](results/counterfactual_units.csv), [`results/counterfactual.json`](results/counterfactual.json) |
| Annotation guidelines and adjudication instructions | HF [`revision_20261125/annotation_guidelines/`](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/main/revision_20261125/annotation_guidelines) |
| Both completed worksheets (120 claims) and adjudication decisions | HF [`revision_20261125/human_evaluation/`](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/main/revision_20261125/human_evaluation) |
| Versioned prompts and output schemas of the four model roles | GH [`configuration/system_prompts.json`](configuration/system_prompts.json) |
| Executable verification and scoring code | GH [`src/brainhr_plus/`](src/brainhr_plus/), [`evaluate.py`](evaluate.py), [`score.py`](score.py), [`verify_panels.py`](verify_panels.py) |
| Dependency set | GH [`requirements.txt`](requirements.txt), [`encoder-requirements.txt`](encoder-requirements.txt), [`offline_replay/reproducer/config/`](offline_replay/reproducer/config/) |
| Base-model revision and adapter identifier | GH [`configuration/MODEL.json`](configuration/MODEL.json) |
| Training configuration (5,994 rows, NF4 double quantisation, BF16 compute, rank 64, scaling 128, dropout 0.05, three epochs) | GH [`configuration/adapter_config.json`](configuration/adapter_config.json), [`configuration/observed_training_run.json`](configuration/observed_training_run.json); see [Section 8](#8-model-training-configuration-and-corpus) |
| Offline replay: 150 generations and 776 recorded calls, no GPU | GH [`offline_replay/`](offline_replay/) |
| Adapter weights (access on approval) | [mounimzad/BrainHR-Adapter-Research-Access](https://huggingface.co/mounimzad/BrainHR-Adapter-Research-Access) |

---

## 2. Repository layout

| Path | Content |
|---|---|
| `dataset/` | 30 calibration and 30 evaluation missions; one offer and 25 candidates per line |
| `src/brainhr_plus/` | Generator, normalisation, pre-ranking, evidence and scoring modules |
| `configuration/` | Prompts, adapter configuration, training hyperparameters, version lock, term equivalents |
| `results/` | Archived scores, per-mission results, audits, counterfactual and security results |
| `results/constructed_cases/` | Chronology cases and verification trap cases |
| `offline_replay/` | GPU-free replay of the four-role evaluation and its numeric call ledger |
| `*.py` (root) | Entry points for generation, checks, evaluation and secondary analyses |
| `worked_example.md` | One mission and one candidate traced through the eligibility gate |
| `annotation_guidelines.md` | Claim-annotation guide given to the evaluators (French) |
| `SHA256SUMS` | Checksums of every file in the repository |

---

## 3. Quick start

Python 3.13 or later, from the repository root, in a fresh virtual environment.

```sh
# Ranking benchmark
python -m pip install -r requirements.txt
python generate.py
python check_split.py
python check_calibration.py
python evaluate.py
python secondary.py
python verifier_control.py
python verify_panels.py
python results/check_counts.py

# Offline replay of the four-role evaluation (standard library only)
python offline_replay/reproducer/replay.py
python offline_replay/reproducer/replay_scores.py
```

`generate.py` verifies all 1,500 original CV/offer hash pairs and all reference grades.

---

## 4. Benchmark data

The benchmark contains 60 fictional missions, 60 offers and 1,500 candidate–offer pairs. The **30 evaluation missions are the statistical units**; calibration uses another 30.

Each line of [`dataset/evaluation.jsonl`](dataset/evaluation.jsonl) or [`dataset/calibration.jsonl`](dataset/calibration.jsonl) holds one offer and 25 candidates; line 30 of the evaluation file, for example, is mission `r5-eval-29`.

**Candidate fields**

| Field | Meaning |
|---|---|
| `cv_text` | Original synthetic CV text |
| `cv_gold` | Structured generator input used by the pre-ranker |
| `phi_gt` | Satisfaction of mandatory criteria and of the experience requirement (generator reference) |
| `relevance` | Graded generator relevance on a 0–4 scale; shortlist relevance uses grade ≥ 3 |

The other fields serve evaluation only. In the archived `evaluation.csv` and `result.json`, the legacy column `qualified` counts grade ≥ 3, whereas `interventions.csv:qualified` is the independent mandatory-eligibility label. Neither label is estimated by the evaluated system. Relevance and mandatory qualification are generator references, not recruiter decisions.

The [worked example](worked_example.md) follows a qualified profile excluded by the initial gate.

**Composition and leakage**

- **Composition.** Seven occupational domains, seven profile archetypes and eight CV templates, with exact counts per split in [`results/composition.json`](results/composition.json). Some profiles use equivalent terminology or omit an explicit skills list.
- **Split audit.** Calibration and evaluation share domains and the generator, but their candidate, mission, offer and layout identifiers are disjoint. The [split audit](results/leakage.json) checks exact text and word five-gram Jaccard ≥ 0.80 across splits.
- **Overlap with the adapter's training data.** The [audit](results/adapter_training_overlap.json) compares the 750 test CVs with 4,179 distinct retained training CV texts, and the 30 test offers with 211 distinct available training offer texts. It finds no exact match and no five-gram Jaccard ≥ 0.80 in either comparison. Training offer text was available in 4,135 of 5,994 rows.

These checks cannot detect every kind of semantic similarity, nor overlap with encoder or base-model pretraining.

---

## 5. Ranking evaluation

**Frozen settings**

- Calibration selected shortlist K = 15 and an experience-bonus multiplier of 0. The eligibility threshold is fixed at 0.72.
- The evaluator computes ideal DCG over all 25 candidates, excluded candidates included.
- Pre-ranking ablations use the same frozen settings. Removing the vector component replaces the section-similarity aggregate with a constant and keeps the criterion gate and the optional-criterion penalty.

**Comparators.** BM25 uses raw CV text and offer content, with IDF estimated within each mission. The neural pre-ranker receives the generator's structured CV. These input representations and the limited number of missions constrain the comparison.

**Per-mission scores.** [`results/paired_missions.csv`](results/paired_missions.csv) gives, for each mission:
- nDCG@10;
- macro Recall@10 at grade ≥ 3;
- retained-set recall of mandatory-qualified candidates;
- top-ten recall of mandatory-qualified candidates.

**Statistics.** [`results/ranking_summary.json`](results/ranking_summary.json) reports:
- two-sided paired Wilcoxon signed-rank tests on the 30 mission values, with Holm adjustment over the **three** full-versus-comparator comparisons of this benchmark;
- an omnibus Friedman test;
- 10,000 mission-bootstrap draws for percentile intervals, which are marginal rather than simultaneous.

Identifiers break score ties.

The manuscript's table of pairwise tests applies Holm over a wider family, 36 comparisons among nine rankers, so its adjusted p-values are not directly comparable to these three.

**Compact replay from frozen scores.** The replay starts from [`results/interventions.csv`](results/interventions.csv). To re-encode the held-out profiles on CPU:
1. install `encoder-requirements.txt`;
2. obtain `sentence-transformers/all-MiniLM-L6-v2` at commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` in the standard Hugging Face cache;
3. run `python score.py`, then `python evaluate.py`.

`score.py` checks the archived admission decision for all 750 candidates, and each admitted score against its archived value to within 1e-5. `evaluate.py` also checks that re-encoding leaves the order of admitted candidates identical to the archived order within each mission. Minor differences across inference libraries or platforms may affect tied rankings.

---

## 6. Offline replay of the four-role evaluation

The replay needs no GPU and only the Python standard library.

**`python offline_replay/reproducer/replay.py`**
1. Checks the code fingerprints in [`EXECUTED_CODE_HASHES.json`](offline_replay/reproducer/EXECUTED_CODE_HASHES.json) and the frozen evaluator.
2. Re-scores the **150 raw synthetic Extract generations** in [`vision75.jsonl`](offline_replay/reproducer/vision75.jsonl): 75 per arm, base and adapted. The adapted arm reaches leaf F1 0.996 and the base arm 0.
3. Verifies the **776 recorded call entries** in [`call_ledger.csv`](offline_replay/results/call_ledger.csv), 388 tasks in each arm, against the per-role aggregates in [`inference_by_role.csv`](offline_replay/results/inference_by_role.csv).

The call ledger is numeric. It holds role, source label, latency, token counts, format acceptance and citation counts, and no CV, offer or model text.

**`python offline_replay/reproducer/replay_scores.py`** replays the false-rejection counts and the 30 mission rankings from stored numeric features. [`synthetic_per_mission.csv`](offline_replay/results/synthetic_per_mission.csv) lists the per-mission comparison.

---

## 7. Constructed difficult cases and defensive evaluations

**Constructed cases**

- **Chronology cases.** [`chronology_cases.csv`](results/constructed_cases/chronology_cases.csv) and its [review policy](results/constructed_cases/chronology_review_policy.csv) cover 22 constructed date situations, each with its flags and proposed disposition:
  - unparsed start dates;
  - unreadable or missing end dates;
  - inverted and future periods;
  - employment gaps and overlaps;
  - declared ongoing roles.
- **Verification trap cases.** [`verify_trap_cases.json`](results/constructed_cases/verify_trap_cases.json) lists eight constructed claims with their text, cited JSON path, construction label and literal-verifier outcome. They include:
  - a negated skill;
  - an action attributed to another person;
  - a seniority overstatement;
  - a quotation linked to the wrong path;
  - a quotation absent from the CV.

  [`constructed_entailment_checks.csv`](results/constructed_entailment_checks.csv) crosses literal acceptance with the construction label: four of the six claims that were not fully supported passed the literal verifier. The set is deliberately selected, and its labels are designer labels.

**Counterfactuals**

[`counterfactual_units.csv`](results/counterfactual_units.csv) pairs each synthetic candidate across identity and title marker placements. [`counterfactual.json`](results/counterfactual.json) reports individual movements and aggregate errors, and [`counterfactual_paired_intervals.json`](results/counterfactual_paired_intervals.json) gives mission-resampled intervals. These probes do not identify protected groups in any applicant population.

**Security panels**

[`security_panels.json`](results/security_panels.json) separates the repeated panel from the single-pass panels reported in the manuscript. For single-pass panels, exact intervals assume independent documents and can be optimistic for related fixtures. [`R53_document_counts.csv`](results/R53_document_counts.csv) keeps the identifiers needed for document-cluster uncertainty.

**Downstream fusion**

[`fusion_inputs.csv`](results/fusion_inputs.csv) summarises numerically 65 archived adapter responses across ten synthetic pools. The evaluator compares stored fusion against pre-ranking alone.
- A separate policy falls back to the pre-score when a cited quotation fails literal anchoring or when nothing is cited. This is a sensitivity analysis on a scalar-score model.
- The sectional-verifier analysis uses generator-produced evidence on the held-out shortlist as a positive control. Its zero difference on anchored evidence is a software check.

Neither analysis measures human semantic accuracy.

**Rank logs**

[`compare_rank_logs.py`](compare_rank_logs.py) analyses final-rank logs supplied in the four combinations of `clean/modified` × `off/on`.

| Item | Specification |
|---|---|
| CSV columns | `mission,replicate,candidate,input_condition,defence,outcome,final_rank` |
| Accepted outcomes | `completed`, `explicit_refusal`, `invalid_output`, `unavailable` |
| Analysed pools | Only complete four-arm pools enter Kendall's τ and the rank-displacement contrasts |

The archives contain no complete matched four-condition panel, so no four-arm result is supplied. [`archived_rank_observations.csv`](results/archived_rank_observations.csv) supports deterministic-stage contrasts only; [`partial_model_pilot.json`](results/partial_model_pilot.json) summarises base-model responses on synthetic inputs.

---

## 8. Model, training configuration and corpus

| Item | Value | Source |
|---|---|---|
| Base model | `meta-llama/Meta-Llama-3-8B-Instruct`, revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` | [`MODEL.json`](configuration/MODEL.json) |
| Adapter weights SHA-256 | `20cfe4592625d5a507d75ed50dd5fa40f0ff006bfb760d36caea78e72feca900` | [`MODEL.json`](configuration/MODEL.json) |
| LoRA | rank 64, scaling factor (alpha) 128, dropout 0.05 | [`adapter_config.json`](configuration/adapter_config.json) |
| Training | three epochs, 1,125 updates, BF16 | [`observed_training_run.json`](configuration/observed_training_run.json) |
| Quantisation | NF4 4-bit with double quantisation, BF16 compute | [training launcher](offline_replay/reproducer/engine/studies/qlora_nf4_reproduction_20261106/lanceur/lancer_qlora_nf4.py) |
| Training rows | 5,994 (validation 692, test 388) | [`CORPUS_FIGE.json`](offline_replay/reproducer/engine/studies/qlora_nf4_reproduction_20261106/evaluation/fusion_reelle_ia/CORPUS_FIGE.json) |
| Prompts and output schemas | four roles: Extract, mandatory criteria, desirable criteria, Rerank | [`system_prompts.json`](configuration/system_prompts.json) |

**Training corpus and public splits.** The training corpus has 7,074 task rows: 6,000 synthetic rows and 1,074 rows derived from 490 real CV texts. The 1,074 real-derived rows are withheld, so the public synthetic splits differ from the training splits by exactly that amount:

| Split | Training | Public | Withheld |
|---|---:|---:|---:|
| Train | 5,994 | 5,101 | 893 |
| Validation | 692 | 574 | 118 |
| Test | 388 | 325 | 63 |
| **Total** | **7,074** | **6,000** | **1,074** |

[`fusion_corpus_composition.json`](results/fusion_corpus_composition.json) gives aggregate counts for all 7,074 rows.

**Adapter.** The weights are distributed with individual manual approval at [mounimzad/BrainHR-Adapter-Research-Access](https://huggingface.co/mounimzad/BrainHR-Adapter-Research-Access) (same SHA-256 as above). The base model is obtained separately under the Meta Llama 3 licence. For this benchmark, the neural pre-ranking stage uses only the MiniLM encoder; the adapter takes part only in the downstream analyses and the offline replay.

---

## 9. Human evaluation

The 120-claim evaluation, the 120 fictitious dossiers, both completed worksheets, the agreement before discussion and the adjudication decisions are in the Hugging Face dataset under [`revision_20261125/human_evaluation/`](https://huggingface.co/datasets/mounimzad/brainhr-synthetic-6000-reviewers/tree/main/revision_20261125/human_evaluation).

The guide in [`annotation_guidelines.md`](annotation_guidelines.md) (French, as given to the evaluators) defines entailment, material omission and error severity. It requires independent responses and documented adjudication.

---

## 10. Scope and limitations

- Relevance grades, eligibility and references come from the synthetic generator; they are not recruiter judgements.
- The synthetic material reproduces the synthetic metrics reported in the manuscript. It cannot recover results obtained on real-derived rows, other checkpoints or other mission pools.
- For the withheld subset, the reported scores measure agreement with the reference model. Independent human validation of its targets has not been established. [Reference protocol](offline_replay/reproducer/engine/studies/qlora_nf4_reproduction_20261106/runs/fusion_reelle_20261110/SPECIFICATION_REELLE_1_3.json).
- The manuscript's historical Tables 2 and 3 describe different data from this benchmark.

---

## 11. Integrity checks

- [`SHA256SUMS`](SHA256SUMS) lists a checksum for every file; verify with `shasum -a 256 -c SHA256SUMS`.
- The offline replay checks the fingerprints of the executed code and of the frozen evaluator before computing anything.
- Before release, execution-budget, hardware and internal tool details were removed from configuration files, comments, documentation strings and one warning message. The affected fingerprints were recomputed. No computation was changed, and both replays reproduce the reported values.
