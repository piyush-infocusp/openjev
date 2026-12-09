# OpenJev SFT-1 on DecisionBench v1.0

Model: SFT-1 best (step 2000, Gemma-4-E2B-it + LoRA r16, non-causal), zero-shot: the flag head never saw these tasks.
Kaggle notebook `piyushsar/openjev-decisionbench` (private, 1x T4, fp16), version 1, COMPLETE in 49.7 min.

## 1. Dataset facts (verified on the HF pages, 2026-11-25)

- Canonical data: **`Hanno-Labs/decision-bench`** (public, not gated), revision `071b7b2d2e…`,
  file `data/eval-00000-of-00001.parquet` (sha256 `d9dd5be8…`, matches the results manifest).
  Licence field `other`: each row carries its source licence (MIT, CC-BY-4.0, CC0, Apache-2.0, CC-BY-3.0).
- Results / leaderboard: **`Hanno-Labs/decision-bench-results`** (CC0): `leaderboard.json`, `eval.yaml`
  (Inspect-AI, exact match on the gold candidate id). Issue tracker: github.com/Hanno-Labs/decision-bench.
- Not this one: arXiv 2605.19099 / HF org `decisionbench` is a different "DecisionBench" (delegation in
  agentic workflows: GAIA, tau-bench, BFCL). The multimodalart "Jev Decision Index" Space is a news and board
  aggregator of Jev reproductions (it lists models, not data).
- Size: 23,900 rows, 43 task ids (41 task names), 27 families, 28 domains, 3 primitives, up to 255
  candidates, 1,200 dedicated reasoning rows. One `eval` split.
- Row format: `instruction`, `state_json` (a dict), `candidates_json` (list of {id, label, description,
  ordinal_value}), `gold_candidate_id`, `gold_probabilities` (soft labels, e.g. ties in toxicity_severity),
  plus `source_json` lineage and optional `compact_*` renderings. Nothing needs generating.
- The 3 primitives: `binary_classification` (Boolean/Noul, 6,388 rows), `candidate_selection`
  (Choice, 15,814 rows), `ordinal_scoring` (Ordered Score, 1,698 rows). **All three are closed option lists**,
  so all 23,900 rows map to the Jev format; no unsupported primitive.
- Official metric: **primary accuracy = micro accuracy over all 23,900 rows**, unsupported or failed rows
  counted wrong (checked: Jev 1.13's per-task records reproduce its 0.7203 exactly). Also reported:
  soft-label NLL and 15-bin equal-width top-label ECE, coverage. The "suite" view (DecisionBench(eng, v1))
  is 22,700 rows without the 1,200 reasoning rows. There is no chance normalisation on the board.
- Board records use dataset revision `b7c8107`; we converted `071b7b2`. The README says 071b7b2 only adds
  derived and compact columns and that every original input, candidate, target and probability is verified
  equal to the source artefact.

## 2. Contamination check (our 8 training sources)

Task sources come from each row's `source_json`. Two tasks use our training sources:

| task | source | rows | row-level overlap (source text = our state) |
|---|---|---:|---|
| financial/routing_triage/candidate_selection/route | PolyAI/banking77 | 1,145 | 1,075 in our train split, 51 in our val split (used to pick best/), 19 in our test split; label set = our 77 intents |
| general_assistant/routing_triage/candidate_selection/route | clinc/clinc_oos | 1,077 | 176 in our train split, 902 in our held-out test split; label set = our 151 intents |

DecisionBench shows a Qwen paraphrase of the source text as the state, not the original. Even so, banking77 is
effectively a training task. clinc is mostly held-out test rows but has the same label space. The headline
"no-contam" numbers drop **both** tasks (on the board both are the task name `route`, so we drop `route`
from the reference models too). No other task comes from Diplomacy, HelpSteer3, Lichess, PokerBench,
PRM800K or the Tobi-Bueck tickets.

## 3. Adapter (runs/decisionbench/convert.py)

One Jev request per row, one question, using only existing types and fields:
- binary -> `noul`, criteria `{"true": <affirmative candidate>, "false": <other>}`. The affirmative side is
  approve, match, retain, is an ad, yes, or relevant. 3,037 rows were resolved this way and 5 fell back to row order;
  ids `true`/`false` map directly.
- choice -> `choice`, criteria `{label: description}` in row order (labels unique on every row).
- ordinal -> `score`, criteria = labels sorted by `ordinal_value`, answer = level index.
- state = the state dict as `key: value` lines; question name = task_name; instructions = row instruction.
- Every row passes `openjev.data.record_from_dict` (23,900 / 23,900). The flag layout was checked with
  `prism_collate` (noul gives 2 flags [true, false]; choice and score give one flag per option in order), and
  `target_index` equals argmax(gold_probabilities) on every row except 10 soft-label ties.
- Files: `decisionbench.jsonl` (all rows), `decisionbench.sub.jsonl` (seeded subsample used on Kaggle),
  `*.meta.jsonl` (gold_probs in flag order, for soft NLL only; not part of the request).

## 4. Run

- Time budget: we ran a **seeded stratified subsample**, not all 23,900 rows. It takes every row of tasks with 300 rows or fewer, and 300 rows of each larger task:
  7,080 rows covering all 43 tasks. The whole set is 31.5M tokens, and canonical_entity rows reach 35.7k tokens. Overall numbers weight each task by its
  **full** row count, which estimates the board's micro accuracy over 23,900 rows, and come with a ±2 SE that includes sampling.
- Scoring reuses `eval_prism.load_prism` + `eval_prism.collect` (`prism_collate` + `flag_logits`). Requests over 8,192 tokens
  ran last, one per batch, up to 16,384 tokens (39 rows). **73 rows over 16,384 tokens, all canonical_entity, were not run.** They are
  unsupported: excluded from "supported-only" and counted wrong in "official-style". There were no OOMs. 7,007 of 7,080 rows were scored.
- Speed: **2.90 samples/s** over phase 1 (6,968 rows / 2,402 s). It ranged from 18 samples/s on short binary tasks to 0.85 samples/s on
  canonical_entity.
- Metrics follow the board: acc = argmax of flag softmax == gold; nll = soft-label `-sum gold_p log p`;
  ECE = 15-bin equal-width top-label, per task. The overall ECE below is the row-weighted mean of per-task ECEs, not a pooled ECE.
  Majority = most frequent gold answer in the sampled rows. Chance = mean 1/candidate_count.
  Chance-norm = (official - chance) / (1 - chance). The board has no chance normalisation.
- Files: `kaggle_out/out/items.jsonl` (flag logits per row), `kaggle_out/out/status.json`, `scores.json` (`score.py`),
  `leaderboard_ref.json` (board extract), `kaggle_out/openjev-decisionbench.log`.

## 5. Overall (estimate of the board metric, ±2 SE)

| view | OpenJev SFT-1 | Jev 1.13 (board) |
|---|---:|---:|
| official-style, all 43 tasks (23,900 rows) | **0.404 ± 0.013** | 0.720 |
| supported-only, all tasks | 0.410 ± 0.013 | 0.720 (coverage 1.0) |
| official-style, no contaminated tasks (41 tasks, 21,678 rows) | **0.389 ± 0.014** | 0.707 |
| supported-only, no contaminated tasks | 0.395 ± 0.014 | 0.707 |
| suite view (no reasoning rows, 22,700) | 0.410 ± 0.013 | 0.719 |
| contaminated tasks only (banking77 + clinc route) | 0.550 ± 0.035 | 0.848 |
| per primitive: binary / choice / ordinal | 0.435 / 0.411 / 0.223 | 0.592 / 0.801 / 0.451 |
| nll (soft) / ECE (pooled, 15-bin equal-width, row-weighted) | 1.48 / 0.145 | 2.43 / 0.128 |
| baselines: majority / chance (row-weighted) | 0.255 / 0.242 | |

Reference models on the board. "No-contam" drops task name `route`, recomputed from each model's per-task records:

| model | overall | no-contam | nll | ece |
|---|---:|---:|---:|---:|
| typesafe/jev-1.13 | 0.7203 | 0.7072 | 2.433 | 0.128 |
| z-ai/glm-5.3-flash | 0.7409 | 0.7613 | 3.000 | 0.127 |
| Hanno-Labs/bosun-v3.1-1.7b | 0.8490 | 0.8429 | 0.478 | 0.050 |
| ZefanCai/Open-Jev-2B | 0.6119 | 0.6126 | 1.413 | 0.211 |
| Mapika/decider-2b | 0.6136 | 0.6765 | 0.898 | 0.111 |
| ekzhang/openjev-sglang | 0.7482 | 0.7516 | 1.042 | 0.109 |
| razorback16/openjev | 0.6843 | 0.6740 | 1.659 | 0.228 |
| ZefanCai/Open-Jev-9B | 0.6806 | 0.6758 | 1.258 | 0.196 |
| Alibaba-NLP/gte-reranker-modernbert-base | 0.2335 | 0.2567 | 2.050 | 0.047 |
| **OpenJev SFT-1 (this run, estimate)** | **0.4040** | **0.3891** | 1.479 | 0.145 |

On the board, about 0.40 would rank about 48th of 61 records (47 records are at or above 0.404). That is just above
open-jev-deberta-v3-large (0.382), NanoJev (0.358), the GLiNER family (0.32 to 0.35) and laya (0.33 / 0.39), and just below
laya-typed-decisions (0.41 / 0.42), the KaLM rerankers (0.42 / 0.43), ZTC-Judge-4B (0.429) and kev-0.5b (0.437). It is about 0.21 below the other ~2B Jev reproductions
(Open-Jev-2B 0.612, decider-2b 0.614) and 0.32 below Jev 1.13.

## 6. Per task

(C) = contaminated. rows = full task size, n = sampled, scored = run. Jev 1.13 column: board per-task accuracy keyed by task name
(both `route` tasks share 0.848 and both `workflow_decision` tasks share 0.729 on the board).

| task | prim | rows | n | scored | acc | official | nll | ece | majority | chance | chance-norm | Jev 1.13 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_control/tool-action-impact | ordinal | 100 | 100 | 100 | 0.420 | 0.420 | 1.364 | 0.179 | 0.210 | 0.192 | +0.282 | 0.660 |
| agent_control/agent-skill-ranking | candidate | 100 | 100 | 100 | 0.520 | 0.520 | 2.086 | 0.193 | 0.010 | 0.062 | +0.488 | 0.690 |
| agent_control/tool-call-routing | candidate | 100 | 100 | 100 | 0.380 | 0.380 | 1.818 | 0.148 | 0.060 | 0.136 | +0.282 | 0.720 |
| agent_control/tool-safety-gate | binary | 100 | 100 | 100 | 0.330 | 0.330 | 1.115 | 0.456 | 0.690 | 0.500 | -0.340 | 0.570 |
| agent_control/runtime-outcome-verification | candidate | 100 | 100 | 100 | 0.450 | 0.450 | 1.047 | 0.082 | 0.330 | 0.333 | +0.175 | 0.490 |
| browser_automation/browser-action-selection | candidate | 100 | 100 | 100 | 0.580 | 0.580 | 1.296 | 0.098 | 0.020 | 0.121 | +0.522 | 0.830 |
| browser_automation/browser-target-selection | candidate | 100 | 100 | 100 | 0.240 | 0.240 | 2.996 | 0.121 | 0.020 | 0.034 | +0.214 | 0.500 |
| code_search/codebase-result-ranking | candidate | 100 | 100 | 100 | 0.370 | 0.370 | 2.545 | 0.118 | 0.010 | 0.036 | +0.346 | 0.600 |
| code_search/semantic-line-match | binary | 100 | 100 | 100 | 0.840 | 0.840 | 0.455 | 0.096 | 0.830 | 0.500 | +0.680 | 0.540 |
| coding_agents/agent-readiness-assessment | candidate | 100 | 100 | 100 | 0.690 | 0.690 | 0.905 | 0.166 | 0.060 | 0.175 | +0.624 | 0.940 |
| coding_agents/agent-call-retention | binary | 100 | 100 | 100 | 0.850 | 0.850 | 0.534 | 0.207 | 0.840 | 0.500 | +0.700 | 0.500 |
| coding_agents/agent-result-retention | binary | 100 | 100 | 100 | 0.960 | 0.960 | 0.239 | 0.162 | 1.000 | 0.500 | +0.920 | 0.520 |
| databases/database-row-classification | candidate | 100 | 100 | 100 | 0.240 | 0.240 | 2.061 | 0.106 | 0.070 | 0.140 | +0.116 | 0.490 |
| ecommerce/relevance_score | candidate | 2222 | 300 | 300 | 0.267 | 0.267 | 1.445 | 0.094 | 0.280 | 0.250 | +0.022 | 0.557 |
| evidence_reasoning/claim-evidence-verification | candidate | 100 | 100 | 100 | 0.340 | 0.340 | 1.225 | 0.293 | 0.290 | 0.333 | +0.010 | 0.730 |
| finance/trading-action-selection | candidate | 100 | 100 | 100 | 0.190 | 0.190 | 2.840 | 0.586 | 0.100 | 0.224 | -0.044 | 0.670 |
| finance/finqa-numerical-reasoning | ordinal | 400 | 300 | 300 | 0.147 | 0.147 | 1.521 | 0.272 | 0.847 | 0.250 | -0.138 | 0.855 |
| financial/route **(C)** | candidate | 1145 | 300 | 300 | 0.600 | 0.600 | 1.467 | 0.095 | 0.027 | 0.013 | +0.595 | 0.848 |
| games/game-goal-selection | candidate | 100 | 100 | 100 | 0.400 | 0.400 | 1.758 | 0.135 | 0.010 | 0.153 | +0.292 | 0.720 |
| games/platformer-control-selection | candidate | 100 | 100 | 100 | 0.270 | 0.270 | 1.848 | 0.170 | 0.120 | 0.145 | +0.146 | 0.530 |
| games/strategy-command-selection | candidate | 100 | 100 | 100 | 0.210 | 0.210 | 2.442 | 0.129 | 0.020 | 0.091 | +0.131 | 0.460 |
| general_assistant/route **(C)** | candidate | 1077 | 300 | 300 | 0.497 | 0.497 | 1.797 | 0.252 | 0.023 | 0.007 | +0.493 | 0.848 |
| home_automation/home-alert-triage | candidate | 100 | 100 | 100 | 0.610 | 0.610 | 1.275 | 0.198 | 0.040 | 0.158 | +0.537 | 0.930 |
| knowledge_graphs/graph-edge-selection | candidate | 100 | 100 | 100 | 0.390 | 0.390 | 2.007 | 0.119 | 0.010 | 0.089 | +0.330 | 0.720 |
| legal/workflow_decision | binary | 2142 | 300 | 300 | 0.560 | 0.560 | 0.667 | 0.066 | 0.517 | 0.500 | +0.120 | 0.729 |
| legal/workflow_decision | candidate | 80 | 80 | 80 | 0.550 | 0.550 | 1.229 | 0.119 | 0.362 | 0.272 | +0.382 | 0.729 |
| logic/folio-logical-inference | candidate | 200 | 200 | 200 | 0.360 | 0.360 | 1.108 | 0.104 | 0.350 | 0.333 | +0.040 | 0.785 |
| multi_hop_search/musique-evidence-sufficiency | binary | 400 | 300 | 300 | 0.487 | 0.487 | 0.788 | 0.213 | 0.513 | 0.500 | -0.027 | 0.557 |
| multi_hop_search/musique-multihop-answer | candidate | 200 | 200 | 200 | 0.140 | 0.140 | 2.143 | 0.341 | 0.050 | 0.250 | -0.147 | 0.860 |
| online_safety/contains_threat | binary | 1124 | 300 | 300 | 0.037 | 0.037 | 1.101 | 0.619 | 1.000 | 0.500 | -0.927 | 0.509 |
| online_safety/toxicity_severity | ordinal | 1098 | 300 | 300 | 0.227 | 0.227 | 1.759 | 0.296 | 0.287 | 0.250 | -0.031 | 0.270 |
| privacy/bounded_value | candidate | 2223 | 300 | 300 | 0.413 | 0.413 | 1.539 | 0.088 | 0.027 | 0.173 | +0.290 | 0.956 |
| public_sector/canonical_entity | candidate | 2222 | 300 | 227 | 0.251 | 0.190 | 2.367 | 0.087 | 0.003 | 0.121 | +0.079 | 1.000 |
| robotics/drone-tactical-action | candidate | 100 | 100 | 100 | 0.310 | 0.310 | 1.938 | 0.120 | 0.020 | 0.151 | +0.187 | 0.740 |
| robotics/robot-skill-selection | candidate | 100 | 100 | 100 | 0.220 | 0.220 | 2.210 | 0.122 | 0.020 | 0.120 | +0.113 | 0.620 |
| search/search-plan-routing | candidate | 100 | 100 | 100 | 0.540 | 0.540 | 1.395 | 0.154 | 0.030 | 0.136 | +0.467 | 0.900 |
| social_media/social-post-filtering | candidate | 100 | 100 | 100 | 0.540 | 0.540 | 1.358 | 0.123 | 0.120 | 0.160 | +0.453 | 0.810 |
| software_agents/tool_route | candidate | 2222 | 300 | 300 | 0.740 | 0.740 | 0.942 | 0.057 | 0.007 | 0.122 | +0.704 | 0.990 |
| software_engineering/code-change-risk | ordinal | 100 | 100 | 100 | 0.290 | 0.290 | 1.500 | 0.139 | 0.200 | 0.200 | +0.112 | 0.620 |
| tax_documents/tax-document-page-classification | candidate | 100 | 100 | 100 | 0.230 | 0.230 | 4.006 | 0.167 | 0.030 | 0.018 | +0.216 | 0.390 |
| technical/patent_section | candidate | 2223 | 300 | 300 | 0.353 | 0.353 | 2.028 | 0.173 | 0.130 | 0.111 | +0.272 | 0.566 |
| web/relevance | binary | 2222 | 300 | 300 | 0.433 | 0.433 | 1.127 | 0.412 | 0.567 | 0.500 | -0.133 | 0.527 |
| web_content/dom-ad-detection | binary | 100 | 100 | 100 | 0.800 | 0.800 | 0.396 | 0.106 | 0.650 | 0.500 | +0.600 | 0.450 |

## 7. Verdict (honest)

- **OpenJev SFT-1 is far behind Jev 1.13 on DecisionBench.** It scores about 0.40 official-style (0.39 without the two contaminated
  tasks) against 0.72 (0.71). That is about 1.6x above chance (0.24) and well below every other Jev reproduction of similar size. It
  beats Jev on only 4 tasks, and those wins are not evidence of skill (see the next point).
- **The 4 wins are an artefact of a measured noul `true` bias.** The model picks `true` (flag 0) on **83 to 100% of rows in every
  binary task**: tool-safety-gate 98%, semantic-line-match 99%, agent-call-retention 97%, agent-result-retention 96%,
  workflow_decision 88%, musique-evidence 100%, contains_threat 96%, relevance 100%, dom-ad 83%. So binary accuracy is about the share
  of rows whose gold is `true`:
  - the 4 "wins" over Jev's ~0.5 are tasks where gold is mostly affirmative (83 / 84 / 100 / 65%);
  - **contains_threat 0.037** is the opposite case: gold is "No" on 1,122 of 1,124 rows;
  - relevance 0.433, tool-safety-gate 0.33 and musique 0.487 are 1 minus the majority.

  This is specific to noul. On choice tasks the model picks option 0 on 17% of rows against a 1/k of 14.6%, which is only a mild
  first-position bias. On ordinal tasks it collapses onto one level per task (toxicity_severity: level 0 on 278 of 300 rows).
- **Choice (0.41 vs 0.80) and ordinal (0.22 vs 0.45) are the real gaps.** The model does best on short routing or selection tasks with clear
  labels: tool_route 0.74, home-alert-triage 0.61, browser-action 0.58. It is at or below chance on reasoning: musique-answer 0.14 (chance 0.25),
  folio 0.36 (chance 0.33), finqa 0.15. For finqa, the sorted-level layout puts gold at level 1 on 85% of rows, and Jev's 0.855 is about
  that majority, so finqa does not show that Jev reasons and we don't. It is also weak on long-option entity matching: canonical_entity 0.19 official, where Jev scores 1.00.
- **Training-task transfer is weak too.** banking77 route scores only 0.60 (our val 0.86) and clinc route 0.50 (our val 0.96). DecisionBench uses
  paraphrased text and title-cased labels with descriptions ("Refund Not Showing Up: Customer support requests about..."), not our
  snake_case intent names. The flag head is sensitive to option wording, not only to semantics.
- Calibration: nll 1.48 beats Jev's 2.43, because Jev's board probabilities are near one-hot. Pooled ECE is 0.145 against Jev's 0.128,
  slightly worse.
- Caveats: this is a subsample estimate (±0.013 at 2 SE). 73 long canonical_entity rows count as 0. The noul true-side mapping is
  our own choice, made per label meaning (convert.py), and it interacts with the model's `true` bias. Because the bias is noul-specific (choice
  shows little position bias), a rerun with binary as a 2-option `choice` is a cheap test. Binary is 27% of rows, so even +0.15 there
  moves the overall score by about +0.04, and the verdict would not change. The model is SFT-1 only: re-run on SFT-HF and RL-2 with the same notebook (change the
  checkpoint dataset).
