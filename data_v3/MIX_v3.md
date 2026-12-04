# OpenJev dataset v3: more in-distribution rows for DecisionBench tasks

Built 2026-12-01 by `converters/v3/*.py` (run each with `.venv/bin/python -I`: `nemotron_pii, musique, esci, big_patent, civil_comments, legalbench, synth_canonical_entity, route_intents, web_relevance, synth_small_tasks`).
Goal: more training rows for DecisionBench tasks from the benchmark's own public upstream datasets, in the exact format of the
bench rows in `data_v2/decisionbench`. Every row is built as a bench-shaped row and passed through
`runs/decisionbench/convert.py::convert_row`, so the question name, the noul true side, the criteria text and the
`key: value` state layout are the same as the bench. Candidate sets and instruction wordings are copied from real bench rows
of the task (instructions are sampled from the bench's own empirical distribution, or filled in as templates). Only `id`
and `source` (`v3:<repo>`) differ. No new types or fields.

Outputs: `data_v3/<task_slug>/{train,val}.jsonl` + `build_report.json` (jsonl files and `data_v3/raw/` are gitignored, like `data_v2/`).
Cap 8,000 rows per task (train + val, val about 5% grouped by the upstream unit), shuffled option order, label balanced where noted.

## Sources

| task slug | bench task | rows (train/val) | upstream pool (after exclusions) | licence | credit / URL |
|---|---|--:|---|---|---|
| privacy_bounded_value | privacy/bounded_value | 7,591 / 409 | 559,770 doc x attribute pairs (100k train docs; 4,446 docs excluded as bench uid/text) | CC-BY-4.0 | nvidia/Nemotron-PII, hf.co/datasets/nvidia/Nemotron-PII |
| multi_hop_musique_answer | multi_hop/musique-multihop-answer | 7,582 / 418 | 9,938 train questions (19,938 minus 10,000 already in data_v2/public_reasoning) | CC-BY-4.0 | MuSiQue (Trivedi et al.), hf.co/datasets/dgslibisey/MuSiQue, github.com/stonybrooknlp/musique |
| multi_hop_musique_evidence | multi_hop/musique-evidence-sufficiency | 7,583 / 417 | same 9,938 questions, 50% one supporting paragraph dropped | CC-BY-4.0 | same |
| ecommerce_relevance_score | ecommerce/relevance_score | 7,573 / 427 | 84,521 rows in train shard 3 of 11 (full train split 2.03M); max 3 rows per (query, label) | Apache-2.0 | Amazon ESCI (Reddy et al.), hf.co/datasets/tasksource/esci |
| technical_patent_section | technical/patent_section | 7,606 / 395 | one train shard per CPC letter (~132k abstracts; full train 2.41M); 585 rows excluded as bench | CC-BY-4.0 | BigPatent (Sharma et al.), hf.co/datasets/NortheasternUniversity/big_patent |
| online_safety_contains_threat | online_safety/contains_threat | 7,200 / 400 (+ val_balanced 400) | 4,278 Yes (threat >= 0.5) and 1,795,353 No | CC0-1.0 | Civil Comments (Jigsaw), hf.co/datasets/google/civil_comments |
| legal_workflow_decision | legal/workflow_decision (binary) | 7,598 / 402 | 9,343 rows (4,457 Yes, 4,886 No) in 33 permissive configs, test+train minus 2,104 bench config:index | CC-BY-4.0 per config README | LegalBench (Guha et al.), hf.co/datasets/nguha/legalbench, github.com/HazyResearch/legalbench |
| canonical_entity (SYNTHETIC) | public_sector/entity_alignment/canonical_entity | 10,000 / 500 | generated, no upstream (upstream bench dataset is private) | ours (synthetic) | `converters/v3/synth_canonical_entity.py`, hand-written Dutch name/place/street vocabulary |
| route_financial | financial/routing_triage/route (77 intents) | 6,000 / 300 | 8,835 banking77 train utterances after exclusions (10,003 total; 1,146 bench-text rows dropped) | CC-BY-4.0 | BANKING77 (Casanueva et al. 2020), hf.co/datasets/PolyAI/banking77 |
| route_general_assistant | general_assistant/routing_triage/route (151 = 150 intents + oos) | 6,000 / 300 | 15,010 clinc_oos `plus` train utterances after exclusions (15,250 total; 215 bench-text rows dropped) | CC-BY-3.0 | CLINC150 / clinc_oos (Larson et al. 2019), hf.co/datasets/clinc/clinc_oos |
| web_relevance | web/relevance (binary) | 7,961 / 439 | 37,766 judged pairs (7,831 positives / 20,134 negatives available after the length and bench filters) from English train + dev qrels; max 2+2 per query | Apache-2.0 (HF cards of miracl/miracl and miracl/miracl-corpus); passage text is Wikipedia (CC BY-SA 3.0) | MIRACL (Zhang et al., TACL 2023), hf.co/datasets/miracl/miracl, hf.co/datasets/miracl/miracl-corpus |
| synth_dom_ad_detection | web_content/dom-ad-detection | 380 / 20 | programmatic templates | own (no upstream text) | converters/v3/synth_small_tasks.py |
| synth_tool_safety_gate | agent_control/tool-safety-gate | 375 / 25 | programmatic templates | own | same |
| synth_semantic_line_match | code_search/semantic-line-match | 382 / 18 | programmatic templates | own | same |
| online_safety_toxicity_severity | online_safety/toxicity_severity | 0 (SKIPPED) | n/a | CC0-1.0 | see below |

## Leakage rules (all enforced in the converters and checked by `tests/test_data_v3.py`)

1. Exclude every upstream unit that appears in ANY of the 23,900 bench rows: all `source_ids` / `source_id` / `raw.uid` plus the sha1 of the normalised text of
   every string in `source.raw` (queries, comments, abstracts, documents). Units: Nemotron doc uid, MuSiQue question id, ESCI example_id and query text,
   patent shard:row and abstract hash, civil_comments shard:row and comment text (both civil tasks), legalbench config:index.
2. Then MinHash char-5gram Jaccard >= 0.8 dedupe against `data_v2/decisionbench/decisionbench.heldout.jsonl` (the v2 `NearDup` code). Rows removed: legal 88, ESCI 1, patent 1, others 0.
3. MuSiQue also excludes the 10,000 question ids already rendered into data_v2/public_reasoning, so these are new questions.

## Choices and caveats

- **State is raw upstream text, not the bench's Qwen paraphrase.** The bench states are "wording-only" paraphrases of the raw fields; the paraphrase is not reproducible. Expect a small style shift (for example ESCI raw queries are short keyword strings, the bench ones are long sentences).
- **bounded_value**: one row per document; candidates are the document's unique span texts; gold is the attribute's value. The strata mix follows the bench (53 attributes). Documents where the attribute has more than one distinct value, or the value is also another label, are skipped. Instruction templates are the bench wordings where the attribute appears verbatim (templates specific to a person/company field or leaving a head noun behind are dropped).
- **musique answer**: candidates = gold + intermediate-hop answers + non-supporting paragraph titles, 4 options. The bench sometimes keeps gold aliases as distractors; we drop aliases so the answer is unique. All 20 paragraphs are kept like the bench.
- **ESCI**: 25% per label, locale mix follows the bench instruction language (95.5% English, 4.2% Spanish, 0.3% Japanese). Uses one of 11 train shards; example_id duplicates dropped.
- **patent**: ~890 rows per CPC letter; the letter to label map is read from the bench rows.
- **contains_threat**: the bench rule is `threat >= 0.5` (every bench No has threat <= 0.4, every Yes >= 0.6). The bench prior is 2 Yes / 1,122 No (0.18%). **Train is ~30% Yes** (2,160 of 7,200) on purpose. `val.jsonl` follows the bench prior (400 rows, 1 Yes, so it has almost no positive signal); `val_balanced.jsonl` (400 rows, 120 Yes) is added for a usable check. The three files are disjoint.
- **toxicity_severity is skipped.** The bench gold label is statistically independent of the upstream scores (eta-squared of `toxicity` vs gold = 0.005; "Severe" rows have the lowest mean toxicity; a comment about loving an illustration is gold "Severe"). All 1,098 bench texts match upstream with identical scores, and no column separates the labels, so there is no label function to reproduce. Bucketing `toxicity` would create labels that disagree with the bench. Details in `data_v3/online_safety_toxicity_severity/build_report.json`. This looks like a bench label problem worth reporting upstream.
- **legalbench**: the `cc-by-4.0` in the bench `source_json` is a blanket claim, so each config's README was checked. `consumer_contracts_qa` and `canada_tax_court_outcomes` are CC BY-NC 4.0 and are skipped. Choice configs are skipped (canada_tax_court NC, abercrombie licence README not found so unverified, citation_prediction_open has a 53-case option set and a tiny pool). Train rows have an id suffix `/train` because test and train indexes overlap. The instruction is the bench's vague "Identify the result associated with <config>." wording.
- The musique evidence-sufficiency rows are cheap extras; both musique tasks share the same 9,938 questions in different formats.
- Not done: no upload, no training, `data_v2/` untouched. Held-out file and the bench parquet are read from the main checkout / session scratchpad (override with `OJ_HELDOUT`, `OJ_BENCH_PARQUET`, `OJ_CONVERT_PY`, `OJ_V2_DIR`).


## Entity and route additions (branch data-v3-entity-route)

- **canonical_entity is fully synthetic** (the bench rows come from a private dataset; the bench's own `source_json` lists a CC-BY-4.0 Dutch law-enforcement entity-resolution set, but we do not have it). Method: generate a Dutch BRP-style person (14 fields, same keys, same compact sorted-key JSON `description`, ids `entity-<9 digits>`), build the same person twice with the perturbation rates measured on the bench (address block 61%, birth date 53% as +-1..3 days / year +-1,2 / YYYY-DD-MM swap, voornamen 20% initial or typo, achternaam 4% typo, tussenvoegsel 3%; geboorteplaats, geboorteland, geslacht, nationaliteit, verblijfstitel never change), reword the query-side verblijfstitel for non-EU persons (own wordings) and wrap one text field in a sentence in 2% of queries, and draw the distractors as random people (rejection sampling keeps shared birthplace / residence / birth date with the query at 0). Candidate counts uniform over {2,4,8,16,32,64,128,255} (1,250 train rows each), gold position uniform, instructions sampled from the bench distribution. 11.6% of train rows (ids `synth-entity-hn-*`) carry 1 to 3 hard negatives (namesake with other birthplace and birth date; sibling with same household address; lookalike with same birthplace and birth date but other names); a rule-based oracle guarantees the gold is the unique best match. Vocabulary is hand-written (Faker not installed). No bench record id or (voornamen, achternaam, geboortedatum, geboorteplaats) tuple is reused; MinHash dedupe vs held-out removed 0 rows.
- **Difficulty check** (same scorers on the 2,222 bench rows and on our rows): exact-name-match baseline 0.763 bench vs 0.781 synthetic (plain rows), 0.558 on hard-negative rows; field-vote baseline 0.999 bench vs 1.000 plain / 0.709 hard-negative rows; birthplace-equal baseline 0.985 vs 1.000 / 0.756. So the plain rows match the bench; the hard negatives are an intentional harder minority. The bench is almost trivial for a rule that matches never-changed fields, so the 0.20 score of our model is about long-context matching (255 JSON candidates), not about hard entity cases.
- **Length caveat**: rows are long. Mean characters of state + options per stratum: 2 -> 1.1k, 16 -> 6.2k, 64 -> 23k, 128 -> 47k, 255 -> 92k. The 255 stratum only helps if training does not truncate or subsample options. Not exactly bench: the bench has no first/last-name swaps (we keep 0.7%), and 9% of bench rows have no perturbation at all (ours 14%).
- **route_financial / route_general_assistant**: raw banking77 (train) and clinc_oos `plus` (train; checked that all 175 bench train rows are `plus/train[source_row]`) utterances rendered through `convert_row` with the bench candidate dicts (77 and 151 options, upstream capitalisation kept, order shuffled per row), the bench instruction pool of each variant and the bench state `{"text": utterance}`. Excluded: every utterance whose normalised text appears as raw source text or as a state string of any of the 23,900 bench rows, in-train duplicates, and held-out near-duplicates (1 and 2 rows). Classes are sampled round-robin (banking77 25 to 92 per class because smaller classes run out after exclusions; clinc 36 to 45). Bench states are Qwen paraphrases of the raw utterance; ours are the raw utterances (small style shift).
- Credits: BANKING77, Casanueva, Temcinas, Gerz, Henderson, Vulic, "Efficient Intent Detection with Dual Sentence Encoders", NLP4ConvAI 2020 (CC-BY-4.0). CLINC150, Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP 2019 (CC-BY-3.0). The synthetic entity rows are ours; they contain no real persons.
## web/relevance (converters/v3/web_relevance.py)

- The bench rows (2,222) come from Tevatron/msmarco-passage (MS MARCO terms are non-commercial, so it is not used as training data here). Bench format: state `{"candidate_passage": {docid, text, title}, "query": q}`, two fixed candidates (Relevant / Not relevant), prior 1,090 true / 1,132 false (49.05%), one query-passage pair per row, negatives are topical passages that do not answer the query.
- Source: **MIRACL English** (`miracl/miracl` qrels + `miracl/miracl-corpus` passages; both HF cards say Apache-2.0). Judged relevant (label 1: the passage contains the answer) = true; judged NON-relevant (label 0, pooled from BM25/dense retrievers, so topical hard negatives) = false. English train + dev qrels: 3,662 queries, 10,225 relevant and 27,541 non-relevant judged pairs.
- At most 2 positives and 2 negatives per query, passages <= 900 chars (bench 95th percentile of the whole state is ~785 chars), 49.05% true like the bench, split train/val by query. Instructions are sampled from the bench's own instruction distribution. Bench-exact exclusions (query text, passage text, ids) then the held-out MinHash dedupe.
- Caveats: MIRACL queries are natural Wikipedia questions ("When was quantum field theory developed?") while the bench queries are short MS MARCO web queries and its passages are web text, so there is a domain shift; bench states are Qwen paraphrases, ours are raw text. Passage text is CC BY-SA 3.0 (Wikipedia); the Apache-2.0 label is the HF dataset-card licence of the annotations/corpus packaging. Wikipedia attribution: MIRACL passages are Wikipedia articles; keep the CC BY-SA notice if redistributing.

## Small synthetic tasks (converters/v3/synth_small_tasks.py)

The 27 small bench tasks (100 rows each, `synthetic_from_public_decision_contract`; v2 used Claude-written seeds) have free-text,
LLM-written states, often with a per-row free-text candidate set. This script generates rows with **seeded templates only (no LLM, no API)**:
instruction and candidate set copied from the task's bench rows, state keys named like the task's train rows, every value from our own pools.
For each task a gold rule is written in the script, scored on the task's DecisionBench TRAIN rows (`data_v2/decisionbench/decisionbench.train.jsonl`, 63 rows/task; the held-out file is never used for rules), and a task is built only if the rule reproduces >= 80% of train golds.

| task | rule accuracy on DB train | status |
|---|--:|---|
| dom-ad-detection | 63/63 = 100% | kept |
| tool-safety-gate | 59/63 = 93.7% | kept |
| semantic-line-match | 54/63 = 85.7% | kept (proxy rule: False iff comment line or several candidate lines; generated Falses are comment-outs and near-miss active lines) |
| runtime-outcome-verification | 32/63 = 50.8% | skipped (gold is noisy: Pass rows with a loading spinner) |
| agent-call-retention | 39/63 = 61.9% | skipped (best of two lexical-overlap rules) |
| tax-document-page-classification | 12/56 = 21% | skipped (option text vs header match) |
| all 20 other choice tasks | best option-overlap baseline <= 56% | skipped: the candidate set is free text per row and the gold is not a lexical function of the state |
| claim-evidence-verification, code-change-risk, tool-action-impact, agent-result-retention (all train golds True) | not scored by a rule | skipped (label noise: code-change-risk 'Low' on diffs the row calls critical; constant-label task) |

Labels are 50/50 (the bench is balanced by candidate id; the DB train split is not, e.g. dom-ad 67% true). The rules are keyword heuristics over the visible fields, so the generated text carries the same cues the rule reads; expect a style shift from the LLM-written bench states (templates are shorter and more regular). 400 rows per kept task (380 train + 20 val). `val` is only a template-fit check, not a new-scenario check.
