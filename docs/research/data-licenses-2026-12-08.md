# Data licence audit for the public data bundle (2026-12-08)

Sources: the HF API and cards, the upstream GitHub repos, and the per-row `source_json` licence in DecisionBench (Hanno-Labs/decision-bench@071b7b2).

## PUBLISH (permissive or attribution)
- ZefanCai/Open-Jev configs: CC0-1.0. First check the Wikispeedia and BoolQ auxiliary configs (see the conditions list).
- nvidia/HelpSteer3: CC-BY-4.0
- nvidia/When2Call: CC-BY-4.0
- Team-ACE/ToolACE: Apache-2.0
- openai/prm800k: MIT
- DenisPeskoff/2020_acl_diplomacy: CC-BY-4.0
- MuSiQue: CC-BY-4.0
- FinQA: MIT
- PolyAI/banking77: CC-BY-4.0
- clinc_oos: CC-BY-3.0
- synthetic/claude-seeds: our own rows
- DecisionBench rows from these sources:
  - ToolACE, esci and msmarco (Apache-2.0)
  - civil_comments (CC0)
  - Nemotron-PII, big_patent, LegalBench and Dutch entity resolution (CC-BY-4.0)
  - GitHub task repos under MIT, Apache-2.0 or PostgreSQL

## PUBLISH WITH CONDITIONS
- FOLIO: CC-BY-SA-4.0 (share-alike). Publish it as a separate shard that keeps the CC-BY-SA licence.
- Tobi-Bueck/customer-support-tickets: CC-BY-NC-4.0 (non-commercial). Publish it as a separate shard, or leave it out.
- Open-Jev configs that use Wikispeedia or BoolQ data: check the import manifests first.
- skillranker: MIT with a rider. Read the rider text first.

## EXCLUDE
- reticle (runtime-outcome-verification): FSL-1.1, a non-compete licence
- blink (codebase-result-ranking): no licence
- typesafe-mario (platformer-control-selection): no licence
- Lichess/chess-puzzles and RZ412/PokerBench: out of scope (#29)

## Attribution block for the dataset card
This dataset is derived in part from DecisionBench (Hanno-Labs/decision-bench) and its upstream sources:
- ToolACE (Apache-2.0)
- tasksource/esci (Apache-2.0)
- msmarco-passage (Apache-2.0)
- CivilComments (CC0)
- Nemotron-PII, big_patent, LegalBench and Dutch law-enforcement entity resolution
- PolyAI/banking77 (CC-BY-4.0)
- clinc_oos (CC-BY-3.0)
- MuSiQue (CC-BY-4.0)
- FinQA (MIT)
- GitHub task repos under MIT, Apache-2.0 or PostgreSQL licences

It is also derived from:
- ZefanCai/Open-Jev (CC0-1.0)
- nvidia/HelpSteer3 (CC-BY-4.0)
- nvidia/When2Call (CC-BY-4.0)
- Team-ACE/ToolACE (Apache-2.0)
- openai/prm800k (MIT, (c) 2023 OpenAI)
- DenisPeskoff/2020_acl_diplomacy (CC-BY-4.0, "It Takes Two to Lie", ACL 2020)
- tasksource/folio (CC-BY-SA-4.0)

Rows were reformatted, option order was shuffled, and labels were renamed. Claude (Anthropic) wrote the synthetic seed rows for OpenJev. Each source keeps its own licence. Changes were made.
