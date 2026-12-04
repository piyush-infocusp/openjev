# HF storage (all repos private, namespace `psar`)

| repo | type | contents |
|---|---|---|
| `psar/openjev-data-v1` | dataset | `data/*.{train,val,test}.jsonl` (8 sources), STATS.md, README |
| `psar/openjev-data-v2` | dataset | packaged data_v2 (flat), `eval_only/` (DecisionBench held-out + When2Call test), MIX.md, manifest.json, weights.json |
| `psar/openjev-gemma4-e2b-prism` | model | main = README only; branches `sft1`, `sft-hf`, `sft1-cont`, each with best/, last/, evals/step_*/, log.jsonl, DONE.json, resume_latest/ (latest resume state; `sft1` has none locally) |

Download (token in env `HF_TOKEN`, never write it to files):
```python
from huggingface_hub import snapshot_download
snapshot_download("psar/openjev-gemma4-e2b-prism", revision="sft1-cont", allow_patterns=["best/*"], local_dir="ckpt")
snapshot_download("psar/openjev-data-v2", repo_type="dataset", allow_patterns=["*.train.jsonl","*.val.jsonl","weights.json","v2_mix.valmix.jsonl"], local_dir="data_v2_flat")
snapshot_download("psar/openjev-data-v2", repo_type="dataset", allow_patterns=["eval_only/*"])   # held-out, eval only
```
Never put `eval_only/` files in a train or val glob.

## Sources and credits

Licences were read from each source's own Hugging Face card on 2026-11-26 unless marked "unverified". Pages marked (HF) resolved via the HF API; GitHub/paper links come from the cards or are given from the maintainers' knowledge and were not all fetched. "Used" = what OpenJev took; "Changed" = our processing. All rows were converted into the plain TypeSafe Jev request/answer JSON (state + question + options + answers); no source text is distributed in any other form.

| Source | Authors / organisation | URL | Licence | Used | Changed |
|---|---|---|---|---|---|
| Banking77 | Casanueva, Temcinas, Gerz, Henderson, Vulic (PolyAI) | https://huggingface.co/datasets/PolyAI/banking77 (HF); we loaded the MTEB copy https://huggingface.co/datasets/mteb/banking77 (HF); https://github.com/PolyAI-LDN/task-specific-datasets | CC-BY-4.0 (PolyAI card); MIT (MTEB copy card) | train/test, query text + intent label (v1: all splits; v2: re-rendered train subset) | choice question over 77 intents; v2: shuffled options, relabelled in 3 case styles, optional 1-sentence label descriptions |
| CLINC150 (clinc_oos, plus) | Larson et al. (Clinc) | https://huggingface.co/datasets/clinc/clinc_oos (HF); https://github.com/clinc/oos-eval | CC-BY-3.0 | utterance + intent, incl. out-of-scope | choice + in/out-of-scope yes/no question; v2: re-rendered as above, out-of-scope balanced |
| Diplomacy deception | Peskoff et al. (ACL 2020) | https://github.com/DenisPeskoff/2020_acl_diplomacy (downloaded from GitHub; no HF page resolved) | unverified (not stated in files we fetched) | messages + truthful/deceptive labels | yes/no question; v2: balanced 591 true / 591 false |
| HelpSteer3 (preference) | NVIDIA (Wang et al.) | https://huggingface.co/datasets/nvidia/HelpSteer3 (HF) | CC-BY-4.0 | preference config, prompt + response + rating | score question; re-rendered |
| Lichess puzzles | Lichess.org community / lichess database | https://huggingface.co/datasets/Lichess/chess-puzzles (HF); https://github.com/lichess-org/database | CC0-1.0 | FEN + solution moves | choice (next move) + score; re-rendered |
| PokerBench | Zhuang et al. (pokerllm) | https://huggingface.co/datasets/RZ412/PokerBench (HF); https://github.com/pokerllm/pokerbench | Apache-2.0 | pre-/post-flop game states and optimal action | choice question; re-rendered |
| PRM800K | Lightman et al. (OpenAI) | https://github.com/openai/prm800k (raw phase1/phase2 files downloaded from GitHub) | unverified (repo licence not re-checked) | step-level human ratings | score question (bad/neutral/good, balanced 800 each in v2) |
| Customer support tickets | Tobi-Bueck (HF user) | https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets (HF) | **CC-BY-NC-4.0 (non-commercial)** | ticket text + queue/priority labels | choice question; re-rendered |
| Open-Jev | ZefanCai (Open-Jev authors) | https://huggingface.co/datasets/ZefanCai/Open-Jev (HF) | CC0-1.0 for generated records (card: does not cover upstream wording or external assets; Wikispeedia rows excluded) | 11 configs, train/val splits | same-(source,state) rows merged into one request of up to 6 questions; capped per config; 3,327 soft-target questions skipped |
| When2Call | Ross, Mahabaleshwarkar, Suhara (NVIDIA) | https://huggingface.co/datasets/nvidia/When2Call (HF); https://github.com/NVIDIA/When2Call; https://aclanthology.org/2025.naacl-long.174/ | CC-BY-4.0 | train_sft + train_pref; test split (eval only) | next_action choice (call_tool / ask_for_missing_info / cannot_answer), classes balanced, extra tool-choice question |
| ToolACE | Liu et al. (Team-ACE) | https://huggingface.co/datasets/Team-ACE/ToolACE (HF); https://arxiv.org/abs/2409.00920 | Apache-2.0 | single-call rows | tool-selection choice over 4-250 tools (own tools + same-domain distractors) |
| FOLIO | Han et al. (Yale LILY) | https://huggingface.co/datasets/tasksource/folio (HF); https://github.com/Yale-LILY/FOLIO | card tag "cc" (unspecific); CC-BY-SA-4.0 per upstream, unverified | train split | 3-way choice with 5 label wordings |
| MuSiQue | Trivedi et al. (TACL 2022) | https://huggingface.co/datasets/dgslibisey/MuSiQue (HF; card empty) | CC-BY-4.0 (upstream; HF card has no licence, unverified) | musique_ans_v1.0 train | answer choice + evidence-sufficiency yes/no |
| FinQA | Chen et al. (EMNLP 2021) | https://huggingface.co/datasets/dreamerdeo/finqa (HF; card has no licence); https://github.com/czyssrs/FinQA | MIT (upstream repo; unverified here) | train split | score question over 4 ascending numeric candidates |
| DecisionBench | Hanno-Labs | https://huggingface.co/datasets/Hanno-Labs/decision-bench (HF, rev 071b7b2) | other (per-row source licence, from the card) | all 23,900 rows | converted; 70/30 task-stratified split, 30% held-out in `eval_only/`; user-approved for training |
| Synthetic data | Generated by Anthropic's Claude for this project (240 seeds, expanded x10 by script) | this repo | written for OpenJev | all | n/a |
| TypeSafe Jev format | TypeSafe | https://docs.typesafe.ai | n/a (format spec) | request/answer JSON format | none (copied exactly) |
| Sarvam Prism | Sarvam AI | https://www.sarvam.ai/blogs/sarvam-prism | n/a | attention-mask design (model only) | adapted: flag token plays the answer token |
| Gemma 4 E2B-it | Google | https://huggingface.co/google/gemma-4-E2B-it (HF) | Apache-2.0 (per its HF card) | base model, text decoder only | LoRA r16 + Prism mask + flag head |

### BibTeX (as given on the source cards; entries marked * are not on a fetched card and carry only fields we are confident of, see the source page)

```bibtex
@inproceedings{Casanueva2020,
  author    = {I{\~{n}}igo Casanueva and Tadas Temcinas and Daniela Gerz and Matthew Henderson and Ivan Vulic},
  title     = {Efficient Intent Detection with Dual Sentence Encoders},
  year      = {2020},
  url       = {https://arxiv.org/abs/2003.04807},
  booktitle = {Proceedings of the 2nd Workshop on NLP for ConvAI - ACL 2020}
}
@inproceedings{larson-etal-2019-evaluation,
  title     = {An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction},
  author    = {Larson, Stefan and Mahendran, Anish and Peper, Joseph J. and Clarke, Christopher and Lee, Andrew and Hill, Parker and Kummerfeld, Jonathan K. and Leach, Kevin and Laurenzano, Michael A. and Tang, Lingjia and Mars, Jason},
  booktitle = {Proceedings of EMNLP-IJCNLP 2019},
  year      = {2019},
  url       = {https://www.aclweb.org/anthology/D19-1131}
}
@misc{wang2025helpsteer3preferenceopenhumanannotatedpreference,
  title         = {HelpSteer3-Preference: Open Human-Annotated Preference Data across Diverse Tasks and Languages},
  author        = {Zhilin Wang and Jiaqi Zeng and Olivier Delalleau and Hoo-Chang Shin and Felipe Soares and Alexander Bukharin and Ellie Evans and Yi Dong and Oleksii Kuchaiev},
  year          = {2025}, eprint = {2505.11475}, archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2505.11475}
}
@misc{liu2024toolacewinningpointsllm,
  title  = {ToolACE: Winning the Points of LLM Function Calling},
  author = {Weiwen Liu and others},
  year   = {2024}, eprint = {2409.00920}, archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2409.00920}
}
@article{han2022folio,
  title   = {FOLIO: Natural Language Reasoning with First-Order Logic},
  author  = {Han, Simeng and Schoelkopf, Hailey and Zhao, Yilun and others},
  journal = {arXiv preprint arXiv:2209.00840},
  year    = {2022}, url = {https://arxiv.org/abs/2209.00840}
}
@misc{gemmateam2026gemma4,
  title = {Gemma 4 Technical Report}, author = {Gemma Team}, year = {2026},
  eprint = {2607.02770}, archivePrefix = {arXiv}, primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2607.02770}
}
@inproceedings{ross2025when2call,   % *
  title     = {When2Call: When (not) to Call Tools},
  author    = {Hayley Ross and Ameya Sunil Mahabaleshwarkar and Yoshi Suhara},
  booktitle = {Proceedings of NAACL 2025},
  year      = {2025}, url = {https://aclanthology.org/2025.naacl-long.174/}
}
@article{lightman2023lets,   % *
  title   = {Let's Verify Step by Step},
  author  = {Lightman, Hunter and others},
  journal = {arXiv preprint arXiv:2305.20050}, year = {2023}
}
@inproceedings{peskoff2020diplomacy,   % *
  title     = {It Takes Two to Lie: One to Lie, and One to Listen},
  author    = {Peskoff, Denis and others},
  booktitle = {Proceedings of ACL 2020}, year = {2020},
  note      = {citation: see https://github.com/DenisPeskoff/2020_acl_diplomacy}
}
@article{trivedi2022musique,   % *
  title   = {MuSiQue: Multihop Questions via Single-hop Question Composition},
  author  = {Trivedi, Harsh and others},
  journal = {Transactions of the Association for Computational Linguistics}, year = {2022}
}
@inproceedings{chen2021finqa,   % *
  title     = {FinQA: A Dataset of Numerical Reasoning over Financial Data},
  author    = {Chen, Zhiyu and others},
  booktitle = {Proceedings of EMNLP 2021}, year = {2021}
}
@misc{zhuang2025pokerbench,   % *
  title  = {PokerBench: Training Large Language Models to become Professional Poker Players},
  author = {Zhuang, Richard and others}, year = {2025}, eprint = {2501.08328}, archivePrefix = {arXiv}
}
```

No citation is requested by the cards of Lichess/chess-puzzles, Tobi-Bueck/customer-support-tickets, ZefanCai/Open-Jev, Hanno-Labs/decision-bench; see their pages (links above). Cite TypeSafe Jev (docs.typesafe.ai) and Sarvam Prism (sarvam.ai/blogs/sarvam-prism) by URL.
