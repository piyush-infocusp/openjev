---
library_name: transformers
license: other
base_model: google/gemma-4-E2B-it
tags:
- openjev
- custom_code
- gemma4
- decision-making
- calibration
---
# openjev-gemma4-e2b-prism

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/#fileId=https://huggingface.co/psar/openjev-gemma4-e2b-prism/blob/hf-release-sft-d2-01/notebook.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://huggingface.co/psar/openjev-gemma4-e2b-prism/blob/hf-release-sft-d2-01/notebook.ipynb)

```python
# pip install "transformers>=5.17" torch
from transformers import AutoModel

m = AutoModel.from_pretrained("psar/openjev-gemma4-e2b-prism", revision="hf-release-sft-d2-01", trust_remote_code=True)
m.ask({
    "state": "Available tools:\n- get_weather: Current weather for a city. Arguments: city (required).\n\nUser: What is the weather in Paris right now?",
    "questions": {"next_action": {
        "type": "choice",
        "instructions": "Which response should the assistant give to the user's last message?",
        "criteria": {
            "call_tool": "Call one of the available tools: it can do the task and the user gave every required argument",
            "ask_for_missing_info": "Ask the user for a required detail that is missing before any tool can be called",
            "answer_directly": "Answer from general knowledge without calling a tool",
            "cannot_answer": "Tell the user this cannot be done: no available tool can do it"}}}})
# -> {"next_action": {"type": "choice", "choice": "call_tool", "probabilities": {...}, "confidence": ...}}
```

No OpenJev checkout, no peft, no extra files: the weights are standalone (the LoRA adapter is merged into the Gemma 4 weights) and the model code is in this repo (`modeling_openjev.py`, `configuration_openjev.py`), so `trust_remote_code=True` is required. Needs `torch` and `transformers>=5.17` (tested with 5.17.0). The base model is not downloaded.

> **Use terms:** research and non-commercial use only. The training data includes one CC-BY-NC-4.0 source (customer support tickets) and DecisionBench rows under per-row licences; the base model google/gemma-4-E2B-it is under Apache-2.0 per its card. See "Sources and credits" below.

## What it does

OpenJev answers decision questions about a `state` in **one forward pass**, with calibrated probabilities, in the TypeSafe Jev request/answer JSON (unchanged):

| type | `criteria` | answer |
|---|---|---|
| `noul` | `{"true": "...", "false": "..."}` | `{"type": "noul", "noul": p_true}` |
| `choice` | `{option: description}` (2..255) | `{"type": "choice", "choice", "probabilities", "confidence"}` |
| `score` | `["level0", "level1", ...]` (2+) | `{"type": "score", "score", "legend", "probabilities", "confidence"}` |

`m.ask(request)` returns the answers object `{question name: answer}`; `m.ask([r1, r2, ...])` answers a batch. Several questions in one request are answered together. Option order does not change the answer (Prism mask, below).

**Memory.** bf16 weights are 9.3 GB (2.35B of the 4.65B parameters are Gemma 4's per-layer embedding table, a lookup). GPU: `dtype=torch.float16` on a T4 (the training dtype), `torch.bfloat16` on Ampere or newer, with `device_map="cuda"`. CPU: the default bf16 works; fp32 needs ~19 GB of RAM.

## Model

google/gemma-4-E2B-it, text decoder only, with a Prism-style attention mask (Sarvam Prism): the state + question block is read bidirectionally, each option sees that block and itself (never other options), all options start at the same position, and the `<|flag|>` token after each option plays the answer token (it also sees the sibling flags of its question). A linear flag head gives one logit per option; a softmax over a question's flags gives its probabilities; confidence is `(n * p_max - 1) / (n - 1)`, as in Jev.

This release is run **`sft-d2-01`** (best checkpoint, step 3000; branch `sft-d2-01` holds the training-format checkpoint): 3,000 SFT steps from `sft-d1-03` on data v2, LoRA r16, DDP 2xT4.

| eval (original checkpoint, OpenJev `tools/eval_v2.py`) | result |
|---|---|
| val-mix (data v2) | acc 0.804, nll 0.487 |
| DecisionBench held-out (7,172 rows, 43 tasks; in-family: the DecisionBench train split was used) | acc 0.764 |
| When2Call test (MCQ) | acc 0.568 |

**Equivalence with the training checkpoint.** On CPU in fp32, this release reproduces the probabilities of `tools/eval_v2.py`'s scoring of the original checkpoint (20 When2Call val + 20 DecisionBench held-out rows) with the same argmax on all 40 rows; the largest absolute probability difference is 0.011 (When2Call) and 0.005 (DecisionBench), from rounding the merged LoRA weights to bf16 (an fp32 export of a tiny Gemma 4 matches to 1e-4). Shuffling the options changes the probabilities by at most 1e-7.

**Files.** `model-0000x-of-00003.safetensors`: Gemma 4 text decoder weights with LoRA merged (bf16), plus the fp32 template-token rows (`template.embed`, `template.ple`, `template.delta`) and flag head (`flag_head`). `openjev_release.json`: SHA-256 of the source checkpoint files and merge settings.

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
