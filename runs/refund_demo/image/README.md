# Refund demo with a real image (zero-shot vision)

This is the OpenJev SFT-1 best checkpoint with real pixels in the context. The photo goes through Gemma 4 E2B's own
vision tower and `embed_vision` projector. The soft tokens (`<|image>` + N x `<|image|>` + `<image|>`) sit inside
`<|ctx|> ... <|/ctx|>`, ahead of the order text, with the shared segment id and normal positions.

**SFT-1 never trained on images, so this is zero-shot use of the vision path.**

- `openjev-refund-image.ipynb`: the Kaggle notebook, private kernel `piyushsar/openjev-refund-image`. It is generated
  by `build_notebook.py` from `cases_text.json`.
- The notebook loads the text model with the repo's `eval_prism.load_prism` and the vision weights straight from the
  base `model.safetensors`. It adds no library changes. Its helpers `encode_mm`, `collate_one` and `flag_logits_mm`
  are copies of `schema.encode`, `prism_collate` and `PrismOpenJev.flag_logits`, plus HF's multimodal merge: image
  positions take the vision features and look up the pad row for PLE.
- Kaggle inputs: `piyushsar/openjev-sft1-ckpts` (checkpoint) and the private `piyushsar/openjev-refund-image-assets`
  (repo source snapshot + `imgs/`).

## Images (`imgs/`, details in `imgs/SOURCES.json`)

| file | source | license | what is visible |
|---|---|---|---|
| cracked.jpg | [Cracked iPhone.jpg](https://commons.wikimedia.org/wiki/File:Cracked_iPhone.jpg), Ed6767, Wikimedia Commons | CC BY-SA 4.0 | iPhone front with heavily shattered screen glass |
| intact.jpg | [Unboxed Motorola Moto G35 5G.jpg](https://commons.wikimedia.org/wiki/File:Unboxed_Motorola_Moto_G35_5G.jpg), Savantup, Wikimedia Commons | CC0 | undamaged phone next to its retail box, case, charger, manuals |
| openbox.jpg | **synthetic**: rendered with PIL for this demo (no fitting real photo found on Commons) | CC0 | drawing of an open box with 2 items (phone case, charger) and a packing slip |

Both photos were resized to 1024 px wide. `cracked.jpg` is CC BY-SA 4.0, so attribution is required (above).

## Results (Kaggle CPU, fp32, run 1; `results.json`)

The GPU batch limit (2 sessions) was held by other OpenJev kernels, so this ran on a Kaggle CPU session. fp32 is
exact and the code is the same.

The text-only parity check against `prism_collate` + `model.flag_logits` gives max |dp| = **0.0** on 3 texts, with
identical ids, positions, segments and flags.

| case | full | p25 | p50 | p75 | none | escalate |
|---|---|---|---|---|---|---|
| (a) broken + cracked photo | 0.86 | 0.02 | 0.02 | 0.03 | 0.05 | 0.02 |
| (b) broken + intact photo | 0.81 | 0.03 | 0.02 | 0.04 | 0.06 | 0.03 |
| (c) broken, no image | 0.89 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 |
| (g) broken + gray control | 0.87 | 0.02 | 0.01 | 0.03 | 0.05 | 0.01 |
| (d) missing + open-box image | 0.29 | 0.14 | 0.24 | 0.13 | 0.16 | 0.05 |
| (e) missing, no image | 0.23 | 0.25 | 0.35 | 0.07 | 0.09 | 0.03 |

Deltas on `give_full_refund`: a-c -0.03, b-c -0.08, gray-c -0.02, a-gray -0.01. For d-e: full +0.06, p25 -0.10,
p50 -0.11. With the image placed after the text, full refund falls to 0.47-0.57 for every image alike.

Verdict: the image only perturbs the output; it does not inform it. The cracked photo, the intact photo and plain
gray give nearly the same output. Verified: strict weight load, token counts, segment and positions, and the image
inside the 512 sliding window. **Not verified:** no semantic check (such as base-Gemma captioning) was run on this
path, so a subtle merge bug cannot be fully ruled out. The most likely cause is that SFT-1 never trained on images.
Image-based decisions would then need SFT on image-in-context examples. `intact.jpg` is a different phone in a
busier scene, so the a-b gap is confounded. `openbox.jpg` is synthetic.
