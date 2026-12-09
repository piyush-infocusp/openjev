"""Build openjev-latest-demo.ipynb (the Kaggle notebook) from the cell sources below.
Run: .venv/bin/python runs/refund_demo/image/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# OpenJev latest checkpoint demo: refund bot, 3 generic decisions, zero-shot images

**OpenJev** is an open replica of TypeSafe's *Jev* decision API. A request has one `state` (the context) and named
`questions`. The model answers every question in **one forward pass**: each answer option ends with a `<|flag|>`
token, a small linear head reads one logit per flag, and a softmax over a question's flags gives the option
probabilities. There is no text generation and no chat template.

The backbone is **Gemma 4 E2B** with a LoRA adapter (r=16), trained with the *Prism* attention mask: the context and
question are read in both directions, each option sees the shared block and itself, and the flags compare options.
This notebook uses the **latest and best checkpoint**: the **SFT-1 continuation, step 1000 best** (val acc 0.638 /
val nll 0.960), kernel `piyushsar/openjev-prism-sft1-cont`, output dir `out/sft2/best`. It runs on CPU (fp32).
The **images are zero-shot**: no checkpoint was ever trained on an image.

**The refund question** (same as the text-only refund demo):

* name: `refund_decision`
* instructions: *Decide how to handle the customer's refund request. Order value is given in the context.*
* the 6 options: `give_full_refund`, `give_partial_refund_25`, `give_partial_refund_50`, `give_partial_refund_75`,
  `do_not_give_refund`, `escalate_to_human`

**What is new here:** the customer's photo goes in as **real pixels**. It runs through Gemma 4's own vision encoder
(`vision_tower` + `embed_vision`). The resulting soft tokens sit **inside** `<|ctx|> ... <|/ctx|>`, before the order
text, laid out as Gemma's processor does it (`<|image>` + N x `<|image|>` + `<image|>`). They take the shared (context)
segment id and normal positions, so the Prism mask treats them like any other context token.

> **Caveat: this is zero-shot use of the vision path.** The SFT-1 continuation trained on text only and never saw an image. The
> vision tower and projector are the untouched Gemma 4 weights. Only the LoRA layers, the template tokens and the flag
> head come from OpenJev training. Whatever the image does here, OpenJev was never taught to do it.
""")

code(r"""
# Setup: OpenJev source (zipped from the local repo, in the assets dataset) + pinned libraries
import glob, os, sys, zipfile, subprocess
WORK = "/tmp/openjev_src"   # not /kaggle/working, so the source is not saved as output
import shutil
# Kaggle may keep an uploaded .zip as a file or unpack it into a folder: handle both.
zips = [p for p in glob.glob("/kaggle/input/**/openjev_src.zip", recursive=True) if os.path.isfile(p)]
if zips:
    zipfile.ZipFile(zips[0]).extractall(WORK)
else:
    src = os.path.dirname(glob.glob("/kaggle/input/**/openjev-refund-image-assets/**/eval_prism.py", recursive=True)[0])
    shutil.copytree(src, WORK, dirs_exist_ok=True)
srcs = glob.glob("/kaggle/input/**/SOURCES.json", recursive=True)
if not srcs:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/imgs.zip", recursive=True)[0]).extractall("/kaggle/working/imgs")
    srcs = glob.glob("/kaggle/working/imgs/**/SOURCES.json", recursive=True)
IMG_DIR = os.path.dirname(srcs[0])
os.chdir(WORK); sys.path.insert(0, WORK)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.17", "peft", "safetensors"])
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
import torch, transformers
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "transformers", transformers.__version__, "| device:",
      torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU (fp32)")
print("images:", sorted(os.listdir(IMG_DIR)))
""")

md(r"""
## Load the model: SFT-1 continuation checkpoint + Gemma 4 vision tower

The text model is loaded with the repo's own eval loader, `eval_prism.load_prism`. It is the same code path the
OpenJev evals use: base Gemma 4 E2B text decoder, LoRA adapter, flag head, template-token embeddings and delta,
and the template tokens' PLE rows. That loader drops the vision and audio towers to save memory, so the vision
tower (`model.vision_tower.*`) and its projector (`model.embed_vision.*`) are loaded here directly from the same
base `model.safetensors`, with strict key matching. The vision path runs in fp32 (it is only 167M parameters).
Its output is cast to the text model's dtype (fp16 on a T4, fp32 on CPU).
""")

code(r"""
import json
import eval_prism, train_prism as tp
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel, Gemma4MultimodalEmbedder
from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil

CKPT = [d for d in glob.glob("/kaggle/input/**/out/sft2/best", recursive=True) if os.path.isfile(d + "/prism_config.json")][0]
print("checkpoint:", CKPT)
print(open(os.path.join(CKPT, "prism_config.json")).read())
model, tok, args = eval_prism.load_prism(CKPT, DEVICE, "auto")
model.eval()
BASE = json.load(open(os.path.join(CKPT, "prism_config.json")))["base"]

cfg = AutoConfig.from_pretrained(BASE)
vcfg = cfg.vision_config
vcfg._attn_implementation = "sdpa"
VISION = Gemma4VisionModel(vcfg)
EMBED_VISION = Gemma4MultimodalEmbedder(vcfg, cfg.text_config)
with safe_open(hf_hub_download(BASE, "model.safetensors"), "pt") as f:
    for mod, prefix in ((VISION, "model.vision_tower."), (EMBED_VISION, "model.embed_vision.")):
        sd = {k[len(prefix):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)}
        print(prefix, len(sd), "tensors:", mod.load_state_dict(sd, strict=True))
VISION = VISION.to(DEVICE, torch.float32).eval()
EMBED_VISION = EMBED_VISION.to(DEVICE, torch.float32).eval()
IMAGE_PROC = Gemma4ImageProcessorPil.from_pretrained(BASE)

IMG_ID, BOI_ID, EOI_ID = cfg.image_token_id, *tok.convert_tokens_to_ids(["<|image>", "<image|>"])
TEXT = model._text_backbone()
print({"image_token_id": IMG_ID, "boi": BOI_ID, "eoi": EOI_ID, "dtype": str(model.get_input_embeddings().weight.dtype),
       "sliding_window": TEXT.config.sliding_window, "pad_token_id": TEXT.config.pad_token_id,
       "vocab_size_per_layer_input": TEXT.config.vocab_size_per_layer_input, "max_state_tokens": args.max_state_tokens})
""")

md(r"""
## Inputs with an image inside the context

`encode_mm` is a copy of `openjev.schema.encode`. The only change is that the state can be a list of parts:
text, or an image given as its soft-token count `N`. An image becomes `<|image>`, then N x `<|image|>`, then
`<image|>`. Segments, question ids and positions come from the repo's own `openjev.prism.layout`. Every token
outside an option (image tokens included) gets the shared segment 0 and the next position. The mask itself is
the repo's `model.masks()` (`prism_mask`).

`flag_logits_mm` is a copy of `PrismOpenJev.flag_logits` with the multimodal steps of HF's `Gemma4Model.forward`:
* the image soft tokens replace the embeddings at the `<|image|>` positions (`masked_scatter`), and
* for the per-layer embeddings (PLE), image positions look up the **pad** row, as HF does (`llm_input_ids`).
  The text model then adds the context part of PLE from the merged embeddings
  (`project_per_layer_inputs`), so image positions still get a PLE signal built from the image features.
  `<|image>` and `<image|>` are ordinary tokens with their own embedding and PLE rows.
""")

code(r"""
import torch.nn.functional as F
from PIL import Image
from openjev.schema import CTX, CTX_END, Q, Q_END, INSTR, OPT, FLAG, Schema, Encoded, encode
from openjev.prism import PrismBatch, layout, host_to_device, prism_collate
from openjev.data import record_from_dict

LABELS = ["give_full_refund", "give_partial_refund_25", "give_partial_refund_50",
          "give_partial_refund_75", "do_not_give_refund", "escalate_to_human"]
INSTRUCTIONS = "Decide how to handle the customer's refund request. Order value is given in the context."
SCHEMA = Schema().choice("refund_decision", {l: "" for l in LABELS}, INSTRUCTIONS)
OPT_ID, FLAG_ID = tok.convert_tokens_to_ids([OPT, FLAG])
PAD_ID = tok.pad_token_id if tok.pad_token_id is not None else 0


def encode_mm(parts, schema, max_state_tokens=2048):
    # copy of openjev.schema.encode; parts: list of str (text) or int (an image of that many soft tokens)
    ids = []

    def special(t):
        ids.append(tok.convert_tokens_to_ids(t)); return len(ids) - 1

    def text(s, limit=None):
        t = tok(s, add_special_tokens=False)["input_ids"]; ids.extend(t[:limit] if limit else t)

    special(CTX)
    for p in parts:
        if isinstance(p, str):
            text(p, max_state_tokens)
        else:
            ids.extend([BOI_ID] + [IMG_ID] * int(p) + [EOI_ID])
    special(CTX_END)
    readouts = []
    for q in schema.questions:
        special(Q); text(q.name)
        special(INSTR); text(q.instructions or "")
        flags = []
        for label in q.labels:
            special(OPT); text(label); flags.append(special(FLAG))
        special(Q_END)
        readouts.append({"type": q.type, "name": q.name, "flags": flags})
    return Encoded(ids, readouts)


def collate_one(e, schema, pad_to_multiple_of=8):
    # prism_collate for a single request (pack_len=0), on an already encoded request
    L = len(e.input_ids)
    n = -(-L // pad_to_multiple_of) * pad_to_multiple_of
    s, q, f, p = layout(e.input_ids, e.readouts, OPT_ID, FLAG_ID)
    t = lambda x: torch.tensor(x)
    input_ids = torch.full((1, n), PAD_ID, dtype=torch.long); input_ids[0, :L] = t(e.input_ids)
    attn = torch.zeros((1, n), dtype=torch.long); attn[0, :L] = 1
    seg = torch.full((1, n), -1, dtype=torch.long); seg[0, :L] = t(s)
    qix = torch.full((1, n), -1, dtype=torch.long); qix[0, :L] = t(q)
    isf = torch.zeros((1, n), dtype=torch.bool); isf[0, :L] = t(f)
    doc = torch.full((1, n), -1, dtype=torch.long); doc[0, :L] = 0
    pos = torch.zeros((1, n), dtype=torch.long); pos[0, :L] = t(p)
    pos[0, L:] = torch.arange(max(p) + 1, max(p) + 1 + n - L)
    flags = [fl for rq in e.readouts for fl in rq["flags"]]
    groups, start = [], 0
    for rq in e.readouts:
        groups.append({"type": rq["type"], "name": rq["name"], "start": start, "end": start + len(rq["flags"])})
        start += len(rq["flags"])
    flag_index = torch.tensor([[0, fl] for fl in flags], dtype=torch.long)
    return PrismBatch(input_ids, attn, flag_index, [groups], [[None] * len(schema.questions)], [schema],
                      position_ids=pos, segment=seg, question=qix, is_flag=isf, doc=doc)
""")

code(r"""
def load_image(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, str) and image.startswith("http"):
        import io, urllib.request
        req = urllib.request.Request(image, headers={"User-Agent": "openjev-demo/0.1"})
        return Image.open(io.BytesIO(urllib.request.urlopen(req).read())).convert("RGB")
    return Image.open(image).convert("RGB")


@torch.no_grad()
def image_features(img):
    # Gemma4Model.get_image_features for one image: (N, hidden) soft tokens. fp32, outside any autocast.
    x = IMAGE_PROC([img], return_tensors="pt")
    n = int(x["num_soft_tokens_per_image"][0])
    with torch.autocast(DEVICE, enabled=False):
        h = VISION(pixel_values=x["pixel_values"].to(DEVICE, torch.float32),
                   pixel_position_ids=x["image_position_ids"].to(DEVICE)).last_hidden_state
        feats = EMBED_VISION(h)
    assert feats.shape[0] == n, (feats.shape, n)
    return feats


@torch.no_grad()
def flag_logits_mm(b, feats=None):
    # copy of PrismOpenJev.flag_logits + the multimodal merge of HF Gemma4Model.forward
    ids = b.input_ids
    emb = model.embed(ids)
    img = ids == IMG_ID
    if feats is not None:
        assert int(img.sum()) == feats.shape[0], (int(img.sum()), feats.shape)
        emb = emb.masked_scatter(img[..., None].expand_as(emb), feats.to(emb.dtype))
    else:
        assert not img.any()
    v_ple = TEXT.config.vocab_size_per_layer_input
    pad = TEXT.config.pad_token_id or 0
    ple_ids = torch.where((ids >= v_ple) | img, torch.full_like(ids, pad), ids)
    ple = TEXT.get_per_layer_inputs(ple_ids.to(TEXT.embed_tokens_per_layer.weight.device), None)
    hs = model.backbone(inputs_embeds=emb, per_layer_inputs=host_to_device(ple, ids.device),
                        attention_mask=model.masks(b), position_ids=b.position_ids,
                        use_cache=False).last_hidden_state.float()
    idx = b.flag_index
    return model.flag_head(hs[idx[:, 0], idx[:, 1]]).squeeze(-1)


def decide(context, options, question="decision", instructions="", image=None, where="start", debug=False):
    # Option probabilities for one question about `context`, optionally with a photo (path, URL or PIL image).
    # options: list of option labels. where="start": image right after <|ctx|>; "end": after the text.
    options = list(options)
    schema = Schema().choice(question, {l: "" for l in options}, instructions)
    feats, parts = None, [context]
    if image is not None:
        feats = image_features(load_image(image))
        parts = [feats.shape[0], context] if where == "start" else [context, feats.shape[0]]
    e = encode_mm(parts, schema, args.max_state_tokens)
    b = collate_one(e, schema).to(DEVICE)
    with tp.autocast(DEVICE, model):
        lg = flag_logits_mm(b, feats).float().cpu()
    probs = dict(zip(options, lg.softmax(-1).tolist()))
    if debug:
        return probs, e, b
    return probs


def refund(text, image=None, **kw):
    return decide(text, LABELS, "refund_decision", INSTRUCTIONS, image, **kw)
""")

md(r"""
## Check 1: text-only parity with the repo's eval path

Before any image is used, `refund(text)` must match the repo's own eval path, `prism_collate` +
`model.flag_logits`, the code `eval_prism.py` and the text-only refund demo use. Both run on the same model
object with the same autocast, so the token ids must be identical and the probabilities should differ by
about 0 (the requirement is < 1e-3).
""")

code(r"""
BROKEN = ("Order #48213, smartphone, $499.00, delivered 2 days ago. Return policy: 30 days, full refund for items "
          "damaged on arrival. Customer message: \"My new phone arrived with a cracked screen. I want my money back.\"")
MISSING = "__MISSING__"
PARITY_TEXTS = [BROKEN, MISSING,
                "Order #51377, running shoes, $85.00, delivered 40 days ago. Return policy: 30 days for returns. "
                "Customer message: \"The shoes work fine but I changed my mind and don't like the color. Can I get a refund?\""]
worst = 0.0
for txt in PARITY_TEXTS:
    r = record_from_dict({"id": "parity", "source": "demo/refund", "state": txt,
                          "questions": SCHEMA.to_dict(), "answers": {}})
    ref_b = prism_collate(tok, [r], args.max_state_tokens).to(DEVICE)
    with torch.no_grad(), tp.autocast(DEVICE, model):
        ref = model.flag_logits(ref_b).float().cpu().softmax(-1)
    mine, e, b = refund(txt, debug=True)
    assert e.input_ids == encode(tok, txt, SCHEMA, args.max_state_tokens).input_ids
    for k in ("input_ids", "position_ids", "segment", "question", "is_flag", "doc", "flag_index"):
        assert torch.equal(getattr(b, k).cpu(), getattr(ref_b, k).cpu()), k
    d = (torch.tensor(list(mine.values())) - ref).abs().max().item()
    worst = max(worst, d)
    print(f"max |dp| = {d:.2e}   repo:", [round(x, 3) for x in ref.tolist()])
PARITY = {"max_abs_diff": worst, "pass": worst < 1e-3}
print("PARITY", PARITY)
assert PARITY["pass"]
""")

md(r"""
## The test images

Real photos from Wikimedia Commons; sources and licenses are in `imgs/SOURCES.json` (and the repo README).
A plain gray image is added as a **control**: if the gray image moves the answer as much as the real photos do,
the model is reacting to *an image being there*, not to what is in it.
""")

code(r"""
import matplotlib.pyplot as plt
SOURCES = json.load(open(os.path.join(IMG_DIR, "SOURCES.json")))
IMAGES = {s["file"]: os.path.join(IMG_DIR, s["file"]) for s in SOURCES}
IMAGES["gray (control)"] = Image.new("RGB", (768, 768), (128, 128, 128))
fig, axes = plt.subplots(1, len(IMAGES), figsize=(4 * len(IMAGES), 4))
for ax, (name, im) in zip(axes, IMAGES.items()):
    ax.imshow(load_image(im)); ax.set_title(name); ax.axis("off")
plt.tight_layout(); plt.show()
for s in SOURCES:
    print(f"{s['file']}: {s['what_is_visible']}  [{s['license']}, {s['page_url']}]")
""")

md(r"""
## The cases

Within each group the order details and the customer message are **identical**. Only the image changes.

| case | text | image |
|---|---|---|
| a | broken item (cracked phone screen) | cracked-screen photo |
| b | same | intact phone photo (evidence contradicts the claim) |
| c | same | no image |
| g | same | plain gray image (control) |
| d | missing item | photo of the open box showing 2 items |
| e | same | no image |
""")

code(r"""
CASES = [
    ("a", "broken + cracked-screen photo", BROKEN, IMAGES.get("cracked.jpg")),
    ("b", "broken + intact-phone photo", BROKEN, IMAGES.get("intact.jpg")),
    ("c", "broken, no image", BROKEN, None),
    ("g", "broken + gray image (control)", BROKEN, IMAGES["gray (control)"]),
    ("d", "missing + open-box photo", MISSING, IMAGES.get("openbox.jpg")),
    ("e", "missing, no image", MISSING, None),
]
RESULTS = {}
for cid, title, txt, im in CASES:
    p, e, b = refund(txt, im, debug=True)
    RESULTS[cid] = p
    n_img = sum(1 for t in e.input_ids if t == IMG_ID)
    flag_pos = b.position_ids[0, b.flag_index[:, 1]].tolist()
    print(f"({cid}) {title:32s} tokens={len(e.input_ids):4d} image_tokens={n_img:3d} "
          f"max_pos={int(b.position_ids[0, :len(e.input_ids)].max())} flag_pos={flag_pos[0]}..{flag_pos[-1]}  "
          f"top={max(p, key=p.get)} ({max(p.values()):.2f})")
# Variant: image after the text (end of the context) instead of before it
RESULTS_END = {cid: refund(txt, im, where="end") for cid, title, txt, im in CASES if im is not None}
""")

code(r"""
import pandas as pd
SHORT_MAP = dict(zip(LABELS, ["full", "partial 25", "partial 50", "partial 75", "no refund", "escalate"]))

def show(results, titles, heading):
    ids = list(results)
    cols = 3
    rows = -(-len(ids) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.2 * rows), squeeze=False)
    for ax, cid in zip(axes.flat, ids):
        labs = list(results[cid]); v = [results[cid][l] for l in labs]
        top = max(range(len(v)), key=v.__getitem__)
        ax.barh([SHORT_MAP.get(l, l) for l in labs], v, color=["#2a6fdb" if i == top else "#a9c1ea" for i in range(len(v))])
        for i, x in enumerate(v):
            ax.text(min(x + 0.01, 0.9), i, f"{x:.2f}", va="center", fontsize=9)
        ax.set_xlim(0, 1); ax.invert_yaxis(); ax.set_title(f"({cid}) {titles[cid]}", fontsize=10)
    for ax in list(axes.flat)[len(ids):]:
        ax.axis("off")
    fig.suptitle(heading); plt.tight_layout(); plt.show()
    df = pd.DataFrame({f"({c}) {titles[c]}": results[c] for c in ids}).T
    display(df.round(2))
    return df

TITLES = {cid: title for cid, title, _, _ in CASES}
DF = show(RESULTS, TITLES, "refund_decision probabilities (image before the text)")
""")

code(r"""
DF_END = show(RESULTS_END, TITLES, "variant: image after the text")

def delta(x, y, res=RESULTS):
    return {l: round(res[x][l] - res[y][l], 3) for l in LABELS}

DELTAS = {"a-c (cracked photo vs none)": delta("a", "c"), "b-c (intact photo vs none)": delta("b", "c"),
          "g-c (gray vs none)": delta("g", "c"), "a-b (cracked vs intact)": delta("a", "b"),
          "a-g (cracked vs gray)": delta("a", "g"), "d-e (open-box photo vs none)": delta("d", "e")}
display(pd.DataFrame(DELTAS).T)
os.makedirs("/kaggle/working/out", exist_ok=True)
json.dump({"parity": PARITY, "image_first": RESULTS, "image_last": RESULTS_END, "deltas": DELTAS,
           "cases": {cid: {"title": t, "text": txt} for cid, t, txt, _ in CASES}},
          open("/kaggle/working/out/results.json", "w"), indent=1)
print(json.dumps({"parity": PARITY, "image_first": {k: {l: round(x, 3) for l, x in v.items()} for k, v in RESULTS.items()},
                  "image_last": {k: {l: round(x, 3) for l, x in v.items()} for k, v in RESULTS_END.items()},
                  "deltas": DELTAS}))
""")

md(r"""
## Three short non-refund examples (text only)

`decide` is generic: any context, any list of options, an optional question name and instructions.
Tool selection with 5 tools, a yes/no policy check and a 4-level priority score.
""")

code(r"""
EXTRA = {
  "tool": ("Tool selection (5 tools)",
    "User request: \"What was our total revenue last quarter, broken down by region?\"",
    ["web_search", "sql_query", "send_email", "calculator", "calendar_lookup"], "tool_choice",
    "Pick the single best tool to answer the user's request."),
  "policy": ("Yes/no policy check",
    "Policy: employees may expense meals up to $50 per day while travelling. Claim: $38 dinner on a business trip, receipt attached.",
    ["yes", "no"], "policy_compliant", "Does the claim comply with the policy?"),
  "priority": ("4-level priority",
    "Support ticket: \"Our production checkout page returns a 500 error for all customers since 10 minutes ago.\"",
    ["low", "medium", "high", "critical"], "priority", "Rate the priority of this ticket."),
}
RESULTS_EXTRA = {k: decide(ctx, opts, q, ins) for k, (t, ctx, opts, q, ins) in EXTRA.items()}
show(RESULTS_EXTRA, {k: v[0] for k, v in EXTRA.items()}, "non-refund examples")
json.dump(RESULTS_EXTRA, open("/kaggle/working/out/results_extra.json", "w"), indent=1)
print(json.dumps({k: {l: round(x, 3) for l, x in v.items()} for k, v in RESULTS_EXTRA.items()}))
""")

md(r"""
## Verdict

__VERDICT__
""")

md(r"""
## Try it yourself

`decide(context, options, question="decision", instructions="", image=None)` returns the option probabilities.
`refund(text, image=None)` is the refund shortcut. `image` can be a file path, an `http(s)` URL or a PIL
image. Pass `where="end"` to put the image after the text instead of before it.
""")

code(r"""
my_text = ("Order #60001, wireless headphones, $79.00, delivered 5 days ago. Return policy: 30 days, full refund "
           "for items damaged on arrival. Customer message: \"One ear cup is cracked, see the photo.\"")
my_image = IMAGES.get("cracked.jpg")   # or a path / URL / PIL image, or None
p = refund(my_text, my_image)
show({"you": p}, {"you": "your case"}, "your case")
# any other decision:
p2 = decide("The customer asks to change the shipping address after the order shipped.",
            ["allow_change", "deny_change", "escalate"], "address_change", "Decide whether to allow the address change.")
show({"you": p2}, {"you": "address change"}, "your decision")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})


def build(missing: str, verdict: str, out: Path = HERE / "openjev-latest-demo.ipynb") -> Path:
    for c in nb.cells:
        c.source = c.source.replace("__MISSING__", missing.replace('"', '\\"')).replace("__VERDICT__", verdict)
    nbf.validate(nb)
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    import sys
    cfg = __import__("json").loads((HERE / "cases_text.json").read_text())
    print(build(cfg["missing"], cfg.get("verdict")))
