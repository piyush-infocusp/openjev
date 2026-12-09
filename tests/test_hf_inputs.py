"""DATA_SOURCE=hf: kaggle/prism/hf_inputs.py lays the Hugging Face inputs out the way entry.py globs them.

The download functions are fakes fed with tests/fixtures/hf_listing.json (the real file lists of the upstream openjev-data-v1,
-v2, -d2-02 repos and the openjev-ckpts bucket, README.md / .gitattributes / eval_only/ / d2_02/ included), so the
layout test is meaningful on CPU without network or token.
"""
import fnmatch
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


H = load("hf_inputs_mod", "kaggle/prism/hf_inputs.py")      # name != hf_inputs: does not autorun
R = load("oj_registry2", "tools/registry.py")
REG = R.load()
RUN = R.resolve(REG, "sft-d2-02")
LISTING = json.loads((ROOT / "tests/fixtures/hf_listing.json").read_text())
UP = REG["datasets"]["d2"]["hf"].split("/")[0]   # owner of the repos hf_listing.json was captured from (the registry's data owner)
BUCKET = f"{UP}/openjev-ckpts"


@pytest.fixture(autouse=True)
def owners(monkeypatch):
    monkeypatch.setenv("KAGGLE_OWNER", "someone")
    monkeypatch.setenv("HF_OWNER", "someone-hf")
    for k in ("OWNER", "KAGGLE_USERNAME", "HF_DATA_OWNER"):
        monkeypatch.delenv(k, raising=False)


class FakeApi:
    """snapshot_download / bucket calls writing dummy files named after the real listing."""

    def __init__(self):
        self.bucket_files = {p: b"x" for p in LISTING[f"bucket:{BUCKET}"]}
        self.calls, self.deleted = [], []

    def snapshot_download(self, repo_id, repo_type, revision, local_dir, ignore_patterns=None, token=None):
        assert repo_type == "dataset" and len(revision) == 40 and token == "tok"
        self.calls.append((repo_id, revision))
        for f in LISTING[repo_id]:
            if any(fnmatch.fnmatch(f, pat) for pat in ignore_patterns or []):
                continue
            p = Path(local_dir) / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        (Path(local_dir) / ".cache/huggingface").mkdir(parents=True, exist_ok=True)

    def list_bucket_tree(self, bucket, prefix=None, recursive=None):
        return [types.SimpleNamespace(type="file", path=p) for p in self.bucket_files if p.startswith(prefix or "")]

    def download_bucket_files(self, bucket, files, raise_on_missing_files=False):
        for f, dst in files:
            Path(dst).write_bytes(self.bucket_files[f.path])

    def batch_bucket_files(self, bucket, add=None, delete=None):
        for src, dst in add or []:
            self.bucket_files[dst] = Path(src).read_bytes()
        for d in delete or []:
            self.bucket_files.pop(d)
            self.deleted.append(d)


def no_sha(manifest):
    """The fake files are dummies: drop the content checks (tested separately)."""
    m = json.loads(json.dumps(manifest))
    for it in m["datasets"] + m["buckets"]:
        it["sha256"] = {}
    return m


@pytest.fixture
def staged(tmp_path, monkeypatch):
    monkeypatch.setattr(glob, "glob", glob.glob)             # restored after the test (the shim replaces it)
    root = tmp_path / "hf_input"
    root.mkdir()
    api = FakeApi()
    m = no_sha(R.hf_manifest(REG, RUN))
    m["resume"] = None                                        # no thread in this test
    H.prepare(m, root=str(root), api=api, token="tok", shim=True)
    return root, api


def entry_patterns():
    """The /kaggle/input need_one patterns of the sft-d2-02 block of entry.py (read from the source)."""
    src = (ROOT / "kaggle/prism/entry.py").read_text()
    block = src[src.index('if PROFILE == "sft-d2-02":'):src.index("SFT_V2_PROBE = []")]
    pats = re.findall(r'need_one\(\s*"(/kaggle/input/[^"]+)"', block)
    assert len(pats) == 3, pats
    return pats


def test_entry_patterns_resolve_under_the_hf_layout(staged):
    for pat in entry_patterns() + ["/kaggle/input/**/banking77.train.jsonl"]:
        hits = glob.glob(pat, recursive=True)
        assert hits, pat
    root = staged[0]
    assert glob.glob("/kaggle/input/**/out/sft_v2/best/heads.pt", recursive=True) == \
        [f"{root}/openjev-ckpts/sft-d2-01/out/sft_v2/best/heads.pt"]


def test_flat_layout_of_the_kaggle_datasets(staged):
    root = staged[0]
    dv2, d202 = root / "openjev-data-v2", root / "openjev-data-d2-02"
    for f in ("decisionbench.heldout.jsonl", "decisionbench.heldout.meta.jsonl", "when2call.test.jsonl",   # sft_v2_final_eval
              "weights.json", "v2_mix.valmix.jsonl"):
        assert (dv2 / f).is_file(), f
    assert not (dv2 / "eval_only").exists() or not any((dv2 / "eval_only").iterdir())
    assert not (dv2 / "d2_02").exists() and not (dv2 / "README.md").exists()      # ignored: d2_02 has its own repo
    for f in ("d2_02_valmix.jsonl", "weights_d2_02.json"):
        assert (d202 / f).is_file(), f
    # --train links *train.jsonl of both dirs: the file names enter the resume config hash, so they must be Kaggle's
    names = sorted(os.path.basename(p) for p in glob.glob(f"{dv2}/*train.jsonl") + glob.glob(f"{d202}/*train.jsonl"))
    kaggle, sec = [], None
    for line in (ROOT / "docs/kaggle_mirror_alt.sha256").read_text().splitlines():
        if line.startswith("## "):
            sec = line[3:]
        elif sec in ("openjev-data-v2", "openjev-data-d2-02") and line.endswith("train.jsonl"):
            kaggle.append(line.split("  ")[1])
    assert names == sorted(kaggle)
    d1 = sorted(os.path.basename(p) for p in glob.glob(f"{root}/openjev-data-v1/*.jsonl"))
    assert len(d1) == 24 and (root / "openjev-data-v1/STATS.md").is_file()


def test_pins_are_commit_shas_and_checkpoint_has_a_sha_table():
    m = R.hf_manifest(REG, RUN)
    assert [d["repo"] for d in m["datasets"]] == [f"{UP}/openjev-data-v2", f"{UP}/openjev-data-v1", f"{UP}/openjev-data-d2-02"]
    assert all(re.fullmatch(r"[0-9a-f]{40}", d["revision"]) for d in m["datasets"])
    ck = m["buckets"][0]
    assert ck["prefix"] == "sft-d2-01/out/sft_v2/best/" and len(ck["sha256"]) == 11 and not ck["optional"]
    assert m["resume"]["prefix"] == "sft-d2-02/" and m["buckets"][1]["optional"]
    assert set(ck["sha256"]) == set(LISTING[f"bucket:{BUCKET}"])


def test_sha_mismatch_and_missing_file_fail(tmp_path):
    m = R.hf_manifest(REG, RUN)                               # real sha256 tables vs dummy content
    with pytest.raises(SystemExit, match="sha256"):
        H.prepare(m, root=str(tmp_path), api=FakeApi(), token="tok", shim=False)
    api = FakeApi()
    del api.bucket_files["sft-d2-01/out/sft_v2/best/heads.pt"]
    with pytest.raises(SystemExit, match="sha256"):
        H.prepare({"datasets": [], "buckets": [no_sha(m)["buckets"][0] | {"sha256": {"sft-d2-01/out/sft_v2/best/heads.pt": "0"}}]},
                  root=str(tmp_path), api=api, token="tok", shim=False)


def test_resume_bucket_prefix_missing_is_a_fresh_start(tmp_path):
    api = FakeApi()
    H.fetch_bucket({"bucket": BUCKET, "prefix": "sft-d2-02/", "optional": True}, str(tmp_path), "tok", api)
    with pytest.raises(SystemExit):
        H.fetch_bucket({"bucket": BUCKET, "prefix": "nope/", "optional": False}, str(tmp_path), "tok", api)


def test_resume_sync_uploads_newest_complete_step_only(tmp_path):
    out = tmp_path / "out"
    sd = out / "sft-d2-02"
    for step in ("step_0000100", "step_0000200"):
        (sd / "resume" / step).mkdir(parents=True)
        (sd / "resume" / step / "state.pt").write_bytes(step.encode())
        (sd / "resume" / step / "meta.json").write_text("{}")
    (sd / "resume" / "step_0000300.tmp").mkdir()
    (sd / "resume" / "step_0000300.tmp" / "state.pt").write_bytes(b"half")
    (sd / "best").mkdir()
    (sd / "best" / "heads.pt").write_bytes(b"h")
    (sd / "DONE.json").write_text("{}")
    (sd / "train_log.jsonl").write_text("{}\n")
    api = FakeApi()
    api.bucket_files = {}
    s = H.ResumeSync(api, BUCKET, "sft-d2-02/", str(out))
    assert s.once() == 5 and s.once() == 0                    # idempotent
    assert sorted(api.bucket_files) == sorted(f"sft-d2-02/out/sft-d2-02/{p}" for p in (
        "resume/step_0000200/state.pt", "resume/step_0000200/meta.json", "best/heads.pt", "DONE.json", "train_log.jsonl"))
    os.rename(sd / "resume/step_0000300.tmp", sd / "resume/step_0000300")      # the writer finishes
    assert s.once() == 1
    assert "sft-d2-02/out/sft-d2-02/resume/step_0000300/state.pt" in api.bucket_files
    assert sorted(api.deleted) == ["sft-d2-02/out/sft-d2-02/resume/step_0000200/meta.json",
                                   "sft-d2-02/out/sft-d2-02/resume/step_0000200/state.pt"]
    # a new session sees it where entry.py restore() looks: <root>/<bucket>/<prefix>out/<stage>/resume/step_*
    root = tmp_path / "root"
    H.fetch_bucket({"bucket": BUCKET, "prefix": "sft-d2-02/", "optional": True}, str(root), "tok", api)
    assert (root / "openjev-ckpts/sft-d2-02/out/sft-d2-02/resume/step_0000300/state.pt").is_file()


@pytest.mark.skipif(not shutil.which("zip"), reason="zip not installed")
def test_build_sh_hf_stages_code_only_and_default_is_untouched(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for f in ("stub.train.jsonl", "stub.val.jsonl", "stub.test.jsonl", "STATS.md"):
        (data / f).write_text("{}\n")

    def stage(out, **extra):
        env = {**os.environ, "PROFILE": "sft-d2-02", "BUILD_OUT": str(out), "DATA_DIR": str(data), "KAGGLE_OWNER": os.environ["KAGGLE_OWNER"],
               "EXTRA_DATASET_SOURCES": "", "DATA_SOURCE": "kaggle", **extra}
        env.pop("EXTRA_KERNEL_SOURCES", None)
        subprocess.run(["bash", "kaggle/prism/build.sh"], cwd=ROOT, env=env, check=True, capture_output=True)

    stage(tmp_path / "k")
    stage(tmp_path / "h", DATA_SOURCE="hf", INIT_FROM_DATASET="x", EXTRA_KERNEL_SOURCES="u/k", EXTRA_DATASET_SOURCES="u/d")
    k = json.loads((tmp_path / "k/train/kernel-metadata.json").read_text())
    h = json.loads((tmp_path / "h/train/kernel-metadata.json").read_text())
    assert len(k["dataset_sources"]) == 3 and k["kernel_sources"] == ["someone/openjev-prism-sft-v2"]
    assert h["dataset_sources"] == ["someone/openjev-prism-data"] and h["kernel_sources"] == []     # code only
    assert sorted(p.name for p in (tmp_path / "h/dataset").iterdir()) == ["dataset-metadata.json", "openjev_src.zip"]
    assert not (tmp_path / "h/eda").exists() and (tmp_path / "k/eda").exists()
    # the head of the hf entry.py parses (registry.baked) and carries the manifest; the body is the default body
    e_h, e_k = (tmp_path / "h/train/entry.py").read_text(), (tmp_path / "k/train/entry.py").read_text()
    b_h, b_k = R.baked(e_h), R.baked(e_k)
    assert json.loads(b_h["HF_MANIFEST"]) == R.hf_manifest(REG, RUN)
    assert b_h["HF_INPUTS_PY"] == (ROOT / "kaggle/prism/hf_inputs.py").read_text()
    assert b_h["body"] == b_k["body"] and b_h["TRAIN_PRISM_PY"] == b_k["TRAIN_PRISM_PY"] and b_h["env"] == b_k["env"]
    assert "HF_MANIFEST" not in b_k and not R.compare(tmp_path / "h/train", tmp_path / "h/train")
    # the exec'd prelude is the real module: it autoruns only under the name hf_inputs
    assert "__name__': 'hf_inputs'" in e_h and "KGAT_" not in e_h and not re.search(r"hf_[A-Za-z0-9]{30,}", e_h)


def test_hf_build_needs_a_profile():
    r = subprocess.run(["bash", "kaggle/prism/build.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "DATA_SOURCE": "hf", "PROFILE": "", "BUILD_OUT": "/tmp/oj-nope"})
    assert r.returncode != 0 and "needs PROFILE" in r.stderr


def test_missing_token_stops_the_kernel_without_a_kaggle_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN is missing.*NOT fall back to Kaggle"):
        H.prepare(R.hf_manifest(REG, RUN), root=str(tmp_path), api=FakeApi(), shim=False)
    assert not any(tmp_path.iterdir())                       # nothing downloaded before the stop


def test_data_source_defaults_to_hf():
    r = subprocess.run(["bash", "kaggle/prism/build.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PROFILE": "", "BUILD_OUT": "/tmp/oj-nope", "DATA_SOURCE": ""})
    assert "needs PROFILE" in r.stderr                       # hf is the default (empty = unset): the hf branch ran
    P = load("hf_preflight_mod", "tools/hf_preflight.py")
    m = R.hf_manifest(REG, RUN)

    class Api:
        def dataset_info(self, repo, revision):
            if revision.startswith("0"):
                raise KeyError(revision)
            return types.SimpleNamespace(sha=revision)

        def list_bucket_tree(self, bucket, prefix, recursive):
            return [types.SimpleNamespace(type="file", path=p) for p in LISTING[f"bucket:{BUCKET}"] if p.startswith(prefix)]

    assert P.check(m, Api()) == []
    gone = json.loads(json.dumps(m))
    gone["datasets"][0]["revision"] = "0" * 40
    gone["buckets"][0]["sha256"]["sft-d2-01/out/sft_v2/best/nope.pt"] = "0"
    bad = P.check(gone, Api())
    assert len(bad) == 2 and "not found" in bad[0] and "nope.pt" in bad[1]
