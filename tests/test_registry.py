"""Run registry (runs/registry.yaml, tools/registry.py) and its contract with kaggle/prism/{entry.py,build.sh}.

Fast checks run always (build.sh on a tiny stub data dir). The byte-for-byte regeneration of the staged dirs that were
really pushed is opt-in, because it copies ~0.8 GB per run:
    OJ_REFERENCE_ROOT=/path/to/main/checkout .venv/bin/python -m pytest -q tests/test_registry.py
"""
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("oj_registry", ROOT / "tools" / "registry.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
REG = R.load()
RUNS = REG["runs"]
BUILDABLE = [r for r in RUNS if r.get("profile")]
ID_RE = re.compile(r"^(sft|rl|probe)-d(\d+)-(\d{2})$")
OWN, HFO = "forker", "forker-hf"   # the owners every test runs as; nothing here depends on who ran the registry's history
REG_OWNER = RUNS[0]["kernel"].split("/")[0]   # literal Kaggle owner recorded in the registry's history entries


def own(ref):
    """A registry reference ("<recorded owner>/<slug>" or "{owner}/..") as build.sh stages it for OWN."""
    return ref.replace("{owner}", OWN).replace("{kaggle_owner}", OWN).replace(REG_OWNER + "/", OWN + "/")


@pytest.fixture(autouse=True)
def owners(monkeypatch):
    monkeypatch.setenv("KAGGLE_OWNER", OWN)
    monkeypatch.setenv("HF_OWNER", HFO)
    for k in ("OWNER", "KAGGLE_USERNAME", "HF_DATA_OWNER"):
        monkeypatch.delenv(k, raising=False)


def entry_literal(name):
    for n in ast.parse((ROOT / "kaggle/prism/entry.py").read_text()).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name:
            return ast.literal_eval(n.value)
    raise AssertionError(f"{name} not found in entry.py")


STAGES = entry_literal("STAGES")
ALIASES = entry_literal("PROFILE_ALIASES")


def test_ids_unique_and_well_formed():
    ids = [r["id"] for r in RUNS]
    assert len(ids) == len(set(ids))
    for r in RUNS:
        m = ID_RE.match(r["id"])
        assert m, r["id"]
        assert m.group(1) == r["stage"] and f"d{m.group(2)}" == r["data"], r["id"]


def test_names_unique_across_ids_and_aliases():
    names = [n for r in RUNS for n in {x.lower() for x in [r["id"], *r.get("aliases", [])]}]
    dup = {n for n in names if names.count(n) > 1}
    assert not dup, dup


def test_aliases_resolve():
    for r in RUNS:
        for n in [r["id"], *r.get("aliases", [])]:
            assert R.resolve(REG, n)["id"] == r["id"]
    with pytest.raises(SystemExit):
        R.resolve(REG, "no-such-run")


def test_parents_exist_and_lineage_is_acyclic():
    by = R.runs_by_id(REG)
    for r in RUNS:
        if r.get("parent") is not None:
            assert r["parent"] in by, (r["id"], r["parent"])
        chain = R.lineage(REG, r)
        assert len(chain) == len(set(chain)), chain


def test_data_and_eval_sets_are_defined():
    for r in RUNS:
        assert r["data"] in REG["datasets"], r["id"]
        assert r["status"] in ("planned", "staged", "running", "complete", "failed", "unknown")
        for e in r.get("evals") or []:
            assert e["set"] in REG["eval_sets"], (r["id"], e)


def test_entry_profiles_match_registry():
    """Every buildable run is an entry.py profile named after its id; its output dir is the registry out_dir; every
    legacy profile name resolves (entry.py PROFILE_ALIASES) to the same run as in the registry."""
    for r in BUILDABLE:
        assert r["profile"] == r["id"] and r["id"] in STAGES, r["id"]
        assert r["out_dir"] == "out/" + STAGES[r["id"]][-1][0], r["id"]
        if r.get("legacy_profile"):
            assert ALIASES.get(r["legacy_profile"], r["legacy_profile"]) in (r["id"], "sft-d1-01"), r["id"]
    for legacy, rid in ALIASES.items():
        assert R.resolve(REG, legacy)["id"] == rid, legacy
        assert rid in STAGES
    # the output dirs the live / staged Kaggle runs read and write must never change
    assert STAGES["sft-d1-03"][0][0] == "sft2" and STAGES["sft-d1-04"][0][0] == "sft3"
    assert STAGES["sft-d2-01"][0][0] == "sft_v2" and STAGES["rl-d2-01"][0][0] == "rl_graded"


@pytest.fixture(scope="module")
def stub_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    for f in ("stub.train.jsonl", "stub.val.jsonl", "stub.test.jsonl", "STATS.md"):
        (d / f).write_text("{}\n")
    return d


def stage(tmp, data, profile, extra=None):
    env = {**os.environ, "PROFILE": profile, "BUILD_OUT": str(tmp), "DATA_DIR": str(data), "KAGGLE_OWNER": OWN,
           "DATA_SOURCE": "kaggle"}   # hf is the default; these runs have no hf_inputs
    env.pop("EXTRA_DATASET_SOURCES", None)
    env.pop("EXTRA_KERNEL_SOURCES", None)
    env.update(extra or {})
    subprocess.run(["bash", "kaggle/prism/build.sh"], cwd=ROOT, env=env, check=True, capture_output=True)
    meta = json.loads((tmp / "train" / "kernel-metadata.json").read_text())
    return meta, R.baked((tmp / "train" / "entry.py").read_text())


@pytest.mark.skipif(not shutil.which("zip"), reason="zip not installed")
@pytest.mark.parametrize("run", BUILDABLE, ids=[r["id"] for r in BUILDABLE])
def test_build_sh_stages_every_run(run, stub_data, tmp_path):
    env = {k: own(str(v)) for k, v in (run.get("build_env") or {}).items()}
    meta, baked = stage(tmp_path / "id", stub_data, run["id"], env)
    assert meta["id"] == own(run["kernel"]), (meta["id"], run["kernel"])
    assert baked["env"]["PROFILE"] == run["id"]
    assert baked["env"]["DDP"] == "1"
    for ds in REG["datasets"][run["data"]]["kaggle"]:
        assert own(ds) in meta["dataset_sources"], (run["id"], ds)
    parent = R.runs_by_id(REG).get(run.get("parent"))
    ck = (parent or {}).get("checkpoints", {})
    # the parent checkpoint is attached: as a checkpoint dataset or as the parent kernel's output
    if parent and run["stage"] != "probe":
        attached = set(meta["dataset_sources"]) | set(meta["kernel_sources"])
        assert own(ck.get("kaggle_dataset") or "") in attached or own(parent["kernel"]) in attached, (run["id"], attached)


@pytest.mark.skipif(not shutil.which("zip"), reason="zip not installed")
def test_build_sh_owner_and_init_dataset(stub_data, tmp_path):
    """OWNER= rewrites every owner; INIT_FROM_DATASET= swaps the sft-d2-01 kernel output for a dataset; the default is unchanged."""
    dflt, _ = stage(tmp_path / "d", stub_data, "sft-d2-02", {"EXTRA_DATASET_SOURCES": ""})
    assert dflt["kernel_sources"] == [f"{OWN}/openjev-prism-sft-v2"] and dflt["id"] == f"{OWN}/openjev-sft-d2-02"
    env = {"KAGGLE_OWNER": "", "OWNER": "someone", "INIT_FROM_DATASET": "openjev-sft-d2-01-ckpt"}
    alt, _ = stage(tmp_path / "a", stub_data, "sft-d2-02", env)
    assert alt["id"] == "someone/openjev-sft-d2-02" and alt["kernel_sources"] == []
    assert alt["dataset_sources"] == [f"someone/{d}" for d in ("openjev-prism-data", "openjev-data-v2", "openjev-data-d2-02",
                                                               "openjev-sft-d2-01-ckpt")]


@pytest.mark.skipif(not shutil.which("zip"), reason="zip not installed")
@pytest.mark.parametrize("legacy", sorted(ALIASES))
def test_build_sh_legacy_profile_names(legacy, stub_data, tmp_path):
    """PROFILE=<old name> stages exactly what PROFILE=<run id> stages (same kernel, sources, baked env)."""
    run = R.runs_by_id(REG)[ALIASES[legacy]]
    env = {k: own(str(v)) for k, v in (run.get("build_env") or {}).items()}
    assert stage(tmp_path / "legacy", stub_data, legacy, env) == stage(tmp_path / "id", stub_data, run["id"], env)


def test_record_roundtrip(tmp_path, monkeypatch):
    p = tmp_path / "registry.yaml"
    shutil.copy(R.REG, p)
    monkeypatch.setattr(R, "REG", p)
    R.main(["record", "rl_graded", "--status", "running", "--eval", "set=valmix_d2,acc=0.8,step=100"])
    new = R.load(p)
    r = R.resolve(new, "rl-d2-01")
    assert r["status"] == "running" and r["evals"][-1] == {"set": "valmix_d2", "acc": 0.8, "step": 100}
    assert [x for x in new["runs"] if x["id"] != "rl-d2-01"] == [x for x in RUNS if x["id"] != "rl-d2-01"]
    assert p.read_text().startswith("# OpenJev run registry")


REF = os.environ.get("OJ_REFERENCE_ROOT")
STAGED = [r for r in RUNS if r.get("staged_dir") and r.get("code_commit")]


@pytest.mark.skipif(not REF, reason="set OJ_REFERENCE_ROOT to a checkout with the staged build dirs (copies ~0.8 GB per run)")
@pytest.mark.parametrize("run", STAGED, ids=[r["id"] for r in STAGED])
def test_recorded_build_regenerates_byte_for_byte(run, tmp_path):
    ref = Path(REF) / run["staged_dir"]
    if not ref.exists():
        pytest.skip(f"{ref} missing")
    out = R.build(run, tmp_path / "regen", "recorded", run.get("staged_session"))
    assert R.compare(out, ref) == []


def test_data_source_default_is_hf_and_recorded_runs_keep_theirs(monkeypatch):
    monkeypatch.delenv("DATA_SOURCE", raising=False)
    planned = {"id": "x", "status": "planned"}
    assert R.data_source(planned, legacy=False) == "hf"
    for st in ("complete", "running"):
        assert R.data_source({"id": "x", "status": st}, legacy=False) == "kaggle"
    assert R.data_source(planned, legacy=True) == "kaggle"                 # --commit recorded: old build.sh, old source
    assert R.data_source({"id": "x", "status": "complete", "data_source": "hf"}, legacy=False) == "hf"
    monkeypatch.setenv("DATA_SOURCE", "kaggle")
    assert R.data_source(planned, legacy=False) == "kaggle"
    assert R.build_env(R.resolve(REG, "sft-d2-01"), Path("/x"), None, legacy=True)["DATA_SOURCE"] == "kaggle"
    assert R.data_source(R.resolve(REG, "sft-d2-02"), legacy=True) == "kaggle"


def test_collect_and_upload_artifacts(tmp_path):
    out = tmp_path / "kout"
    sd = out / "out" / "sft-x"
    for step in ("step_0000100", "step_0000200"):
        (sd / "resume" / step).mkdir(parents=True)
        (sd / "resume" / step / "state.pt").write_bytes(step.encode())
    (sd / "resume" / "step_0000300.tmp").mkdir()
    (sd / "best").mkdir()
    (sd / "best" / "heads.pt").write_bytes(b"h")
    (sd / "last").mkdir()
    (sd / "last" / "heads.pt").write_bytes(b"l")
    (sd / "evals" / "step_0000100").mkdir(parents=True)
    (sd / "evals" / "step_0000100" / "heads.pt").write_bytes(b"e")
    (sd / "DONE.json").write_text("{}")
    (sd / "train_log.jsonl").write_text("{}\n")
    (out / "out" / "eval_v2").mkdir()
    (out / "out" / "eval_v2" / "scores.json").write_text("{}")
    (out / "k.log").write_text("log")
    col = R.collect_artifacts(out)
    assert sorted(col["files"]) == sorted([
        "out/sft-x/best/heads.pt", "out/sft-x/resume/step_0000200/state.pt", "out/sft-x/DONE.json",
        "out/sft-x/last/heads.pt", "out/sft-x/evals/step_0000100/heads.pt",
        "out/sft-x/train_log.jsonl", "out/eval_v2/scores.json", "logs/k.log"])

    class Api:
        def __init__(self):
            self.added, self.branches, self.folders = [], [], []

        def batch_bucket_files(self, bucket, add=None, delete=None):
            self.added += [(bucket, d) for _, d in add]

        def create_branch(self, repo, branch, exist_ok):
            self.branches.append((repo, branch))

        def upload_folder(self, repo_id, folder_path, revision, commit_message):
            self.folders.append((repo_id, folder_path, revision))
            return types.SimpleNamespace(oid="a" * 40)

    reg = {"runs": [{"id": "sft-x", "status": "running", "checkpoints": {}}]}
    run = reg["runs"][0]
    R.upload_artifacts(reg, run, out, None, dry=True)
    assert "hf_commit" not in run["checkpoints"]
    api = Api()
    R.upload_artifacts(reg, run, out, api, dry=False)            # default: private bucket only, no public model branch
    assert api.added and api.branches == [] and api.folders == [] and "hf" not in run["checkpoints"]
    api = Api()
    R.upload_artifacts(reg, run, out, api, dry=False, model_repo=True)
    assert (f"{HFO}/openjev-ckpts", "sft-x/out/sft-x/best/heads.pt") in api.added
    assert api.branches == [(f"{HFO}/openjev-gemma4-e2b-prism", "sft-x")] and api.folders[0][2] == "sft-x"
    ck = run["checkpoints"]
    assert ck["hf_commit"] == "a" * 40 and ck["hf_bucket"]["prefix"] == "sft-x/out/sft-x/best/"
    assert ck["hf_bucket"]["sha256"]["heads.pt"] == R.sha(sd / "best" / "heads.pt")
    assert len(ck["hf_artifacts"]["files_sha256"]) == 8


def test_scrub_copy_keeps_the_download(tmp_path):
    src = tmp_path / "dl"
    (src / "out" / "s" / "best").mkdir(parents=True)
    cfg = src / "out" / "s" / "best" / "prism_config.json"
    cfg.write_text('{"val": "/kaggle/input/datasets/acct-x/d.jsonl"}')
    (src / "out" / "s" / "best" / "w.safetensors").write_bytes(b"acct-x")      # binary files are never edited
    done = R.scrub_copy(src, tmp_path / "up", {"acct-x": "<contributor-account>"})
    assert done == ["out/s/best/prism_config.json"]
    assert "acct-x" in cfg.read_text()                                           # raw download unchanged
    assert (tmp_path / "up/out/s/best/prism_config.json").read_text() == '{"val": "/kaggle/input/datasets/<contributor-account>/d.jsonl"}'


def test_save_run_key_keeps_comments(tmp_path):
    f = tmp_path / "reg.yaml"
    f.write_text("# head\nruns:\n- id: a\n  status: complete   # keep me\n  checkpoints: {best: x}\n  notes: n   # and me\n"
                 "- id: b\n  checkpoints:\n    old: 1\n    deep:\n      k: v\n  evals: []\n")
    R.save_run_key("b", "checkpoints", {"new": 2}, f)
    R.save_run_key("a", "checkpoints", {"hf_bucket": {"sha256": {"x.pt": "ab"}}}, f)
    txt = f.read_text()
    assert "# keep me" in txt and "# and me" in txt and "old: 1" not in txt
    d = yaml.safe_load(txt)["runs"]
    assert d[0]["checkpoints"] == {"hf_bucket": {"sha256": {"x.pt": "ab"}}} and d[0]["notes"] == "n"
    assert d[1] == {"id": "b", "checkpoints": {"new": 2}, "evals": []}


def test_push_sh_checks_hf_pins_before_pushing():
    src = (ROOT / "kaggle/prism/push.sh").read_text()
    assert src.index("hf_preflight.py") < src.index("datasets version") and "python -I" in src
    assert "HF_TOKEN_FILE" not in src and ".hf-buddha" not in src and "cat " not in src and "echo \"$HF_TOKEN" not in src


def test_owner_placeholders_and_literals(monkeypatch):
    """expand() fills {hf_owner} / {kaggle_owner} / {hf_data_owner}, leaves literal history values alone, and stops with a
    clear message when a stage needs an owner that is not set."""
    reg = {"defaults": {"hf_data_owner": "upstream"},
           "x": ["{hf_owner}/a", "{kaggle_owner}/b", "{hf_data_owner}/c", "literal/d"]}
    assert R.expand(reg)["x"] == [f"{HFO}/a", f"{OWN}/b", "upstream/c", "literal/d"]
    monkeypatch.setenv("HF_DATA_OWNER", "mine")
    assert R.expand(reg)["x"][2] == "mine/c"
    for k in ("HF_OWNER", "KAGGLE_OWNER"):
        monkeypatch.delenv(k)
    assert R.expand(reg)["x"][:2] == ["{hf_owner}/a", "{kaggle_owner}/b"]
    with pytest.raises(SystemExit, match="set HF_OWNER=<your HF user>"):
        R.hf_owner()
    with pytest.raises(SystemExit, match="set KAGGLE_OWNER=<your Kaggle user>"):
        R.kaggle_owner()
    assert R.hf_data_owner() == "mine" and R.load()["defaults"]["hf_data_owner"]
