"""Hugging Face inputs of a Kaggle kernel (DATA_SOURCE=hf).

kaggle/prism/build.sh bakes this file into the staged entry.py (HF_INPUTS_PY) together with a manifest (HF_MANIFEST,
`tools/registry.py hf-manifest <run>`: pinned dataset commit shas and bucket sha256 tables) and execs it before the
body of entry.py. Nothing in entry.py changes: this file downloads every input into the layout the body already
globs (/kaggle/input/<slug>/..., flat like the Kaggle datasets, checkpoints at .../out/<run dir>/best/heads.pt), and,
when /kaggle/input cannot be written, makes glob.glob also search the writable root for /kaggle/input/... patterns.

Secret: the HF token is the Kaggle secret HF_TOKEN (kaggle_secrets), else the env var HF_TOKEN. It is passed as an
argument only (never exported, printed or written). Reading needs access to the private psar repos and the bucket;
the resume sync below writes to the bucket, so the token needs write access to that one bucket.

Manifest (JSON):
  datasets: [{repo, revision (commit sha), dest, map {prefix: new prefix}, ignore [patterns], sha256 {path: hex}}]
  buckets:  [{bucket, prefix, sha256 {bucket path: hex} (all must exist and match), optional}]
  resume:   {bucket, prefix, interval} | null    # periodic upload of out/<stage>/{resume,best,DONE.json,logs}
"""
import fnmatch
import glob
import hashlib
import json
import os
import re
import sys
import threading
import time
import types

KAGGLE_INPUT = "/kaggle/input"
HUB_PIN = "huggingface_hub>=1.32,<2"        # HfApi.create_bucket / batch_bucket_files / download_bucket_files
OUT_DIR = "/kaggle/working/out"


def get_token():
    """Kaggle secret HF_TOKEN, else env HF_TOKEN; stops the kernel at once when neither is set. Never printed."""
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("STOP: the Kaggle secret HF_TOKEN is missing (or empty) and env HF_TOKEN is not set. This kernel takes "
                         "all its training inputs from Hugging Face and does NOT fall back to Kaggle inputs. Add a secret named "
                         "HF_TOKEN (notebook Add-ons > Secrets, read access to the private psar repos and read/write to the "
                         "bucket psar/openjev-ckpts), attach it to this kernel, then run it again.")
    return tok


def pick_root():
    """/kaggle/input when it is writable, else a writable dir outside /kaggle/working (kept out of the kernel output)."""
    if os.access(KAGGLE_INPUT, os.W_OK):
        return KAGGLE_INPUT
    for d in ("/kaggle/hf_input", "/tmp/hf_input"):
        try:
            os.makedirs(d, exist_ok=True)
            return d
        except OSError:
            continue
    raise SystemExit("no writable directory for the Hugging Face inputs")


def real_api(token):
    """The four hub calls this file uses (pip-installs a huggingface_hub with the bucket API first when needed)."""
    import importlib.metadata
    import subprocess
    try:
        ver = tuple(int(x) for x in importlib.metadata.version("huggingface_hub").split(".")[:2])
    except Exception:
        ver = (0, 0)
    if ver < (1, 32):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", HUB_PIN])
        for m in [m for m in sys.modules if m == "huggingface_hub" or m.startswith("huggingface_hub.")]:
            del sys.modules[m]
    import huggingface_hub as hub
    api = hub.HfApi(token=token)
    return types.SimpleNamespace(snapshot_download=hub.snapshot_download, list_bucket_tree=api.list_bucket_tree,
                                 download_bucket_files=api.download_bucket_files,
                                 batch_bucket_files=api.batch_bucket_files)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_sha(base, table, what):
    bad = [p for p, want in table.items() if not os.path.isfile(f"{base}/{p}") or sha256_of(f"{base}/{p}") != want]
    if bad:
        raise SystemExit(f"{what}: sha256 mismatch or missing file: {bad[:5]}")


def fetch_dataset(item, root, token, api):
    dest = f"{root}/{item['dest']}"
    api.snapshot_download(repo_id=item["repo"], repo_type="dataset", revision=item["revision"], local_dir=dest,
                          ignore_patterns=item.get("ignore") or None, token=token)
    for src, new in sorted((item.get("map") or {}).items()):     # e.g. eval_only/ -> the flat Kaggle layout
        for p in glob.glob(f"{dest}/{src}**", recursive=True):
            if os.path.isfile(p):
                to = f"{dest}/{new}{os.path.relpath(p, f'{dest}/{src}')}"
                os.makedirs(os.path.dirname(to), exist_ok=True)
                os.replace(p, to)
    check_sha(dest, item.get("sha256") or {}, item["repo"])
    print(f"=== hf: {item['repo']}@{item['revision'][:10]} -> {dest}", flush=True)


def fetch_bucket(item, root, token, api):
    bucket, prefix = item["bucket"], item["prefix"]
    base = f"{root}/{bucket.split('/')[-1]}"
    files = [f for f in api.list_bucket_tree(bucket, prefix=prefix, recursive=True) if getattr(f, "type", "file") == "file"]
    if not files:
        if item.get("optional"):
            print(f"=== hf: bucket {bucket}/{prefix}: nothing yet (fresh start)", flush=True)
            return
        raise SystemExit(f"bucket {bucket}: no files under {prefix}")
    for f in files:
        os.makedirs(os.path.dirname(f"{base}/{f.path}"), exist_ok=True)
    api.download_bucket_files(bucket, [(f, f"{base}/{f.path}") for f in files], raise_on_missing_files=True)
    check_sha(base, item.get("sha256") or {}, f"bucket {bucket}")
    print(f"=== hf: bucket {bucket}/{prefix} ({len(files)} files) -> {base}/{prefix}", flush=True)


def install_glob_shim(root):
    """The body globs /kaggle/input/...; when the files live in another root, search that too."""
    real = glob.glob

    def shimmed(pathname, *a, **k):
        out = real(pathname, *a, **k)
        if isinstance(pathname, str) and pathname.startswith(KAGGLE_INPUT + "/"):
            out = out + real(root + pathname[len(KAGGLE_INPUT):], *a, **k)
        return out

    glob.glob = shimmed


class ResumeSync:
    """Uploads, per stage dir of /kaggle/working/out: the newest finished resume/step_NNNNNNN dir (written as .tmp and
    renamed, so a match of step_\\d+ is complete), best/, DONE.json and the *.jsonl logs, to
    <bucket>/<prefix>out/<stage>/...; older resume steps are deleted there. A new session finds them through
    fetch_bucket of the same prefix (entry.py restore() globs out/<stage>)."""

    def __init__(self, api, bucket, prefix, out_dir=OUT_DIR):
        self.api, self.bucket, self.prefix, self.out_dir = api, bucket, prefix, out_dir
        self.sent = {}                       # bucket path -> (size, mtime ns)

    def wanted(self):
        """bucket path -> local path of what should be in the bucket now."""
        want = {}
        if not os.path.isdir(self.out_dir):
            return want
        for stage in sorted(os.listdir(self.out_dir)):
            sd = f"{self.out_dir}/{stage}"
            if not os.path.isdir(sd):
                continue
            paths = [p for p in glob.glob(f"{sd}/*.jsonl") + glob.glob(f"{sd}/DONE.json")]
            paths += [p for p in glob.glob(f"{sd}/best/**", recursive=True) if os.path.isfile(p)]
            steps = sorted(d for d in os.listdir(f"{sd}/resume") if re.fullmatch(r"step_\d+", d)) \
                if os.path.isdir(f"{sd}/resume") else []
            if steps:
                paths += [p for p in glob.glob(f"{sd}/resume/{steps[-1]}/**", recursive=True) if os.path.isfile(p)]
            for p in paths:
                want[f"{self.prefix}out/{stage}/{os.path.relpath(p, sd)}"] = p
        return want

    def once(self):
        want, add = self.wanted(), []
        for dest, p in want.items():
            try:
                st = os.stat(p)
            except OSError:
                continue
            if self.sent.get(dest) != (st.st_size, st.st_mtime_ns):
                add.append((p, dest, (st.st_size, st.st_mtime_ns)))
        stale = [d for d in self.sent if "/resume/" in d and d not in want]
        if add:
            self.api.batch_bucket_files(self.bucket, add=[(p, d) for p, d, _ in add])
            self.sent.update({d: k for _, d, k in add})
        if stale and add:                    # only after the newer step is safely uploaded
            self.api.batch_bucket_files(self.bucket, delete=stale)
            for d in stale:
                del self.sent[d]
        return len(add)

    def safe_once(self):
        try:
            n = self.once()
            if n:
                print(f"=== hf: resume sync: {n} files -> {self.bucket}/{self.prefix}", flush=True)
        except Exception as e:               # never stop the training for a failed upload
            print(f"=== hf: resume sync failed ({type(e).__name__}: {str(e)[:200]}); will retry", flush=True)

    def start(self, interval):
        import atexit

        def loop():
            while True:
                time.sleep(interval)
                self.safe_once()

        threading.Thread(target=loop, daemon=True).start()
        atexit.register(self.safe_once)


def prepare(manifest, root=None, api=None, token=None, shim=None):
    """Download everything of `manifest`; returns the root. `api`/`token`/`root` are injectable for tests."""
    token = token or get_token()
    root = root or pick_root()
    api = api or real_api(token)
    for item in manifest.get("datasets", []):
        fetch_dataset(item, root, token, api)
    for item in manifest.get("buckets", []):
        fetch_bucket(item, root, token, api)
    if (shim is None and root != KAGGLE_INPUT) or shim:
        install_glob_shim(root)
    res = manifest.get("resume")
    if res:
        ResumeSync(api, res["bucket"], res["prefix"]).start(res.get("interval", 120))
    return root


if __name__ == "hf_inputs" and "HF_MANIFEST" in globals():   # exec'd by the baked entry.py (build.sh DATA_SOURCE=hf)
    prepare(json.loads(HF_MANIFEST))
