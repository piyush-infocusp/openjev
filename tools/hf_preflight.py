"""Pre-push check of an hf-source kernel (kaggle/prism/push.sh): every pinned revision resolves on Hugging Face and
every bucket checkpoint file exists.

    HF_TOKEN=$(cat <token file>) .venv/bin/python -I tools/hf_preflight.py build/kaggle_prism/hf_manifest.json

The token is read from the env only and never printed. Exit 1 with the list of problems, 0 when all is present.
"""
import json
import os
import sys


def check(manifest, api):
    """Problems (list of str) of `manifest` (tools/registry.py hf-manifest): `api` needs dataset_info(repo, revision=,
    repo_type=) and list_bucket_tree(bucket, prefix=, recursive=)."""
    bad = []
    for d in manifest.get("datasets", []):
        try:
            info = api.dataset_info(d["repo"], revision=d["revision"])
            if getattr(info, "sha", d["revision"]) != d["revision"]:
                bad.append(f"{d['repo']}@{d['revision'][:10]}: resolves to {info.sha[:10]}")
        except Exception as e:
            bad.append(f"{d['repo']}@{d['revision'][:10]}: not found ({type(e).__name__})")
    for b in manifest.get("buckets", []):
        try:
            have = {f.path for f in api.list_bucket_tree(b["bucket"], prefix=b["prefix"], recursive=True)
                    if getattr(f, "type", "file") == "file"}
        except Exception as e:
            bad.append(f"bucket {b['bucket']}/{b['prefix']}: cannot list ({type(e).__name__})")
            continue
        if not b.get("optional") and not have:
            bad.append(f"bucket {b['bucket']}/{b['prefix']}: no files")
        bad += [f"bucket {b['bucket']}: missing {p}" for p in sorted(b.get("sha256") or {}) if p not in have]
    return bad


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN is not set: export HF_TOKEN in your environment (read access to the pinned repos; never print it)")
    import huggingface_hub as hub
    manifest = json.load(open(argv[1]))
    bad = check(manifest, hub.HfApi(token=tok))
    for p in bad:
        print("hf preflight:", p, file=sys.stderr)
    n = len(manifest.get("datasets", [])) + len(manifest.get("buckets", []))
    print(f"hf preflight: {n} pinned inputs " + (f"FAILED ({len(bad)} problems)" if bad else "resolve"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
