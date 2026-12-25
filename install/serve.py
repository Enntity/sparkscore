# SPDX-License-Identifier: Apache-2.0
"""The SparkScore container entry point: one decision server on
0.0.0.0:8015 (zero Python proxy hop), configured from install/checkpoints.json.

    serve.py [--checkpoint d3-ultra-nvfp4] [--model /model] [--pack-dir /packs]
             [--precision w4a4|w4a8|mixed] [--packs N] [--knowledge-dir /knowledge]
             [--store-gb G [--store-disk-gb D [--store-dir /store]]]
    serve.py --print       show the pack and server command lines, then exit

When --model points to a Hugging Face NVFP4 checkpoint directory (containing
config.json), serve.py packs it once into a 256B-aligned Glitter `.glit` bundle
under --pack-dir/<checkpoint>-<precision>/ (persisted across container restarts
by ./start.sh). Both D3 and Nemotron are served natively by `glitter serve-sparkscore`
with zero Python proxy hop. Subsequent starts skip packing. When --model already contains
sparkle.json, it is served directly without packing.

Environment variables (forwarded by ./start.sh):
  SPARKSCORE_API_KEY       Bearer token required on all routes except /health
  SPARKSCORE_PRECISION     D3 w4a4 or w4a8, Nemotron w4a4 or mixed
  SPARKSCORE_LAYOUT        Nemotron accuracy or throughput
  SPARKSCORE_PACKS         knowledge packs held in UMA RAM (0 turns packs off)
  SPARKSCORE_KNOWLEDGE_DIR directory of *.md / *.txt knowledge documents
  SPARKSCORE_STORE_GB      UMA RAM budget (GiB) for the knowledge/image pack store
  SPARKSCORE_STORE_DISK_GB NVMe spillover budget (GiB) in --store-dir (needs --store-gb)
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRECISIONS = ("w4a4", "w4a8")


def resolve_pack_dir(args, precision):
    if os.path.isfile(os.path.join(args.model, "sparkle.json")):
        return args.model
    return os.path.join(args.pack_dir, f"{args.checkpoint}-{precision}")


def commands(args):
    with open(os.path.join(HERE, "checkpoints.json")) as f:
        ck = json.load(f)["checkpoints"][args.checkpoint]
    serve = ck["serve"]
    precision = args.precision or serve.get("default_precision", "w4a4")
    if args.checkpoint == "nemotron-decision-8b-nvfp4":
        layout = os.getenv("SPARKSCORE_LAYOUT") or serve["default_layout"]
        if not args.precision and layout == "throughput":
            precision = serve["throughput_precision"]
        if precision not in ("mixed", "w4a4") or args.store_gb or args.store_disk_gb or args.packs not in (None, 0, 1):
            raise ValueError("Nemotron takes mixed or w4a4, PACKS=0 or 1 and no disk store")
        if layout not in ("accuracy", "throughput"):
            raise ValueError("SPARKSCORE_LAYOUT must be accuracy or throughput")
        path = resolve_pack_dir(args, precision)
        if path == args.model and args.precision:
            with open(os.path.join(path, "sparkle.json")) as f:
                declared = json.load(f).get("precision", "mixed")
            if declared != precision:
                raise ValueError(f"requested {precision}, prepacked model uses {declared}")
        pack = None if path == args.model else [
            sys.executable, os.path.join(HERE, "pack_nemotron.py"), "--model-dir", args.model, "--out-dir", path]
        if pack and precision == "w4a4":
            pack.append("--all-fp4")
        command = [
            "glitter",
            "serve-sparkscore",
            "--model",
            path,
            "--host",
            "0.0.0.0",
            "--port",
            str(args.port),
            "--model-id",
            "sparkscore-nemotron",
            "--layout",
            layout,
        ]
        if args.packs is not None:
            command += ["--packs", str(args.packs)]
        if args.knowledge_dir and os.path.isdir(args.knowledge_dir):
            command += ["--knowledge-dir", args.knowledge_dir]
        return {}, pack, command
    if precision not in PRECISIONS:
        raise ValueError(f"unsupported precision {precision!r}")

    env = dict(serve.get("glitter_env", {}))
    pack_dir = resolve_pack_dir(args, precision)
    pack_cmd = None
    if pack_dir != args.model:
        packer = os.path.join(HERE, "pack_sparkscore.py")
        pack_flags = shlex.split(serve["pack_flags"][precision])
        pack_cmd = [sys.executable, packer, "--model-dir", args.model, "--out-dir", pack_dir, *pack_flags]

    flags = shlex.split(serve["glitter_flags"])
    if args.packs is not None:
        if "--packs" in flags:
            i = flags.index("--packs")
            del flags[i : i + 2]
        flags += ["--packs", str(args.packs)]

    if args.store_gb > 0:
        flags += ["--store-gb", f"{args.store_gb:g}"]
        if args.store_disk_gb > 0:
            flags += ["--store-dir", args.store_dir, "--store-disk-gb", f"{args.store_disk_gb:g}"]

    glitter_cmd = [
        "glitter",
        "serve-sparkscore",
        "--model",
        pack_dir,
        "--host",
        "0.0.0.0",
        "--port",
        str(args.port),
        "--precision",
        precision,
        *flags,
    ]
    if args.knowledge_dir and os.path.isdir(args.knowledge_dir):
        glitter_cmd += ["--knowledge-dir", args.knowledge_dir]
    return env, pack_cmd, glitter_cmd


def ensure_packed(pack_cmd, pack_dir):
    if pack_cmd is None:
        return True
    stamp = os.path.join(pack_dir, ".packed")
    manifest = os.path.join(pack_dir, "sparkle.json")
    if os.path.isfile(stamp) and os.path.isfile(manifest):
        return True
    os.makedirs(pack_dir, exist_ok=True)
    print("pack:", shlex.join(pack_cmd), flush=True)
    rc = subprocess.call(pack_cmd)
    if rc != 0:
        return False
    with open(stamp, "w") as f:
        f.write("ok\n")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.environ.get("SPARKSCORE_CHECKPOINT", "d3-ultra-nvfp4"))
    ap.add_argument("--model", default="/model", help="converted checkpoint directory or pre-packed Glitter bundle")
    ap.add_argument("--pack-dir", default=os.environ.get("SPARKSCORE_PACK_DIR", "/packs"),
                    help="writable cache directory for packed Glitter .glit bundles")
    ap.add_argument("--port", type=int, default=8015)
    ap.add_argument("--precision", choices=(*PRECISIONS, "mixed"), default=os.environ.get("SPARKSCORE_PRECISION") or None)
    ap.add_argument(
        "--packs",
        type=int,
        default=int(os.environ["SPARKSCORE_PACKS"]) if os.environ.get("SPARKSCORE_PACKS") else None,
        help="knowledge packs held in UMA RAM (replaces checkpoints.json's --packs; 0: off)",
    )
    ap.add_argument("--knowledge-dir", default=os.environ.get("SPARKSCORE_KNOWLEDGE_DIR", "/knowledge"))
    ap.add_argument(
        "--store-gb",
        type=float,
        default=float(os.environ.get("SPARKSCORE_STORE_GB") or 0),
        help="UMA RAM budget for the pack store, GiB (0: default count-capped mode)",
    )
    ap.add_argument(
        "--store-disk-gb",
        type=float,
        default=float(os.environ.get("SPARKSCORE_STORE_DISK_GB") or 0),
        help="NVMe spillover tier in --store-dir, GiB (0: off; needs --store-gb)",
    )
    ap.add_argument("--store-dir", default="/store", help="NVMe directory for the store's spillover tier (mounted)")
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()

    env, pack_cmd, glitter_cmd = commands(args)
    if args.print:
        if env:
            print("env:", " ".join(f"{k}={v}" for k, v in env.items()))
        if pack_cmd:
            print("pack:", shlex.join(pack_cmd))
        print("glitter:", shlex.join(glitter_cmd))
        return 0

    has_prepacked = os.path.isfile(os.path.join(args.model, "sparkle.json"))
    if not has_prepacked and not os.path.isfile(os.path.join(args.model, "config.json")):
        print(f"no checkpoint at {args.model}: mount the converted model there (./start.sh does)", file=sys.stderr)
        return 2

    pack_dir = glitter_cmd[glitter_cmd.index("--model") + 1]
    if not ensure_packed(pack_cmd, pack_dir):
        print("failed to pack Glitter .glit bundle", file=sys.stderr)
        return 1

    print("glitter:", shlex.join(glitter_cmd), flush=True)
    full_env = {**os.environ, **env}
    os.execvpe(glitter_cmd[0], glitter_cmd, full_env)


if __name__ == "__main__":
    sys.exit(main())
