#!/usr/bin/env python
"""Extensible full-process wall-time benchmark for OLGA-compatible tools.

Tools, datasets and command templates are defined in benchmarks/tools.json.
Each measurement is the full wall-clock time of one CLI invocation, including
process startup, model loading, input parsing, Pgen computation and output
writing.
"""
from __future__ import print_function, division
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand(cmd, mapping):
    return [str(x).format(**mapping) for x in cmd]


def resolve_path(value):
    if value is None:
        return value
    value = str(value)
    return value if os.path.isabs(value) else os.path.join(REPO, value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "benchmarks", "tools.json"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--tools", default=None, help="comma-separated tool names (default: all)")
    ap.add_argument("--threads", default="1,2,4,8,16,32")
    ap.add_argument("--tool-threads", default="",
                    help="per-tool thread lists, e.g. 'fastolga=1,2,4;igor=32'")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(REPO, "benchmarks", "results", "tiny_tool_comparison.tsv"))
    ap.add_argument("--timeout", type=float, default=7200.0)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    default_dataset = args.dataset or cfg.get("default_dataset")
    threads_list = [int(x) for x in args.threads.split(",") if x.strip()]
    tool_thread_overrides = {}
    for part in args.tool_threads.split(";"):
        if not part.strip():
            continue
        name, values = part.split("=", 1)
        tool_thread_overrides[name.strip()] = [int(x) for x in values.split(",") if x.strip()]
    tools = cfg["tools"]
    if args.tools:
        names = [x.strip() for x in args.tools.split(",") if x.strip()]
        tools = {k: tools[k] for k in names}

    dataset_cache = {}

    def load_dataset(name):
        if name not in dataset_cache:
            ds = dict(cfg["datasets"][name])
            path = resolve_path(ds["path"])
            if not os.path.isfile(path):
                raise SystemExit("Reference dataset not found: " + path)
            if ds.get("sha256"):
                got = sha256_file(path)
                if got != ds["sha256"]:
                    raise SystemExit("Reference dataset SHA256 mismatch: %s != %s" % (got, ds["sha256"]))
            ds["dataset_path"] = path
            for k, v in list(ds.items()):
                if (k == "path" or k.endswith("_path")) and isinstance(v, str) and k != "dataset_path":
                    ds[k] = resolve_path(v)
            dataset_cache[name] = ds
        return dataset_cache[name]

    def tool_mapping(ds, ds_name, nt, out_path, workdir):
        mapping = dict(ds)
        mapping.update({
            "python": sys.executable,
            "repo": REPO,
            "threads": nt,
            "output": out_path,
            "output_dir": workdir,
            "run_dir": workdir,
            "dataset_name": ds_name,
        })
        if "dataset_path" not in mapping:
            mapping["dataset_path"] = ds["path"]
        return mapping

    rows = []
    output_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(output_dir, exist_ok=True)

    for tool_name, tool in tools.items():
        if tool.get("optional"):
            first = tool["command"][0]
            if first not in ("{python}",) and shutil.which(first) is None:
                print("skip %s: command %r not found" % (tool_name, first), flush=True)
                continue
        ds_name = tool.get("dataset", default_dataset)
        ds = load_dataset(ds_name)
        tool_threads = tool_thread_overrides.get(tool_name, tool.get("threads", threads_list))
        header_lines = int(tool.get("output_header_lines", 0))
        tool_rows = []
        with tempfile.TemporaryDirectory(prefix="olga_bench_") as tmpdir:
            for nt in tool_threads:
                times = []
                rows_ok = True
                for rep in range(args.repeats):
                    uid = uuid.uuid4().hex[:8]
                    run_dir = os.path.join(tmpdir, "%s_%d_%d_%s" % (tool_name, nt, rep, uid))
                    os.makedirs(run_dir)
                    out_path = os.path.join(
                        tmpdir, "%s_%d_%d_%s.tsv" % (tool_name, nt, rep, uid))
                    mapping = tool_mapping(ds, ds_name, nt, out_path, run_dir)
                    cmd = expand(tool["command"], mapping)
                    env = os.environ.copy()
                    for k, v in tool.get("env", {}).items():
                        env[k] = str(v).format(**mapping)
                    t0 = time.perf_counter()
                    proc = subprocess.run(
                        cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                        timeout=args.timeout)
                    elapsed = time.perf_counter() - t0
                    if proc.returncode != 0:
                        raise SystemExit("Tool %s failed (rc=%d): %s" % (
                            tool_name, proc.returncode, proc.stderr.decode(errors="replace")[-1000:]))
                    n_out = 0
                    if os.path.isfile(out_path):
                        with open(out_path, "rb") as f:
                            n_out = sum(1 for _ in f)
                        os.remove(out_path)
                    if "n_sequences" in ds and n_out - header_lines != ds["n_sequences"]:
                        rows_ok = False
                    times.append(elapsed)
                    print("%s threads=%d run=%d wall=%.3fs" % (tool_name, nt, rep + 1, elapsed), flush=True)
                med = statistics.median(times)
                tool_rows.append({
                    "tool": tool_name,
                    "dataset": ds_name,
                    "model": ds.get("model", ""),
                    "n_sequences": ds.get("n_sequences", ""),
                    "threads": nt,
                    "repeats": args.repeats,
                    "median_sec": med,
                    "min_sec": min(times),
                    "max_sec": max(times),
                    "speedup_vs_1thread": None,
                    "output_rows_ok": rows_ok,
                })
        base = None
        for r in tool_rows:
            if r["threads"] == 1:
                base = r["median_sec"]
        for r in tool_rows:
            if base is not None and base > 0:
                r["speedup_vs_1thread"] = base / r["median_sec"]
            rows.append(r)

    header = ["tool", "dataset", "model", "n_sequences", "threads", "repeats",
              "median_sec", "min_sec", "max_sec", "speedup_vs_1thread", "output_rows_ok"]
    for ext, sep in (("tsv", "\t"), ("csv", ",")):
        path = os.path.splitext(args.out)[0] + "." + ext
        with open(path, "w") as f:
            f.write(sep.join(header) + "\n")
            for r in rows:
                vals = []
                for k in header:
                    v = r[k]
                    if v is None:
                        vals.append("")
                    elif isinstance(v, float):
                        vals.append("%.4f" % v if k.endswith("_sec") else "%.3f" % v)
                    else:
                        vals.append(str(v))
                f.write(sep.join(vals) + "\n")
        print("wrote", path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
