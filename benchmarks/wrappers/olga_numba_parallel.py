#!/usr/bin/env python
"""External multi-process sharding wrapper for the upstream OLGA numba CLI."""
import argparse
import os
import shutil
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("threads", type=int)
    ap.add_argument("workdir")
    ap.add_argument("output")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lines_to_skip", type=int, default=0)
    ap.add_argument("--seq_in", type=int, default=0)
    ap.add_argument("--v_in", type=int, default=None)
    ap.add_argument("--j_in", type=int, default=None)
    ap.add_argument("--seq_type_out", default="all")
    args = ap.parse_args()

    exe = shutil.which("olga-compute_pgen")
    if not exe:
        raise SystemExit("olga-compute_pgen not found in PATH")
    os.makedirs(args.workdir, exist_ok=True)

    with open(args.dataset) as f:
        for _ in range(args.lines_to_skip):
            next(f, None)
        n_rows = sum(1 for line in f if line.strip())
    n_proc = max(1, min(args.threads, n_rows))
    base, rem = divmod(n_rows, n_proc)
    sizes = [base + (1 if i < rem else 0) for i in range(n_proc)]
    starts = []
    pos = 0
    for sz in sizes:
        starts.append(pos)
        pos += sz

    procs = []
    shard_files = []
    for i, (start, size) in enumerate(zip(starts, sizes)):
        shard = os.path.join(args.workdir, "shard_%03d.tsv" % i)
        shard_files.append(shard)
        cmd = [
            exe,
            "--" + args.model,
            "-i", args.dataset,
            "--lines_to_skip", str(args.lines_to_skip + start),
            "-m", str(size),
            "--seq_in", str(args.seq_in),
            "--seq_type_out", args.seq_type_out,
            "--display_off",
            "--time_updates_off",
            "-o", shard,
        ]
        if args.v_in is not None:
            cmd += ["--v_in", str(args.v_in)]
        if args.j_in is not None:
            cmd += ["--j_in", str(args.j_in)]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))

    failed = []
    for i, proc in enumerate(procs):
        _, err = proc.communicate()
        if proc.returncode != 0:
            failed.append((i, proc.returncode, err.decode(errors="replace")[-500:]))
    if failed:
        raise SystemExit("olga_numba shard failure: %r" % failed)

    with open(args.output, "wb") as out:
        for shard in shard_files:
            with open(shard, "rb") as src:
                shutil.copyfileobj(src, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
