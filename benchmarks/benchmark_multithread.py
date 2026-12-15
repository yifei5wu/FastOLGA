#!/usr/bin/env python
"""Large-scale multithreading scaling benchmark for FastPgen.

Measures the full large-dataset API path (sequence encoding + mask CSR +
pipelined block scheduling + numba kernels) for several thread counts.
"""
from __future__ import print_function, division
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import olga.load_model as lm
import olga.generation_probability as gp
from olga.performance.fast_pgen import FastPgen

DEFAULT_LOCAL_TRB = (
    "/home/data/wuyifei/project_2027/itcr_individual/workshop/01_training/data/10_test_1.tsv"
)


def load_model(model, typ):
    d = os.path.join(REPO, "olga", "default_models", model)
    params = os.path.join(d, "model_params.txt")
    marg = os.path.join(d, "model_marginals.txt")
    va = os.path.join(d, "V_gene_CDR3_anchors.csv")
    ja = os.path.join(d, "J_gene_CDR3_anchors.csv")
    if typ == "VDJ":
        g = lm.GenomicDataVDJ()
        g.load_igor_genomic_data(params, va, ja)
        m = lm.GenerativeModelVDJ()
        m.load_and_process_igor_model(marg)
        p = gp.GenerationProbabilityVDJ(m, g)
    else:
        g = lm.GenomicDataVJ()
        g.load_igor_genomic_data(params, va, ja)
        m = lm.GenerativeModelVJ()
        m.load_and_process_igor_model(marg)
        p = gp.GenerationProbabilityVJ(m, g)
    return FastPgen(p)


def read_local(path, n):
    seqs, vs, js = [], [], []
    with open(path, "r") as f:
        f.readline()
        for line in f:
            if n and len(seqs) >= n:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            seqs.append(parts[2])
            vs.append(parts[0])
            js.append(parts[1])
    return seqs, vs, js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-trb", default=DEFAULT_LOCAL_TRB)
    ap.add_argument("--n-local", type=int, default=0)
    ap.add_argument("--threads", default="1,8,16,32,64,128")
    ap.add_argument("--mask-modes", default="vj,no_mask")
    ap.add_argument("--old-fast-sec", type=float, default=0.0,
                    help="measured full-dataset wall time of legacy per-sequence FastPgen")
    ap.add_argument("--out", default=os.path.join(REPO, "benchmarks", "results", "multithread_scaling.tsv"))
    args = ap.parse_args()

    threads_list = [int(x) for x in args.threads.split(",") if x.strip()]
    mask_modes = [x.strip() for x in args.mask_modes.split(",") if x.strip()]
    seqs, vs, js = read_local(args.local_trb, args.n_local)
    n = len(seqs)
    fast = load_model("human_T_beta", "VDJ")
    # warm up compile/load
    fast.compute_aa_CDR3_pgen_batch(seqs[:min(16, n)], vs[:min(16, n)], js[:min(16, n)], n_jobs=1)

    rows = []
    header = ["model", "dataset", "mask_mode", "n_seqs", "impl", "threads",
              "wall_sec", "seq_per_sec", "us_per_seq", "speedup_vs_new_1t",
              "speedup_vs_old_fast_vj_baseline", "max_rel_err_vs_1t"]
    old_us = (args.old_fast_sec / n * 1e6) if args.old_fast_sec > 0 else None
    if old_us is not None:
        rows.append(["humanTRB", "local_TRB_full", "vj", n, "old_fast_baseline", 1,
                     args.old_fast_sec, n / args.old_fast_sec, old_us, 1.0, 1.0, ""])

    for mode in mask_modes:
        vm = vs if mode == "vj" else None
        jm = js if mode == "vj" else None
        ref = None
        single_us = None
        for nt in threads_list:
            t0 = time.perf_counter()
            out = fast.compute_aa_CDR3_pgen_batch(seqs, vm, jm, n_jobs=nt)
            wall = time.perf_counter() - t0
            if ref is None:
                ref = out.copy()
                mx = 0.0
            else:
                mask = ref != 0
                mx = float(np.max(np.abs(out[mask] - ref[mask]) / np.abs(ref[mask]))) if np.any(mask) else 0.0
            us = wall / n * 1e6
            if single_us is None:
                single_us = us
            sp_old = (old_us / us) if (old_us and mode == "vj") else ""
            rows.append(["humanTRB", "local_TRB_full", mode, n, "new_batch", nt,
                         wall, n / wall, us, single_us / us, sp_old, mx])
            print("%s nt=%d wall=%.4fs us/seq=%.3f scale=%.1fx maxrel=%.2e" % (
                mode, nt, wall, us, single_us / us, mx), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for ext, sep in (("tsv", "\t"), ("csv", ",")):
        path = os.path.splitext(args.out)[0] + "." + ext
        with open(path, "w") as f:
            f.write(sep.join(header) + "\n")
            for r in rows:
                f.write(sep.join([str(x) if not isinstance(x, float) else ("%.6g" % x) for x in r]) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main()
