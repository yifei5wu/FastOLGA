#!/usr/bin/env python
"""Reproducible Pgen benchmark for OLGA (slow / legacy fast / optimized batch).

Synthetic datasets are produced by OLGA's own exact sampler (SequenceGeneration)
with fixed seeds.  A real TRB subset can also be benchmarked from the local
workshop data directory.

Outputs a TSV/CSV table with timing, throughput and accuracy vs the reference
original implementation.
"""
from __future__ import print_function, division
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np

# Allow running directly from the repo checkout
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import olga.load_model as lm
import olga.generation_probability as gp
import olga.sequence_generation as sg
from olga.performance.fast_pgen import FastPgen


MODEL_SPECS = {
    "humanTRB": ("human_T_beta", "VDJ"),
    "humanIGH": ("human_B_heavy", "VDJ"),
    "humanTRA": ("human_T_alpha", "VJ"),
    "humanIGK": ("human_B_kappa", "VJ"),
    "humanIGL": ("human_B_lambda", "VJ"),
}


def load_model(name):
    folder, typ = MODEL_SPECS[name]
    d = os.path.join(REPO, "olga", "default_models", folder)
    params = os.path.join(d, "model_params.txt")
    marginals = os.path.join(d, "model_marginals.txt")
    va = os.path.join(d, "V_gene_CDR3_anchors.csv")
    ja = os.path.join(d, "J_gene_CDR3_anchors.csv")
    if typ == "VDJ":
        g = lm.GenomicDataVDJ()
        g.load_igor_genomic_data(params, va, ja)
        m = lm.GenerativeModelVDJ()
        m.load_and_process_igor_model(marginals)
        pgen = gp.GenerationProbabilityVDJ(m, g)
        seqgen = sg.SequenceGenerationVDJ(m, g)
    else:
        g = lm.GenomicDataVJ()
        g.load_igor_genomic_data(params, va, ja)
        m = lm.GenerativeModelVJ()
        m.load_and_process_igor_model(marginals)
        pgen = gp.GenerationProbabilityVJ(m, g)
        seqgen = sg.SequenceGenerationVJ(m, g)
    return pgen, seqgen


def synth_data(name, n, seed=12345):
    pgen, seqgen = load_model(name)
    np.random.seed(seed)
    seqs, vnames, jnames = [], [], []
    for _ in range(n):
        _nt, aa, v, j = seqgen.gen_rnd_prod_CDR3()
        seqs.append(aa)
        vnames.append(pgen.V_allele_names[v])
        jnames.append(pgen.J_allele_names[j])
    return pgen, seqs, vnames, jnames


def local_data(path, n):
    seqs, vnames, jnames = [], [], []
    with open(path, "r") as f:
        header = f.readline()
        for line in f:
            if len(seqs) >= n:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            v, j, aa = parts[0], parts[1], parts[2]
            if not aa:
                continue
            seqs.append(aa)
            vnames.append(v)
            jnames.append(j)
    return seqs, vnames, jnames


def rel_errors(vals, ref):
    vals = np.asarray(vals, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    mask = ref != 0
    er = np.zeros_like(ref)
    er[mask] = np.abs(vals[mask] - ref[mask]) / np.abs(ref[mask])
    return float(np.max(er)) if er.size else 0.0, float(np.mean(er)) if er.size else 0.0


def timed_per_seq(pgen, seqs, vs, js, use_masks):
    if len(seqs) > 0:
        # warmup / numba compile
        pgen.compute_aa_CDR3_pgen(seqs[0], vs[0] if use_masks else None, js[0] if use_masks else None, False)
    t0 = time.perf_counter()
    if use_masks:
        vals = [pgen.compute_aa_CDR3_pgen(s, v, j, False) for s, v, j in zip(seqs, vs, js)]
    else:
        vals = [pgen.compute_aa_CDR3_pgen(s, None, None, False) for s in seqs]
    return time.perf_counter() - t0, np.asarray(vals, dtype=np.float64)


def timed_batch(pgen, seqs, vs, js, use_masks, n_jobs=None):
    vm = vs if use_masks else None
    jm = js if use_masks else None
    if len(seqs) > 0:
        pgen.compute_aa_CDR3_pgen_batch([seqs[0]], [vm[0]] if use_masks else None,
                                        [jm[0]] if use_masks else None, False,
                                        n_jobs=n_jobs)
    t0 = time.perf_counter()
    vals = pgen.compute_aa_CDR3_pgen_batch(seqs, vm, jm, False, n_jobs=n_jobs)
    return time.perf_counter() - t0, np.asarray(vals, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="humanTRB,humanIGH,humanTRA,humanIGK")
    ap.add_argument("--n-synth", type=int, default=5000)
    ap.add_argument("--n-acc", type=int, default=20)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--local-trb", default="")
    ap.add_argument("--n-local", type=int, default=2000)
    ap.add_argument("--impls", default="slow,new_per_seq,new_batch")
    ap.add_argument("--batch-threads", default="1,16")
    ap.add_argument("--mask-modes", default="vj,no_mask")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    impls = [x.strip() for x in args.impls.split(",") if x.strip()]
    mask_modes = [x.strip() for x in args.mask_modes.split(",") if x.strip()]
    batch_threads = [int(x) for x in args.batch_threads.split(",") if x.strip()]
    rows = []
    header = ["model", "dataset", "mask_mode", "impl", "threads", "n_seqs", "elapsed_sec",
              "seq_per_sec", "ms_per_seq", "max_rel_err", "mean_rel_err"]

    def run_case(model_name, dataset, seqs, vs, js, n_speed, n_acc, mask_mode):
        use_masks = (mask_mode == "vj")
        n_acc = min(n_acc, len(seqs))
        n_speed = min(n_speed, len(seqs))
        sub_s, sub_v, sub_j = seqs[:n_acc], vs[:n_acc], js[:n_acc]
        ref_vals = None
        # Slow reference (create fresh pgen model so no monkeypatch)
        if "slow" in impls:
            pgen_ref, _ = load_model(model_name)
            t_slow, ref_vals = timed_per_seq(pgen_ref, sub_s, sub_v, sub_j, use_masks)
            rows.append([model_name, dataset, mask_mode, "slow", 1, n_acc, t_slow,
                         n_acc / t_slow if t_slow > 0 else 0,
                         t_slow / n_acc * 1e3 if n_acc else 0, 0.0, 0.0])
        # Optimized / existing fast wrappers
        if any(x in impls for x in ("fast", "new_per_seq", "new_batch")):
            pgen, _ = load_model(model_name)
            fast = FastPgen(pgen)
            speed_s = seqs[:n_speed]
            speed_v = vs[:n_speed]
            speed_j = js[:n_speed]
            if "fast" in impls:
                t, vals = timed_per_seq(fast, speed_s, speed_v, speed_j, use_masks)
                mx, mn = (rel_errors(vals[:n_acc], ref_vals)
                          if ref_vals is not None else (float("nan"), float("nan")))
                rows.append([model_name, dataset, mask_mode, "fast", 1, n_speed, t,
                             n_speed / t if t > 0 else 0, t / n_speed * 1e3, mx, mn])
            if "new_per_seq" in impls and hasattr(fast, "compute_aa_CDR3_pgen_batch"):
                t, vals = timed_per_seq(fast, speed_s, speed_v, speed_j, use_masks)
                mx, mn = (rel_errors(vals[:n_acc], ref_vals)
                          if ref_vals is not None else (float("nan"), float("nan")))
                rows.append([model_name, dataset, mask_mode, "new_per_seq", 1, n_speed, t,
                             n_speed / t if t > 0 else 0, t / n_speed * 1e3, mx, mn])
            if "new_batch" in impls and hasattr(fast, "compute_aa_CDR3_pgen_batch"):
                for nt in batch_threads:
                    t, vals = timed_batch(fast, speed_s, speed_v, speed_j,
                                          use_masks, n_jobs=nt)
                    mx, mn = (rel_errors(vals[:n_acc], ref_vals)
                              if ref_vals is not None else (float("nan"), float("nan")))
                    label = "new_batch_t%d" % nt
                    rows.append([model_name, dataset, mask_mode, label, nt, n_speed, t,
                                 n_speed / t if t > 0 else 0, t / n_speed * 1e3, mx, mn])

    model_names = [x.strip() for x in args.models.split(",") if x.strip()]
    for model_name in model_names:
        pgen_tmp, seqs, vs, js = synth_data(model_name, args.n_synth, args.seed)
        del pgen_tmp
        for mm in mask_modes:
            run_case(model_name, "synthetic", seqs, vs, js, args.n_synth, args.n_acc, mm)

    if args.local_trb and os.path.isfile(args.local_trb):
        lseqs, lvs, ljs = local_data(args.local_trb, args.n_local)
        if len(lseqs) > 0:
            run_case("humanTRB", "local_TRB_subset", lseqs, lvs, ljs,
                     args.n_local, args.n_acc, "vj")

    out = args.out
    if not out:
        out = os.path.join(REPO, "benchmarks", "results", "benchmark_pgen.tsv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join([str(x) if not isinstance(x, float) else ("%.6g" % x) for x in r]) + "\n")
    # Also write CSV companion
    csv_out = os.path.splitext(out)[0] + ".csv"
    with open(csv_out, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join([str(x) if not isinstance(x, float) else ("%.6g" % x) for x in r]) + "\n")
    print("Wrote", out, "and", csv_out)
    for r in rows:
        print("\t".join([str(x) for x in r]))


if __name__ == "__main__":
    main()
