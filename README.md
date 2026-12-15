# FastOLGA

FastOLGA is a performance-oriented engineering implementation built on OLGA for computing generation probabilities (Pgen) of T-cell receptor (TCR) and B-cell receptor (BCR) CDR3 sequences generated through V(D)J recombination. It focuses on runtime efficiency while preserving OLGA's numerical results, Python API, and command-line interface.

## Benchmark

Full command-line wall-clock throughput on 390,902 human TRB CDR3 sequences (`benchmarks/reference_data/reference_TRB.tsv`; median of 3 runs, listed in `benchmarks/results/tool_benchmark.tsv`):

| Threads | throughput |
|---:|---:|
| 1 | 33,981 seq/s |
| 2 | 56,533 seq/s |
| 4 | 83,744 seq/s |
| 8 | 109,813 seq/s |
| 16 | 123,688 seq/s |
| 32 | 132,833 seq/s |

![Benchmark runtime comparison](benchmarks/figures/benchmark_runtime.png)

![Thread-scaling runtime comparison](benchmarks/figures/benchmark_thread_runtime.png)

## Motivation

Motivated by our experience using tools such as tcrsep, where large-scale Pgen computation motivated further runtime improvements, we developed FastOLGA to make these workflows more efficient while remaining compatible with OLGA.

## Usage

FastOLGA retains OLGA's invocation pattern, command-line options, and Python API. Existing workflows can use it directly as a drop-in implementation and deploy it into their projects. The `olga` Python package name and the `olga-compute_pgen` and `olga-generate_sequences` commands are retained for compatibility.

For complete usage documentation and examples, see the original OLGA repository:

- [statbiophys/OLGA](https://github.com/statbiophys/OLGA)

## Contact

2210240103@csu.edu.cn

## Optimization Decisions

- Profiled the end-to-end Pgen workflow and separated Python orchestration overhead from numerical computation.
- Reformulated the dynamic-programming computation and precomputed reusable model-level tables to reduce redundant work across sequences.
- Moved hot germline-alignment and insertion/deletion kernels to JIT-compiled Numba implementations with flat contiguous arrays.
- Batched sequence encoding and V/J mask preparation while reusing shared model data.
- Introduced an adaptive multi-threaded block pipeline that overlaps preparation and computation.
- Preserved numerical equivalence and verified compatibility with OLGA's CLI and API.

## AI Usage

The DeepSeek V4.1 Flash model was used to analyze optimization opportunities, execute code modifications, and generate benchmark figures.

## References

1. Sethna Z, Elhanati Y, Callan CG Jr, Walczak AM, Mora T. OLGA: fast computation of generation probabilities of B- and T-cell receptor amino acid sequences and motifs. *Bioinformatics*. 2019;35(17):2974-2981. doi: [10.1093/bioinformatics/btz035](https://doi.org/10.1093/bioinformatics/btz035).
2. Marcou Q, Mora T, Walczak AM. High-throughput immune repertoire analysis with IGoR. *Nature Communications*. 2018;9:561. doi: [10.1038/s41467-018-02832-w](https://doi.org/10.1038/s41467-018-02832-w).
3. Murugan A, Mora T, Walczak AM, Callan CG Jr. Statistical inference of the generation probability of T-cell receptors from sequence repertoires. *Proceedings of the National Academy of Sciences*. 2012;109(40):16161-16166. doi: [10.1073/pnas.1212755109](https://doi.org/10.1073/pnas.1212755109).
4. Lam SK, Pitrou A, Seibert S. Numba: a LLVM-based Python JIT compiler. *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC (LLVM-HPC 2015)*. 2015. doi: [10.1145/2833157.2833162](https://doi.org/10.1145/2833157.2833162).
5. A Comparative Study of OpenMP Scheduling Algorithm Selection Strategies. *arXiv:2507.20312*. 2025. [https://arxiv.org/abs/2507.20312](https://arxiv.org/abs/2507.20312).
