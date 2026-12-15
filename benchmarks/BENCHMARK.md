# Tool Benchmark

## Reference data

Synthetic TRB CDR3 datasets generated from the OLGA `humanTRB` model with fixed seed 2027. Each TSV has columns `v`, `j`, `cdr3nt`, `cdr3aa`, `count`; each matching `.txt` contains one nucleotide CDR3 sequence per line for IGoR.

- `tiny_TRB`: 100 sequences, `benchmarks/reference_data/reference_TRB_nt_100.tsv` / `.txt`.
- `medium_TRB`: 10,000 sequences, `benchmarks/reference_data/reference_TRB_nt_10000.tsv` / `.txt`.
- `large_TRB`: 100,000 sequences, `benchmarks/reference_data/reference_TRB_nt_100000.tsv` / `.txt`.
- `huge_TRB`: 1,000,000 sequences, `benchmarks/reference_data/reference_TRB_nt_1000000.tsv`, used for the FastOLGA vs process-sharded OLGA-Numba thread comparison.
- `reference_TRB`: 390,902 amino-acid TRB CDR3 sequences, `benchmarks/reference_data/reference_TRB.tsv`, used for the FastOLGA thread-scaling benchmark.

## Scoring settings

| Tier | Sequences | FastOLGA | OLGA-Original | OLGA-Numba | OLGA-Numba (process-sharded) | IGoR | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny_TRB | 100 | 1T | 1T | 1T | 1T | 1T | 5 |
| medium_TRB | 10,000 | 32T | 1T | 1T | 32 processes | 32T | 1 |
| large_TRB | 100,000 | 32T | 1T | 1T | 32 processes | 32T | 1 |
| huge_TRB | 1,000,000 | 32T | - | - | 32 processes | - | 1 |

FastOLGA uses built-in threads (`--num_threads`); OLGA-Numba uses its standard single-thread implementation; OLGA-Numba process-sharded runs standard OLGA CLI processes on disjoint input ranges; IGoR uses its `-threads` option.

## Timing method

Each sample is one full CLI process invocation. Timing uses `time.perf_counter()` around `subprocess.run`, including process startup, model loading, input parsing, Pgen computation, and output writing. Median over repeats is reported. Every run must exit with status 0 and produce the expected output data rows. Speedup is `median(1 thread) / median(N threads)`.

## Benchmark tiers

Tiny dataset, all tools single-thread, 5 repeats:

```bash
python benchmarks/benchmark_tool.py --dataset tiny_TRB --tools fastolga,olga_original,olga_numba,olga_numba_parallel,igor --threads 1 --repeats 5 --out benchmarks/results/tiny_tool_comparison.tsv
```

Medium dataset, 1 repeat:

```bash
python benchmarks/benchmark_tool.py --dataset medium_TRB --tools fastolga,olga_original,olga_numba,olga_numba_parallel,igor --tool-threads "fastolga=1,2,4,8,16,32;olga_original=1;olga_numba=1;olga_numba_parallel=1,2,4,8,16,32;igor=32" --repeats 1 --out benchmarks/results/medium_tool_comparison.tsv
```

Large dataset, fastolga, olga_original, olga_numba, olga_numba_parallel and igor, 1 repeat:

```bash
python benchmarks/benchmark_tool.py --dataset large_TRB --tools fastolga,olga_original,olga_numba,olga_numba_parallel,igor --tool-threads "fastolga=1,2,4,8,16,32;olga_original=1;olga_numba=1;olga_numba_parallel=1,2,4,8,16,32;igor=32" --repeats 1 --out benchmarks/results/large_tool_comparison.tsv
```

Huge dataset, fastolga and process-sharded olga_numba thread comparison, 1 repeat:

```bash
python benchmarks/benchmark_tool.py --dataset huge_TRB --tools fastolga,olga_numba_parallel --tool-threads "fastolga=1,2,4,8,16,32;olga_numba_parallel=1,2,4,8,16,32" --repeats 1 --out benchmarks/results/huge_tool_comparison.tsv
```

Tools, datasets, and command templates are defined in `benchmarks/tools.json`. `--tool-threads` uses `tool=threads` entries separated by semicolons. Optional `env`, `threads`, `dataset`, and `output_header_lines` fields are supported in tool entries.
