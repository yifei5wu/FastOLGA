# Tool Benchmark

## Reference data

- File: `benchmarks/reference_data/reference_TRB.tsv`
- Content: 390,902 human TRB amino-acid CDR3 sequences; columns `v`, `j`, `cdr3aa`, `count`.
- SHA256: `853545c7530ebf731e773cd5c09658d0cfdc6329033550ada12acce486d7948d`
- Model: `humanTRB`

## Timing method

Each sample is one full CLI process invocation. Timing uses `time.perf_counter()` around `subprocess.run`, including Python startup, model loading, input parsing, Pgen computation, and output writing. Each thread configuration is repeated 3 times; the median is reported. Every run must exit with status 0 and write 390,902 output lines. Speedup is `median(1 thread) / median(N threads)`.

## Tool configuration

Tools, datasets, and command templates are defined in `benchmarks/tools.json`. Run:

```bash
python benchmarks/benchmark_tool.py
```

To add a tool, add an entry under `tools` with a `command` template. Available placeholders: `{python}`, `{repo}`, `{threads}`, `{output}`, `{dataset_path}`, `{model}`, and any field of the selected dataset entry (for example `{lines_to_skip}`, `{seq_in}`, `{v_in}`, `{j_in}`). Optional `env`, `threads`, and `description` fields are supported.
