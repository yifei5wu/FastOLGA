#!/usr/bin/env python
"""Run the IGoR Pgen pipeline and copy its Pgen table to the requested output file."""
import os
import shutil
import subprocess
import sys


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: igor_pgen.py WORKDIR SEQFILE THREADS OUTPUT")
    workdir, seqfile, threads, output = sys.argv[1:5]
    os.makedirs(workdir, exist_ok=True)
    env = os.environ.copy()
    if shutil.which("igor"):
        igor_exe = shutil.which("igor")
    else:
        conda = shutil.which("conda")
        if not conda:
            raise SystemExit("igor not found in PATH and conda is unavailable")
        env_name = os.environ.get("IGOR_CONDA_ENV", "tc-igor")
        conda_base = os.path.dirname(os.path.dirname(os.path.abspath(conda)))
        env_bin = os.path.join(conda_base, "envs", env_name, "bin")
        igor_exe = os.path.join(env_bin, "igor")
        if not os.path.isfile(igor_exe):
            raise SystemExit("IGoR executable not found in conda env: " + env_name)
        env["PATH"] = env_bin + os.pathsep + env.get("PATH", "")
    cmd = [
        igor_exe,
        "-set_wd", workdir,
        "-batch", "bench",
        "-threads", str(threads),
        "-read_seqs", seqfile,
        "-species", "human",
        "-chain", "beta",
        "-align", "--all",
        "-evaluate",
        "-output", "--Pgen",
    ]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.decode(errors="replace"))
        raise SystemExit("IGoR failed with status %d" % proc.returncode)
    pgen_table = os.path.join(workdir, "bench_output", "Pgen_counts.csv")
    if not os.path.isfile(pgen_table):
        raise SystemExit("IGoR output not found: " + pgen_table)
    shutil.copyfile(pgen_table, output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
