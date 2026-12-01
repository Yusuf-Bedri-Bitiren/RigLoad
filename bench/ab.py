"""Interleaved A/B of two rigload builds: each round runs bench.py once per build (order
alternates), so drift in machine load hits both alike. Reports per-round B/A ratios and the
median per thread count.

Install each build into its own folder first, e.g.
  maturin build --release -o wheels_a && pip install --no-deps --target build_a wheels_a/*.whl

Usage: python bench/ab.py --a build_a --b build_b [--rounds 7] -- <bench.py args>
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH = Path(__file__).resolve().parent / "bench.py"


def run(build: str, args: list[str]) -> dict[int, float]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "r.json"
        env = {**os.environ, "PYTHONPATH": os.path.abspath(build)}
        subprocess.run([sys.executable, str(BENCH), "--loader", "rigload", "--repeats", "1",
                        *args, "--out", str(out)], env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        res = json.loads(out.read_text())["results"]
    return {r["workers"]: r["median"]["samples_per_s"] for r in res}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--a", required=True, help="folder with build A installed")
    p.add_argument("--b", required=True, help="folder with build B installed")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    a = p.parse_args()
    bench_args = [x for x in a.rest if x != "--"]

    ratios: dict[int, list[float]] = {}
    for i in range(a.rounds):
        order = [("a", a.a), ("b", a.b)] if i % 2 == 0 else [("b", a.b), ("a", a.a)]
        got = {name: run(build, bench_args) for name, build in order}
        for w in got["a"]:
            ratios.setdefault(w, []).append(got["b"][w] / got["a"][w])
        print(f"round {i}: " + ", ".join(f"{w} thr A {got['a'][w]:.0f} B {got['b'][w]:.0f}"
                                         for w in got["a"]), flush=True)
    for w, r in ratios.items():
        print(f"{w:>2} threads: median B/A {statistics.median(r):.3f}; per round "
              f"{[f'{x:.3f}' for x in r]}")


if __name__ == "__main__":
    main()
