#!/usr/bin/env python3
"""Run Gold v2 from prepared measurements. No network access is required."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
GOLD = ROOT / "gold"
RESULTS = ROOT / "outputs/gold"
CACHE = GOLD / "cache"
REF = ROOT / "reference/gold"
STEPS = (
    "frontiers",
    "additional_frontiers",
    "prototypes",
    "figure_inputs",
    "portfolios",
    "same_scale",
    "coal_screen",
    "carbon",
    "summarize",
    "temperature_test",
    "refine_inversions",
    "validation_panels",
)
for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "ARROW_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[var] = "1"


def integrity():
    entries = (ROOT / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    for line in entries:
        sha, path = line.split("  ", 1)
        with (ROOT / path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Checksum mismatch for {path}")
    print(f"Checked {len(entries)} source and data files", flush=True)


def run(path, *args, **kwargs):
    print(f"Running {path}", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / path), *args], cwd=ROOT, check=True, env={**os.environ, **kwargs}
    )


def kernel():
    CACHE.mkdir(exist_ok=True)
    # Preserve the original hourly arrays across compiler targets by avoiding fused multiply-add.
    subprocess.run(
        [
            os.environ.get("CC", "cc"),
            "-O3",
            "-march=native",
            "-ffp-contract=off",
            "-fopenmp-simd",
            "-shared",
            "-fPIC",
            str(GOLD / "dispatch.c"),
            "-lm",
            "-o",
            str(CACHE / "dispatch.so"),
        ],
        check=True,
    )


def plot(source, model_series=False):
    for p in sorted((ROOT / "figures").glob("plot_*.py")):
        run(p.relative_to(ROOT), GOLD_RESULTS=str(source), GOLD_MODEL_SERIES=str(int(model_series)))
    for prefix, n in [("Fig_", 5), ("Extended_Data_Fig_", 10), ("Supplementary_Fig_S", 7)]:
        for i in range(1, n + 1):
            for ext in ("pdf", "png", "svg"):
                path = (
                    ROOT
                    / ("outputs/figures_model_series" if model_series else "outputs/figures")
                    / f"{prefix}{i}.{ext}"
                )
                if path.stat().st_size < 1000:
                    raise ValueError(f"Empty plot {path}")
    print("22 figures exported in PDF, PNG and SVG", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="check",
        choices=["check", "screen", "figures", "compute", "tables", "verify", "all"],
    )
    parser.add_argument(
        "--from-run", action="store_true", help="use local model outputs for the figures command"
    )
    parser.add_argument(
        "--workers", type=int, choices=range(1, 9), default=int(os.getenv("GOLD_WORKERS", "4"))
    )
    parser.add_argument(
        "--model-series",
        action="store_true",
        help="use underlying measurements and hourly model series in Extended Data figures 1 and 2",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to enable numerical assertions")
    os.environ["GOLD_WORKERS"] = str(args.workers)
    stage = args.stage
    RESULTS.mkdir(parents=True, exist_ok=True)
    if stage in ["check", "compute", "all", "figures", "verify"]:
        integrity()
    if stage in ["check", "compute", "all", "screen"]:
        run("analysis/screening.py")
        run("gold/screen.py")
    if stage in ["check", "compute", "all", "verify"]:
        kernel()
        run("gold/dispatch_check.py")
    if stage == "check":
        run("gold/check.py", "reference")
    if stage in ["compute", "all"]:
        for step in STEPS:
            run(f"gold/{step}.py")
    if stage in ["compute", "all", "tables", "verify"]:
        run("gold/tables.py")
        run("gold/verify_gold_v2.py")
        run("gold/check.py", "full")
    if stage in ["figures", "all"]:
        plot(RESULTS if args.from_run or stage == "all" else REF, args.model_series)


if __name__ == "__main__":
    main()
