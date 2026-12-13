"""Configuration, worker limits and power demand of dry-cooled IT equipment."""

from pathlib import Path
import os, resource, json, hashlib

for k in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MKL_NUM_THREADS",
    "ARROW_NUM_THREADS",
]:
    os.environ[k] = "1"
import yaml

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT = ROOT / "outputs/gold"
DATA = ROOT / "data/gold"
CFG = yaml.safe_load((BASE / "config_gold_v2.yaml").read_text())
L = CFG["land_and_spatial"]
P = CFG["power_and_storage"]
T = CFG["thermal_and_cooling"]
E = CFG["economics"]
S = CFG["scan"]
C = CFG["carbon_and_iea"]
X = CFG["technical"]
WORKERS = int(os.environ.get("GOLD_WORKERS", X["workers"]))
if not 1 <= WORKERS <= 8:
    raise ValueError("GOLD_WORKERS must be between 1 and 8")
lim = X["max_process_as_gib"] * 2**30
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
if soft == resource.RLIM_INFINITY or soft > lim:
    resource.setrlimit(resource.RLIMIT_AS, (lim, hard))
import numpy as np
import pandas as pd  # noqa: F401 - shared after setting the thread budget

REP = ROOT
MI = REP / "models/mine/inputs"
TH = REP / "models/thermal/inputs"
CJ = ROOT / "models/coal/inputs"
PROFILES = json.loads((MI / "profiles.json").read_text())
OLD_CFG = json.loads((MI / "config.json").read_text())
coarse = np.load(MI / "ratios.npy")
R = np.unique(np.r_[coarse, *[coarse[:-1] + f * np.diff(coarse) for f in (0.25, 0.5, 0.75)]])
H = np.array(P["storage_duration_candidates_h"], dtype=float)
assert len(R) == 837 and len(H) == 12
IT = np.load(MI / "unit_it.npy")


def air(heat, ta, supply):
    approach = T["dry_cooler_approach_k"]
    cop = np.clip(
        X["carnot_fraction"] * (supply - 3 + 273.15) / np.maximum(ta + 8 - (supply - 3), 1),
        T["chiller_cop_min"],
        T["chiller_cop_max"],
    )
    frac = np.clip((ta - (supply - approach)) / X["ramp_width_k"], 0, 1)
    comp = frac * heat / cop
    return comp + X["fan_fraction"] * (heat + comp)


def other(ta):
    return OLD_CFG["aux_constant"] + OLD_CFG["aux_cold_slope"] * np.maximum(
        OLD_CFG["aux_cold_threshold"] - ta, 0
    )


def loop(it, ta):
    return ((1 + P["electrical_loss_fraction"]) * it + other(ta)) / (1 - X["pump_fraction"])


def dry(it, ta, supply):
    q = loop(it, ta)
    return q + air(q, ta, supply)


def sha(path):
    d = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            d.update(b)
    return d.hexdigest()
