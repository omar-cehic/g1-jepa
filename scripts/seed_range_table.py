"""Seed ranges at j = 100 (2 s) for the report appendix, from existing per_seed.npz files
(scripts/aggregate_seeds.py). Runs no model and no rollout.

Keys used from per_seed.npz (all have one row per seed, one column per entry of steps):
  steps                          the rollout steps j of the columns (1, 10, 50, 100)
  seeds                          the seed numbers (their count is the number of seeds)
  rollout_dirs                   only to check that every rollout is on the test split
  median_all_<group>             median over windows of the per window error, state groups, all windows
  median_<subset>_force          the same for foot force (N per foot), subsets all, contact, rest
  diverged_frac                  fraction of windows diverged by step j (printed x 100 as percent)
The floor_ keys (readout floor) are not used.

Prints for every folder: number of seeds; seed mean, min, max at j = 100 of every row; then
  a. the seed means against the Table 1 values (after rounding to the decimals Table 1 shows),
  b. verdicts: each JEPA against the MLP (lr 0.001 or 0.003) with the lower seed mean on that row.
     better = JEPA max < MLP min, worse = JEPA min > MLP max, otherwise tie,
  c. growth: seed mean at j = 100 / seed mean at j = 1, median error, all windows, state groups.

Usage: python scripts/seed_range_table.py results/summaries/<folder> [...]
  The label is the folder name without the timestamp and the "_test" ending, e.g. mlp_lr0.003.
Output: results/figures/<YYYY-MM-DD_HHMMSS>_seed_ranges/seed_ranges.txt
"""

import datetime
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_GROUPS = ["height", "gravity", "lin_vel", "ang_vel", "joint_pos", "joint_vel"]
J = 100

# (row name, per_seed key, scale). Divergence is in percent.
ROWS = [(g, f"median_all_{g}", 1.0) for g in STATE_GROUPS] + [
    ("force all", "median_all_force", 1.0),
    ("force contact", "median_contact_force", 1.0),
    ("force rest", "median_rest_force", 1.0),
    ("divergence %", "diverged_frac", 100.0),
]

# Table 1 seed means, as strings so the number of decimals shown is known.
TABLE1_LABELS = ["mlp", "mlp_lr0.003", "transformer_world_model", "jepa_baseline", "jepa_transformer"]
TABLE1 = {
    "height": "0.0058 0.0033 0.0127 0.0044 0.0029",
    "gravity": "0.060 0.028 0.109 0.021 0.014",
    "lin_vel": "0.154 0.087 0.301 0.160 0.129",
    "ang_vel": "0.252 0.191 0.395 0.219 0.146",
    "joint_pos": "0.036 0.025 0.058 0.073 0.043",
    "joint_vel": "0.402 0.339 0.590 0.790 0.457",
    "force all": "20.3 12.7 37.7 24.8 14.3",
    "force contact": "51.6 30.6 87.1 48.3 24.9",
    "force rest": "15.6 10.3 29.2 20.7 12.3",
    "divergence %": "29.5 11.4 45.1 2.5 1.9",
}
MLPS = ["mlp", "mlp_lr0.003"]
JEPAS = ["jepa_baseline", "jepa_transformer"]


def label_of(folder):
    """2026-11-04_165001_mlp_lr0.003_test -> mlp_lr0.003"""
    name = os.path.basename(os.path.normpath(folder))
    label = name.split("_", 2)[2]  # drop date and time
    return label[:-len("_test")] if label.endswith("_test") else label


def load(folder):
    """{row name: per seed values at step J (n,)}, plus the per_seed.npz itself."""
    z = np.load(os.path.join(folder, "per_seed.npz"))
    for d in z["rollout_dirs"]:
        if not str(d).endswith("_test"):
            sys.exit(f"{folder}: rollout {d} is not on the test split")
    steps = list(z["steps"])
    col = steps.index(J)
    rows = {name: z[key][:, col] * scale for name, key, scale in ROWS}
    return rows, z


def main():
    folders = sys.argv[1:]
    if not folders:
        sys.exit(__doc__)
    data = {label_of(f): load(f) for f in folders}
    for label in TABLE1_LABELS:
        if label not in data:
            sys.exit(f"missing label {label}; got {list(data)}")

    lines = []
    out = lines.append
    out("command: python scripts/seed_range_table.py " + " ".join(folders))
    out("")
    out(f"median error over windows at j = {J} (2 s), raw units (force: N per foot); divergence in percent")
    out("per row: seed mean [seed min, seed max]")
    for label, (rows, z) in data.items():
        out("")
        out(f"{label}: {len(z['seeds'])} seeds {z['seeds'].tolist()}")
        for name, values in rows.items():
            out(f"  {name:14s} {values.mean():.4g} [{values.min():.4g}, {values.max():.4g}]")

    out("")
    out("a. seed means against Table 1 (rounded to Table 1's decimals)")
    mismatches = 0
    for name, text in TABLE1.items():
        for label, expected in zip(TABLE1_LABELS, text.split()):
            decimals = len(expected.split(".")[1])
            mean = data[label][0][name].mean()
            got = f"{mean:.{decimals}f}"
            if got != expected:
                mismatches += 1
                out(f"  MISMATCH {name} {label}: computed {got} (unrounded {mean:.6g}), Table 1 {expected}")
    out(f"  {mismatches} mismatches out of {len(TABLE1) * len(TABLE1_LABELS)} values")

    out("")
    out("b. verdicts: JEPA against the MLP with the lower seed mean on the row")
    out(f"  {'row':14s} {'MLP used':12s} {'MLP [min, max]':22s} " + " ".join(f"{j:34s}" for j in JEPAS))
    for name, _, _ in ROWS:
        mlp = min(MLPS, key=lambda m: data[m][0][name].mean())
        m = data[mlp][0][name]
        cells = []
        for jepa in JEPAS:
            v = data[jepa][0][name]
            if v.max() < m.min():
                verdict = "better"
            elif v.min() > m.max():
                verdict = "worse"
            else:
                verdict = "tie"
            cells.append(f"{verdict:6s} [{v.min():.4g}, {v.max():.4g}]".ljust(34))
        out(f"  {name:14s} {mlp:12s} {f'[{m.min():.4g}, {m.max():.4g}]':22s} " + " ".join(cells))

    out("")
    out("c. growth: seed mean of the median error at j = 100 / at j = 1, all windows")
    labels = MLPS + JEPAS
    out(f"  {'group':10s} " + " ".join(f"{label:>18s}" for label in labels))
    for g in STATE_GROUPS:
        ratios = []
        for label in labels:
            z = data[label][1]
            steps = list(z["steps"])
            values = z[f"median_all_{g}"]
            ratios.append(values[:, steps.index(J)].mean() / values[:, steps.index(1)].mean())
        out(f"  {g:10s} " + " ".join(f"{r:18.2f}" for r in ratios))

    text = "\n".join(lines)
    print(text)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO_ROOT, "results", "figures", f"{stamp}_seed_ranges")
    os.makedirs(out_dir)  # raises if the folder already exists: never overwrite
    with open(os.path.join(out_dir, "seed_ranges.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\nsaved {os.path.relpath(out_dir, REPO_ROOT)}/seed_ranges.txt")


if __name__ == "__main__":
    main()
