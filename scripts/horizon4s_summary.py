"""Rollout errors at 2, 3 and 4 s (j = 100, 150, 200) from 200 step rollout folders
(scripts/eval_rollouts.py --horizon 200). Runs no model and no rollout.

The folders of a label can come from several splits (tuning and test); they are grouped by the split in
meta.json, and every split gets its own tables and figure. Loading and the per label checks (training runs,
same config except the seed, different seeds, at least 2 seeds; train_mean exactly 1 folder) are
plot_rollouts.load_label. Also checks: all folders have H = 200 and the same dataset; every label has folders
in every split, with the same training runs in each split; all folders of a split have the same n_windows,
equal to the number of 200 step windows that usable_starts gives, and every 200 step window start is also a
100 step window start (so the windows are a subset of the 100 step windows of Table 1).

Statistics (metrics.npz keys, all per step j): median over windows of the per window group error
(median_all_<group>, raw units), the same for foot force (median_<subset>_force, N per foot, subsets all,
contact, rest) and the fraction of rollouts that left the training range by step j (diverged_frac, shown in
percent). Per model: seed mean [seed min, seed max]. The training average (train_mean) is one value.

Outputs, per split:
  a. tables at j = 100, 150, 200: one row per statistic, one column per model and the training average.
     A cell gets "*" when its seed mean is above the training average at the same step and row (not done for
     the left training range row: the training average never leaves the range, so it is 0 there).
  b. verdicts at j = 100, 150, 200, each JEPA (jepa_baseline, jepa_transformer) against MLP lr 0.003
     (mlp_lr0.003), on every row, with the report's rule: better if the JEPA's worst seed (max) is below the
     MLP's best seed (min), worse if the JEPA's best seed (min) is above the MLP's worst seed (max), otherwise tie.
  c. figure horizon4s_<split> (PDF and PNG): median error against time over 0 to 4 s, all windows, joint
     velocities and foot force, drawn as Figure 2 (plot_report_figures.group_panel: line = mean over seeds,
     band = min to max over seeds, dashed = readout floor, gray dashed = training average, black dashed =
     direct models force floor).

Usage: python scripts/horizon4s_summary.py --label <label> <folder> ... [--label <label> <folder> ...]
  (labels as in plot_report_figures.DISPLAY_NAMES; one train_mean label is required; a label's folders may
  mix splits)
Output: results/figures/<YYYY-MM-DD_HHMMSS>_horizon4s/ with tables.txt, horizon4s_<split>.pdf/.png and
        folders.txt.
"""

import argparse
import datetime
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/, for plot_report_figures
from plot_report_figures import DISPLAY_NAMES, PANEL_TITLES, group_panel, legend_handles, save  # noqa: E402
from plot_rollouts import REPO_ROOT, UNITS, direct_force_floor, load_label, time_step  # noqa: E402
from summarize_runs import full_path  # noqa: E402
from eval.rollout import usable_starts  # noqa: E402  (plot_rollouts put src/ on the path)

H_REQUIRED = 200
STEPS = [100, 150, 200]
TABLE1_H = 100   # rollout length of the windows of Table 1
STATE_GROUPS = ["height", "gravity", "lin_vel", "ang_vel", "joint_pos", "joint_vel"]
# (row name, metrics key, scale). Left training range in percent.
ROWS = [(f"{PANEL_TITLES[g]} [{UNITS[g]}]", f"median_all_{g}", 1.0) for g in STATE_GROUPS] + [
    ("Foot force, all [N]", "median_all_force", 1.0),
    ("Foot force, contact steps [N]", "median_contact_force", 1.0),
    ("Foot force, other steps [N]", "median_rest_force", 1.0),
    ("Left training range [%]", "diverged_frac", 100.0),
]
NO_MARK = ["diverged_frac"]   # rows without the "above training average" mark
ORDER = ["mlp", "mlp_lr0.003", "transformer_world_model", "jepa_baseline", "jepa_baseline_lr0.0003",
         "jepa_transformer"]   # table columns, then the training average
MLP_REF = "mlp_lr0.003"
JEPAS = ["jepa_baseline", "jepa_transformer"]


def split_of(folder):
    with open(os.path.join(full_path(folder), "meta.json"), "r") as f:
        return json.load(f)["split"]


def window_counts(dataset, split):
    """Number of windows of TABLE1_H and of H_REQUIRED steps on one split (usable_starts, as evaluate() uses).
    Stops with an error unless every H_REQUIRED start is also a TABLE1_H start."""
    data = np.load(full_path(dataset))
    n_short, n_long = 0, 0
    for run in np.flatnonzero(data["split"] == split):
        short = usable_starts(data["valid"][run], TABLE1_H)
        long = usable_starts(data["valid"][run], H_REQUIRED)
        if not np.isin(long, short).all():
            sys.exit(f"error: run {run}: a {H_REQUIRED} step window start is not a {TABLE1_H} step window start")
        n_short, n_long = n_short + len(short), n_long + len(long)
    return n_short, n_long


def seed_values(entry, key, j, scale):
    """The metrics key at step j (index j - 1) of every folder of a label, times scale: (seeds,)."""
    return np.array([m[key][j - 1] for m in entry["metrics"]]) * scale


def verdict(jepa, mlp):
    """The report's rule on per seed values (lower is better): better, worse or tie."""
    if jepa.max() < mlp.min():
        return "better"
    if jepa.min() > mlp.max():
        return "worse"
    return "tie"


def tables(split, labels, n_windows, n_table1, dt):
    """Lines of the tables (a) and verdicts (b) of one split."""
    models = [name for name in ORDER if name in labels]
    names = [DISPLAY_NAMES[name] for name in models] + ["training average"]
    row_width = max(len(r[0]) for r in ROWS)
    col_width = 34
    lines = [f"=== {split} split: the {n_windows:,} windows of {H_REQUIRED} steps (stride 1), a subset of the "
             f"{n_table1:,} windows of {TABLE1_H} steps"
             + (" in Table 1" if split == "test" else f" (Table 1 uses the test split)"),
             "",
             "a. median error over windows, all windows unless the row says otherwise; seed mean [seed min, seed max]",
             f"   * = seed mean above the training average at the same step (not marked: left training range, where "
             f"the training average is 0)"]
    for j in STEPS:
        lines += ["", f"j = {j} ({j * dt:.0f} s)",
                  f"{'':{row_width}s}" + "".join(f"{n:>{col_width}s}" for n in names)]
        for row, key, scale in ROWS:
            ref = seed_values(labels["train_mean"], key, j, scale)[0]
            cells = []
            for name in models:
                v = seed_values(labels[name], key, j, scale)
                mark = "*" if key not in NO_MARK and v.mean() > ref else " "
                cells.append(f"{v.mean():.4g} [{v.min():.4g}, {v.max():.4g}]{mark}")
            cells.append(f"{ref:.4g} ")
            lines.append(f"{row:{row_width}s}" + "".join(f"{c:>{col_width}s}" for c in cells))

    lines += ["", f"b. verdicts: each JEPA against {DISPLAY_NAMES[MLP_REF]}. better = JEPA worst seed below the MLP "
              f"best seed, worse = JEPA best seed above the MLP worst seed, otherwise tie"]
    missing = [name for name in [MLP_REF] + JEPAS if name not in labels]
    if missing:
        return lines + [f"   skipped: no folders for {missing}"]
    for j in STEPS:
        lines += ["", f"j = {j} ({j * dt:.0f} s)",
                  f"{'':{row_width}s}" + f"{DISPLAY_NAMES[MLP_REF] + ' [min, max]':>26s}"
                  + "".join(f"{DISPLAY_NAMES[jepa]:>36s}" for jepa in JEPAS)]
        for row, key, scale in ROWS:
            mlp = seed_values(labels[MLP_REF], key, j, scale)
            cells = [f"[{mlp.min():.4g}, {mlp.max():.4g}]".rjust(26)]
            for jepa in JEPAS:
                v = seed_values(labels[jepa], key, j, scale)
                cells.append(f"{verdict(v, mlp)} [{v.min():.4g}, {v.max():.4g}]".rjust(36))
            lines.append(f"{row:{row_width}s}" + "".join(cells))
    return lines


def figure(split, t, labels, direct_floor, out_dir):
    """Figure 2 style, all windows: joint velocities and foot force against time over 0 to 4 s."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 1.8), sharex=True, layout="constrained")
    for ax, group in zip(axes, ["joint_vel", "force"]):
        group_panel(ax, t, labels, direct_floor, "all", group)
        ax.set_ylabel(f"median error\n[{UNITS[group]}]")
        ax.set_title(f"{PANEL_TITLES[group]}, all steps", fontsize=8)
        ax.set_xlabel("time after start state [s]")
        ax.set_xlim(0, t[-1])
    handles = legend_handles(axes)
    fig.legend(handles.values(), handles.keys(), loc="outside right center", ncol=1, frameon=False, fontsize=7)
    save(fig, out_dir, f"horizon4s_{split}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", nargs="+", action="append", required=True, metavar=("LABEL", "FOLDER"),
                        help="a label, then its rollout folders (one per seed and split); repeat for each model")
    args = parser.parse_args()
    names = [entry[0] for entry in args.label]
    if len(set(names)) != len(names):
        parser.error(f"a label is given twice: {names}")
    if any(len(entry) < 2 for entry in args.label):
        parser.error("each --label needs a label and at least one folder")
    unknown = [name for name in names if name not in DISPLAY_NAMES]
    if unknown:
        parser.error(f"labels without a display name: {unknown}; known labels: {list(DISPLAY_NAMES)}")
    if "train_mean" not in names:
        parser.error("a train_mean label is required (the reference for the * marks)")

    # Group each label's folders by split, then load and check each (label, split) with plot_rollouts.load_label.
    by_split = {}   # split -> label -> folders
    for name, *folders in args.label:
        for folder in folders:
            by_split.setdefault(split_of(folder), {}).setdefault(name, []).append(folder)
    splits = sorted(by_split, key=["train", "tuning", "test"].index)
    for split in splits:
        missing = [name for name in names if name not in by_split[split]]
        if missing:
            sys.exit(f"error: no {split} folders for {missing}")
    loaded = {split: {name: load_label(name, by_split[split][name]) for name in names} for split in splits}

    all_metas = [m for split in splits for e in loaded[split].values() for m in e["metas"]]
    Hs = {m["H"] for m in all_metas}
    if Hs != {H_REQUIRED}:
        sys.exit(f"error: all folders must have H = {H_REQUIRED}; found {sorted(Hs)}")
    datasets = {os.path.normpath(m["dataset"]) for m in all_metas}
    if len(datasets) != 1:
        sys.exit(f"error: the rollout folders use different datasets: {sorted(datasets)}")
    dataset = datasets.pop()
    for name in names:
        runs = {split: sorted(map(str, loaded[split][name]["run_dirs"])) for split in splits}
        if len({tuple(r) for r in runs.values()}) != 1:
            sys.exit(f"error: label {name} has different training runs in different splits: {runs}")

    dt, raw_dir, n_runs_checked = time_step(dataset)
    t = np.arange(1, H_REQUIRED + 1) * dt   # prediction j (index j - 1) is j rows after the start state
    print(f"dataset {dataset}, H = {H_REQUIRED}, dt = {dt:.6g} s, splits {splits}")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO_ROOT, "results", "figures", f"{stamp}_horizon4s")
    os.makedirs(out_dir)  # raises if the folder already exists: never overwrite

    text = []
    folder_lines = ["command: python scripts/horizon4s_summary.py " + " ".join(sys.argv[1:]),
                    f"dataset {dataset}, H {H_REQUIRED}, dt {dt!r} s (t column of {n_runs_checked} raw runs in "
                    f"{os.path.relpath(raw_dir, REPO_ROOT)})"]
    for split in splits:
        labels = loaded[split]
        counts = {int(m["n_windows"]) for e in labels.values() for m in e["metas"]}
        n_table1, n_windows = window_counts(dataset, split)
        if counts != {n_windows}:
            sys.exit(f"error: {split} folders have n_windows {sorted(counts)}, usable_starts gives {n_windows}")
        text += tables(split, labels, n_windows, n_table1, dt) + ["", ""]
        direct_floor, n_direct_floor = direct_force_floor(labels)
        figure(split, t, labels, direct_floor, out_dir)
        folder_lines += ["", f"{split} split: {n_windows} windows; direct models force floor: floor_*_force exactly "
                         f"equal in all {n_direct_floor} direct model folders"]
        for name, entry in labels.items():
            folder_lines.append(f"label {name} ({DISPLAY_NAMES[name]}): model {entry['model']}, "
                                f"n folders {len(entry['metrics'])}")
            folder_lines += [f"  seed {s}  {r}" for s, r in zip(entry["seeds"], entry["rollout_dirs"])]

    print("\n".join(text))
    with open(os.path.join(out_dir, "tables.txt"), "w") as f:
        f.write("\n".join(text))
    with open(os.path.join(out_dir, "folders.txt"), "w") as f:
        f.write("\n".join(folder_lines) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
