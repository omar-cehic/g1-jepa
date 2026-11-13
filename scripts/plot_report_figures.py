"""Report figures from existing rollout folders (scripts/eval_rollouts.py). Runs no model and no rollout.

Loading, checks, dt and the direct models force floor come from scripts/plot_rollouts.py (imported), so the
statistics are the same: per step, the median over windows of the per window group error (metrics.npz
median_<subset>_<group>); line = mean over seeds; band = min to max over seeds; readout floor = mean over seeds
of floor_median_<subset>_<group>, dashed, no band; train_mean = one gray dashed line; the direct models force
floor is drawn once, black dashed.

Figures (PDF and PNG, font size 8, no suptitles, colors from plot_rollouts.LABEL_COLORS):
  fig2_rollouts: 2 x 2, rows joint velocities and foot force, columns contact steps and other steps (subsets
    contact and rest). All labels except jepa_baseline_lr0.0003.
  figA1_all, figA1_contact, figA1_rest: the 8 panel layout of plot_rollouts.py, all labels, divergence rate in
    percent (diverged_frac x 100; metrics.npz has it for all windows only, so it is the same in the three).
Also prints a check table (mean over seeds) and saves it as check_table.txt, with folders.txt.

Usage: python scripts/plot_report_figures.py --label <label> <folder> ... [--label <label> <folder> ...]
  (the same --label arguments as scripts/plot_rollouts.py)
Output: results/figures/<YYYY-MM-DD_HHMMSS>_report/
"""

import argparse
import datetime
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/, for plot_rollouts
from plot_rollouts import (DIRECT_FLOOR_COLOR, DIRECT_MODELS, LABEL_COLORS, REPO_ROOT, STATE_GROUPS,  # noqa: E402
                           SUBSETS, UNITS, direct_force_floor, load_label, time_step)

DISPLAY_NAMES = {
    "mlp": "MLP (0.001)",
    "mlp_lr0.003": "MLP (0.003)",
    "transformer_world_model": "direct transformer",
    "jepa_baseline": "MLP JEPA",
    "jepa_baseline_lr0.0003": "MLP JEPA (0.0003)",
    "jepa_transformer": "transformer JEPA",
    "train_mean": "train_mean",
}
DIRECT_FLOOR_NAME = "direct models force floor"
FIG2_EXCLUDE = ["jepa_baseline_lr0.0003"]
PANEL_TITLES = {"height": "Pelvis height", "gravity": "Gravity direction", "lin_vel": "Linear velocity",
                "ang_vel": "Angular velocity", "joint_pos": "Joint angles", "joint_vel": "Joint velocities",
                "force": "Foot force"}
SUBSET_WORDS = {"contact": "contact steps", "rest": "other steps"}

plt.rcParams["font.size"] = 8


def seed_values(entry, key):
    """The metrics key of every folder of a label, stacked: (seeds, H). train_mean has one row."""
    return np.stack([m[key] for m in entry["metrics"]])


def plot_label(ax, t, name, entry, key, floor, scale=1.0):
    """Same drawing as plot_rollouts.plot_label, but with the display name as legend text and an optional scale
    (100 for percent). Line = mean over seeds, band = min to max over seeds; train_mean is one gray dashed line;
    with floor, the label's readout floor (mean over seeds) dashed in the same color, except the force floor of
    the direct models (drawn once by the caller)."""
    color, display = LABEL_COLORS[name], DISPLAY_NAMES[name]
    values = seed_values(entry, key) * scale
    if entry["model"] == "train_mean":
        ax.plot(t, values[0], color=color, linestyle="--", linewidth=1.5, label="training average")
        return
    ax.fill_between(t, values.min(axis=0), values.max(axis=0), color=color, alpha=0.2, linewidth=0)
    ax.plot(t, values.mean(axis=0), color=color, linewidth=1.5, label=display)
    if entry["model"] in DIRECT_MODELS and key.endswith("_force"):
        return
    if floor and "floor_" + key in entry["keys"]:
        floor_mean = seed_values(entry, "floor_" + key).mean(axis=0) * scale
        ax.plot(t, floor_mean, color=color, linestyle="--", linewidth=1.2, label=f"{display} readout floor")


def group_panel(ax, t, labels, direct_floor, subset, group):
    """One group panel (log y): every label, its readout floor, and for force the direct models force floor."""
    for name, entry in labels.items():
        if group != "force" or entry["has_force"]:
            plot_label(ax, t, name, entry, f"median_{subset}_{group}", floor=True)
    if group == "force" and direct_floor is not None:
        ax.plot(t, direct_floor[f"floor_median_{subset}_force"], color=DIRECT_FLOOR_COLOR, linestyle="--",
                linewidth=1.2, label=DIRECT_FLOOR_NAME)
    ax.set_yscale("log")
    ax.set_ylabel(f"median error [{UNITS[group]}]")
    ax.grid(True, which="major", alpha=0.3)


def legend_handles(axes):
    """Label text -> line, from every panel, in first seen order (some lines are only in some panels)."""
    handles = {}
    for ax in axes:
        for handle, text in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(text, handle)
    return handles


def save(fig, out_dir, name):
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def fig2(t, labels, direct_floor, out_dir):
    shown = {name: e for name, e in labels.items() if name not in FIG2_EXCLUDE}
    fig, axes = plt.subplots(2, 2, figsize=(7, 2.6), sharex=True, layout="constrained")
    for row, group in enumerate(["joint_vel", "force"]):
        for col, subset in enumerate(["contact", "rest"]):
            ax = axes[row, col]
            group_panel(ax, t, shown, direct_floor, subset, group)
            ax.set_ylabel(f"median error\n[{UNITS[group]}]")  # same words on two lines: the panels are short
            ax.set_title(f"{PANEL_TITLES[group]}, {SUBSET_WORDS[subset]}", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("time after start state [s]")
    handles = legend_handles(axes.flat)
    fig.legend(handles.values(), handles.keys(), loc="outside right center", ncol=1, frameon=False,
               fontsize=7)
    save(fig, out_dir, "fig2_rollouts")
    return list(handles)


def fig_a1(t, labels, direct_floor, subset, out_dir):
    fig, axes = plt.subplots(3, 3, figsize=(7, 8), sharex=True)
    axes = axes.flat
    groups = list(STATE_GROUPS) + ["force"]
    for ax, group in zip(axes, groups):
        group_panel(ax, t, labels, direct_floor, subset, group)
        ax.set_title(PANEL_TITLES[group])
    ax = axes[len(groups)]
    for name, entry in labels.items():
        plot_label(ax, t, name, entry, "diverged_frac", floor=False, scale=100.0)
    ax.set_title("left training range (%)")
    ax.set_ylabel("left training range (%)")
    ax.grid(True, which="major", alpha=0.3)
    for ax in axes[6:]:
        ax.set_xlabel("time after start state [s]")
    legend_ax = axes[len(groups) + 1]
    legend_ax.axis("off")
    handles = legend_handles(axes[: len(groups)])
    legend_ax.legend(handles.values(), handles.keys(), loc="center", frameon=False)
    fig.tight_layout()
    save(fig, out_dir, f"figA1_{subset}")


def check_table(t, labels, direct_floor):
    """Lines of the check table: mean over seeds at step 100 and step 1 (index j - 1)."""
    def mean(entry, key, j):
        return seed_values(entry, key)[:, j - 1].mean()

    width = max(len(d) for d in list(DISPLAY_NAMES.values()) + [DIRECT_FLOOR_NAME])
    lines = [f"a) step 100 (t = {t[99]:.2f} s), subset all, mean over seeds",
             f"   {'model':<{width}}  {'joint_vel [rad/s]':>18}  {'force [N/foot]':>15}  {'diverged [%]':>13}"]
    for name, e in labels.items():
        lines.append(f"   {DISPLAY_NAMES[name]:<{width}}  {mean(e, 'median_all_joint_vel', 100):>18.4f}  "
                     f"{mean(e, 'median_all_force', 100):>15.3f}  {100 * mean(e, 'diverged_frac', 100):>13.3f}")
    lines += ["", f"b) step 100 (t = {t[99]:.2f} s), foot force [N per foot], mean over seeds",
              f"   {'model':<{width}}  {'contact':>10}  {'rest':>10}"]
    for name, e in labels.items():
        lines.append(f"   {DISPLAY_NAMES[name]:<{width}}  {mean(e, 'median_contact_force', 100):>10.3f}  "
                     f"{mean(e, 'median_rest_force', 100):>10.3f}")
    if direct_floor is not None:
        lines.append(f"   {DIRECT_FLOOR_NAME:<{width}}  {direct_floor['floor_median_contact_force'][99]:>10.3f}  "
                     f"{direct_floor['floor_median_rest_force'][99]:>10.3f}")
    lines += ["", f"c) step 1 (t = {t[0]:.2f} s), joint_vel [rad/s], mean over seeds; ratio = contact mean / rest mean",
              f"   {'model':<{width}}  {'contact':>10}  {'rest':>10}  {'ratio':>7}"]
    for name, e in labels.items():
        contact, rest = mean(e, "median_contact_joint_vel", 1), mean(e, "median_rest_joint_vel", 1)
        lines.append(f"   {DISPLAY_NAMES[name]:<{width}}  {contact:>10.4f}  {rest:>10.4f}  {contact / rest:>7.2f}")
    if "jepa_baseline" in labels:
        floor = mean(labels["jepa_baseline"], "floor_median_contact_joint_vel", 1)
        lines.append(f"   MLP JEPA readout floor, joint_vel, contact steps, step 1: {floor:.4f}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", nargs="+", action="append", required=True, metavar=("LABEL", "FOLDER"),
                        help="a label, then its rollout folders (one per seed); repeat for each model")
    args = parser.parse_args()
    names = [entry[0] for entry in args.label]
    if len(set(names)) != len(names):
        parser.error(f"a label is given twice: {names}")
    if any(len(entry) < 2 for entry in args.label):
        parser.error("each --label needs a label and at least one folder")
    unknown = [name for name in names if name not in DISPLAY_NAMES]
    if unknown:
        parser.error(f"labels without a display name: {unknown}; known labels: {list(DISPLAY_NAMES)}")

    # Same checks as plot_rollouts.main(): one split, one dataset, one H.
    labels = {entry[0]: load_label(entry[0], entry[1:]) for entry in args.label}
    all_metas = [m for e in labels.values() for m in e["metas"]]
    splits = {m["split"] for m in all_metas}
    if len(splits) != 1:
        sys.exit(f"error: the rollout folders use different splits: {sorted(splits)}")
    datasets = {os.path.normpath(m["dataset"]) for m in all_metas}
    if len(datasets) != 1:
        sys.exit(f"error: the rollout folders use different datasets: {sorted(datasets)}")
    Hs = {m["H"] for m in all_metas}
    if len(Hs) != 1:
        sys.exit(f"error: the rollout folders have different H: {sorted(Hs)}")
    split, dataset, H = splits.pop(), datasets.pop(), Hs.pop()
    if H < 100:
        sys.exit(f"error: H = {H}, the check table needs step 100")
    dt, raw_dir, n_runs_checked = time_step(dataset)
    t = np.arange(1, H + 1) * dt  # prediction j (index j - 1) is j rows after the start state
    print(f"split {split}, dataset {dataset}, H = {H}, dt = {dt:.6g} s")
    direct_floor, n_direct_floor = direct_force_floor(labels)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO_ROOT, "results", "figures", f"{stamp}_report")
    os.makedirs(out_dir)  # raises if the folder already exists: never overwrite

    fig2_legend = fig2(t, labels, direct_floor, out_dir)
    for subset in SUBSETS:
        fig_a1(t, labels, direct_floor, subset, out_dir)

    table = [f"split {split}, dataset {dataset}", ""] + check_table(t, labels, direct_floor)
    print("\n".join(table))
    with open(os.path.join(out_dir, "check_table.txt"), "w") as f:
        f.write("\n".join(table) + "\n")
    lines = ["command: python scripts/plot_report_figures.py " + " ".join(sys.argv[1:]),
             f"split {split}, dataset {dataset}, H {H}, dt {dt!r} s "
             f"(t column of {n_runs_checked} raw runs in {os.path.relpath(raw_dir, REPO_ROOT)})",
             f"direct models force floor: floor_*_force exactly equal in all {n_direct_floor} direct model folders",
             f"fig2 legend: {fig2_legend}", ""]
    for name, entry in labels.items():
        lines.append(f"label {name} ({DISPLAY_NAMES[name]}): model {entry['model']}, "
                     f"n folders {len(entry['metrics'])}, color {LABEL_COLORS[name]}")
        lines += [f"  seed {s}  {r}" for s, r in zip(entry["seeds"], entry["rollout_dirs"])]
    with open(os.path.join(out_dir, "folders.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
