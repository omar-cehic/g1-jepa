"""JEPA prediction error in embedding space over a 2 s (H = 100 step) open loop rollout.

The rollout is the one scripts/eval_rollouts.py uses for --model jepa (imported, not rewritten):
jepa_rollout() -> rollout_window() with make_jepa_step(). The window starts as the true embeddings
e_{k-n+1}, ..., e_k (e = encode(normalized s), each state on its own, encode_run()), and each predicted
embedding is fed back without decoding. Prediction j (index j - 1) is e_hat_{k+j}.

Same windows as the rollout folders given: every usable window (usable_starts, H = 100, stride 1) of every run
in their split (checked: the window count equals n_windows in their meta.json).

Per window and step j = 1 .. H:
  embedding error = RMS over the embed_dim numbers of (e_hat_{k+j} - e_{k+j}),  e_{k+j} = encode(true s_{k+j})
  reference       = RMS over the embed_dim numbers of (e_k - e_{k+j}): the error of always predicting the
                    starting embedding.
Prediction j is a contact step if transition k+j-1 is (data["contact_step"][run, k+j-1]), as for the state errors.
Per seed: the median over windows in all, contact and other (rest) steps. Then mean, min and max over seeds.

Printed (and saved in numbers.txt): the std of each embedding number over the true states s_k of the valid
transitions of the split, mean over the embed_dim numbers (same definition as tuning_emb_std in log.csv);
the j = 1 sanity check against sqrt(final tuning_pred_loss) of log.csv; the medians at j = 1, 10, 50, 100.

Plot: one panel per label, x = j * dt (dt from plot_rollouts.time_step), log y, lines = mean over seeds,
bands = seed min to max. Style as fig2 of plot_report_figures.py (font 8, 7 in wide, constrained layout,
legend outside at the bottom). Colors: all black, contact tab:purple, other tab:brown, reference gray dashed.

Usage: python scripts/plot_embedding_error.py --label jepa_baseline <rollout folder> ... --label jepa_transformer ...
  (rollout folders of scripts/eval_rollouts.py --model jepa; their meta.json gives run_dir and split)
Output: results/figures/<YYYY-MM-DD_HHMMSS>_embedding_error/ with embedding_error.pdf/.png, numbers.txt,
        folders.txt.
"""

import argparse
import csv
import datetime
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/
from eval_rollouts import DATASET, encode_run, jepa_rollout, true_embeddings  # noqa: E402
from plot_report_figures import DISPLAY_NAMES, save  # noqa: E402
from plot_rollouts import REPO_ROOT, load_label, time_step  # noqa: E402
from eval.rollout import SUBSETS, usable_starts  # noqa: E402  (src/ is on the path via eval_rollouts)
from score_jepa import load_jepa  # noqa: E402

H = 100
REPORT_STEPS = [1, 10, 50, 100]
SUBSET_WORDS = {"all": "all steps", "contact": "contact steps", "rest": "other steps"}
SUBSET_COLORS = {"all": "black", "contact": "tab:purple", "rest": "tab:brown"}
REFERENCE_COLOR = "0.45"   # gray, as train_mean / training average in plot_report_figures.py
REFERENCE_NAME = "reference: starting embedding"

plt.rcParams["font.size"] = 8


def window_errors(model, data, split, device):
    """Per window errors (W, H) of the JEPA rollout and of the reference, and contact labels (W, H), for every
    usable window of every run in split, in run order. Also the true embeddings e_k of the valid transitions of
    the split (n_valid, embed_dim), for the embedding std."""
    err, ref, contact, z_valid = [], [], [], []
    for run in np.flatnonzero(data["split"] == split):
        z_run = encode_run(model, data, run, device).astype(np.float64)    # (rows, embed_dim) e of every row
        z_valid.append(z_run[:-1][data["valid"][run]])                      # e_k of the valid transitions
        starts = usable_starts(data["valid"][run], H)
        if len(starts) == 0:
            continue
        z_hat = jepa_rollout(model, data, run, starts, H, device).astype(np.float64)   # (W, H, d) e_hat_{k+j}
        z_true = true_embeddings(z_run, starts, H)                                     # (W, H, d) e_{k+j}
        z_start = z_run[starts][:, None]                                               # (W, 1, d) e_k
        err.append(np.sqrt(((z_hat - z_true) ** 2).mean(axis=2)))
        ref.append(np.sqrt(((z_start - z_true) ** 2).mean(axis=2)))
        contact.append(data["contact_step"][run, starts[:, None] + np.arange(H)])     # transition k+j-1
    return np.concatenate(err), np.concatenate(ref), np.concatenate(contact), np.concatenate(z_valid)


def subset_medians(per_window, contact):
    """{subset: (H,) median over the windows in the subset at each step j}."""
    in_subset = {"all": np.ones_like(contact), "contact": contact, "rest": ~contact}
    return {s: np.array([np.median(per_window[in_subset[s][:, j], j]) for j in range(H)]) for s in SUBSETS}


def final_tuning_pred_loss(run_dir):
    with open(os.path.join(run_dir, "log.csv"), "r") as f:
        rows = list(csv.DictReader(f))
    return float(rows[-1]["tuning_pred_loss"]), int(rows[-1]["epoch"])


def band(ax, t, values, color, label, linestyle="-"):
    """Line = mean over seeds, band = min to max over seeds (values (seeds, H))."""
    ax.fill_between(t, values.min(axis=0), values.max(axis=0), color=color, alpha=0.2, linewidth=0)
    ax.plot(t, values.mean(axis=0), color=color, linewidth=1.5, linestyle=linestyle, label=label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", nargs="+", action="append", required=True, metavar=("LABEL", "FOLDER"),
                        help="a label, then its JEPA rollout folders (one per seed); repeat for each JEPA")
    args = parser.parse_args()
    names = [entry[0] for entry in args.label]
    if len(set(names)) != len(names) or any(len(entry) < 2 for entry in args.label):
        parser.error("each --label needs a new label and at least one folder")

    np.random.seed(0)    # nothing random runs here (networks in eval mode, no sampling); set as every run does
    torch.manual_seed(0)
    labels = {entry[0]: load_label(entry[0], entry[1:]) for entry in args.label}   # checks seeds and splits
    metas = [m for e in labels.values() for m in e["metas"]]
    if {m["model"] for m in metas} != {"jepa"}:
        sys.exit("error: every rollout folder must be a --model jepa rollout")
    if {os.path.normpath(m["dataset"]) for m in metas} != {os.path.normpath(DATASET)}:
        sys.exit(f"error: every rollout folder must use {DATASET}")
    splits, n_windows = {m["split"] for m in metas}, {m["n_windows"] for m in metas}
    if len(splits) != 1 or len(n_windows) != 1 or {m["H"] for m in metas} != {H}:
        sys.exit(f"error: the folders must share one split, one window count and H = {H}")
    split, n_windows = splits.pop(), n_windows.pop()
    dt, raw_dir, n_runs_checked = time_step(DATASET)
    t = np.arange(1, H + 1) * dt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = dict(np.load(os.path.join(REPO_ROOT, DATASET)))
    out = []

    def say(line=""):
        """Print a line and keep it for numbers.txt."""
        print(line, flush=True)
        out.append(line)
    say(f"split {split}, dataset {DATASET}, H = {H}, dt = {dt:.6g} s, device {device}")
    say()

    results = {}   # label -> {"err": {subset: (seeds, H)}, "ref": {subset: (seeds, H)}}
    for name, entry in labels.items():
        per_seed = {"err": {s: [] for s in SUBSETS}, "ref": {s: [] for s in SUBSETS}}
        say(f"{DISPLAY_NAMES[name]} ({name})")
        say(f"   {'seed':>4}  {'emb std':>8}  {'j=1 median':>10}  {'j=1 RMS':>8}  "
                   f"{'sqrt(tuning_pred_loss)':>22}  {'ratio RMS/sqrt':>14}")
        for seed, run_dir in zip(entry["seeds"], entry["run_dirs"]):
            model = load_jepa(os.path.join(REPO_ROOT, run_dir), device)
            err, ref, contact, z_valid = window_errors(model, data, split, device)
            if len(err) != n_windows:
                sys.exit(f"error: {len(err)} windows, but the rollout folders have {n_windows}")
            if not (np.isfinite(err).all() and np.isfinite(ref).all()):
                sys.exit(f"error: non finite embedding error for {run_dir}")
            for key, values in [("err", err), ("ref", ref)]:
                for s, m in subset_medians(values, contact).items():
                    per_seed[key][s].append(m)
            emb_std = z_valid.std(axis=0).mean()
            rms_1 = np.sqrt((err[:, 0] ** 2).mean())   # pooled over windows and embedding numbers, like the loss
            loss, epoch = final_tuning_pred_loss(os.path.join(REPO_ROOT, run_dir))
            say(f"   {seed:>4}  {emb_std:>8.4f}  {np.median(err[:, 0]):>10.4f}  {rms_1:>8.4f}  "
                       f"{np.sqrt(loss):>22.4f}  {rms_1 / np.sqrt(loss):>14.3f}")
            del model
        say()
        results[name] = {k: {s: np.stack(v) for s, v in d.items()} for k, d in per_seed.items()}

    say(f"medians over windows, then mean [min, max] over seeds, embedding units (n windows {n_windows})")
    for name, r in results.items():
        say(f"{DISPLAY_NAMES[name]}")
        for key, word in [("err", "error"), ("ref", "reference")]:
            for s in SUBSETS:
                cells = "  ".join(f"j={j:<3} {r[key][s][:, j - 1].mean():.4f} [{r[key][s][:, j - 1].min():.4f}, "
                                  f"{r[key][s][:, j - 1].max():.4f}]" for j in REPORT_STEPS)
                say(f"   {word:<9} {SUBSET_WORDS[s]:<13} {cells}")
    say()
    say("emb std: std over the true e_k of the valid transitions of the split, mean over embedding numbers")
    say("j=1 RMS: sqrt of the mean over all windows and embedding numbers of the squared error at j = 1")
    say("sqrt(tuning_pred_loss): last epoch of log.csv (tuning split, all valid tuning transitions)")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO_ROOT, "results", "figures", f"{stamp}_embedding_error")
    os.makedirs(out_dir)  # raises if the folder already exists: never overwrite

    fig, axes = plt.subplots(1, len(results), figsize=(7, 2.8), sharex=True, sharey=True, layout="constrained",
                             squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        for s in SUBSETS:
            band(ax, t, r["err"][s], SUBSET_COLORS[s], SUBSET_WORDS[s])
        band(ax, t, r["ref"]["all"], REFERENCE_COLOR, REFERENCE_NAME, linestyle="--")
        ax.set_title(f"{DISPLAY_NAMES[name]} ({len(labels[name]['seeds'])} seeds)")
        ax.set_yscale("log")
        ax.set_xlabel("time after start state [s]")
        ax.grid(True, which="major", alpha=0.3)
    axes[0, 0].set_ylabel("median embedding error [RMS]")
    handles, texts = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=4, frameon=False)
    save(fig, out_dir, "embedding_error")

    with open(os.path.join(out_dir, "numbers.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    lines = ["command: python scripts/plot_embedding_error.py " + " ".join(sys.argv[1:]),
             f"split {split}, dataset {DATASET}, H {H}, dt {dt!r} s "
             f"(t column of {n_runs_checked} raw runs in {os.path.relpath(raw_dir, REPO_ROOT)})", ""]
    for name, entry in labels.items():
        lines.append(f"label {name} ({DISPLAY_NAMES[name]})")
        lines += [f"  seed {s}  {r}  (run {d})" for s, r, d in zip(entry["seeds"], entry["rollout_dirs"],
                                                                     entry["run_dirs"])]
    with open(os.path.join(out_dir, "folders.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
