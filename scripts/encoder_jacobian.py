"""How much each JEPA encoder squashes each direction of the normalized state: singular values of its Jacobian.

Only the encoder is used, never the predictor. The MLP JEPA and the transformer JEPA have the same encoder
(make_mlp(34, 256, 1024, 3) in src/models/jepa.py); both encode one state at a time.

Encoders (EMBED_DIM 256):
  MLP JEPA, seeds 0 to 4, and transformer JEPA, seeds 0 to 2: the encoder of model.pt (load_jepa() from
    score_jepa.py), RUNS below.
  untrained, seeds 0 to 2: set_seed(seed), JEPA(256, 1024, 3), not trained (built as in readout_controls.py).

States: N_STATES states s_k of the valid transitions of the test split of DATASET (the s of pairs() in
train_jepa.py), sampled without replacement with np.random.default_rng(seed), and normalized with the train
state_mean and state_std (normalize(x, data, "state")). A state is a contact step if data["contact_step"] of
its transition (run, k) is True; the other states are "other" steps.

For each encoder and state, in float64 (the float32 weights copied into a float64 encoder):
  J = d encoder(s) / d s   (256 x 34), torch.func.vmap(torch.func.jacrev(encoder))
  sigma_1 >= ... >= sigma_34 and the right singular vectors (rows of Vh) from torch.linalg.svd(J)
  relative values sigma_k / sigma_1
  for the 5 smallest sigma_k: the group shares of the right singular vector v, sum of v_i^2 over the indices i
    of each STATE_GROUPS group (features.py). v has unit length, so the 6 shares sum to 1 (checked).
A small sigma_k / sigma_1 means the encoder (near this state) barely changes along v_k: that direction of the
normalized state is squashed compared to the strongest one.

Checks before the real numbers:
  the autograd J against a central difference J (float64, step FD_EPS in normalized units) on the first 5
  sampled states for the MLP JEPA seed 0 encoder. Relative difference per state = max |J_autograd - J_fd| /
  max |J_fd|; reported is the max over the 5 states. (The encoder is piecewise linear (ReLU), so the central
  difference is exact unless a ReLU switches inside +-FD_EPS.)
  the group shares of every weak direction sum to 1 (max deviation reported).

numbers.txt, per model type (mean over states for each seed, then mean [min, max] over seeds):
  the number of directions with sigma_k / sigma_1 < THRESHOLD, for all, contact and other steps, and how many
  of them are numerically zero (< ZERO: J has lower rank than 34 there, e.g. when few ReLUs are active);
  the mean group share of the 5 weakest directions (mean over states and the 5 directions), next to the share a
  random direction gets on average (group size / 34).

Plots (median over states of sigma_k / sigma_1 for each seed; line = mean over seeds, band = seed min to max,
log y, dashed line at THRESHOLD): relative_singular_values (all states) and relative_singular_values_contact
(two panels: contact steps, other steps).

Usage: python scripts/encoder_jacobian.py [--seed S]
Output: results/figures/<YYYY-MM-DD_HHMMSS>_encoder_jacobian/ with the two plots (pdf and png), numbers.txt,
        jacobian.npz (singular values, relative values, weak direction shares, contact labels, state rows) and
        meta.json.
"""

import argparse
import copy
import datetime
import json
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/
from eval_rollouts import DATASET  # noqa: E402  (also puts src/ on the path)
from plot_report_figures import DISPLAY_NAMES, save  # noqa: E402
from plot_rollouts import LABEL_COLORS, REPO_ROOT  # noqa: E402
from score_jepa import load_jepa  # noqa: E402
from build_dataset import git_commit  # noqa: E402
from features import STATE_GROUPS  # noqa: E402
from models.jepa import JEPA  # noqa: E402
from models.mlp import normalize  # noqa: E402
from train import set_seed  # noqa: E402

N_STATES = 2000
EMBED_DIM = 256
WIDTH = 1024
DEPTH = 3
STATE_DIM = 34
N_WEAK = 5            # the 5 smallest singular values
THRESHOLD = 0.01      # sigma_k / sigma_1 below this counts as a squashed direction
ZERO = 1e-10         # sigma_k / sigma_1 below this is zero up to float64 rounding (also counted)
FD_EPS = 1e-6         # central difference step, normalized state units
N_FD_STATES = 5
CHUNK = 100           # states per jacrev call; only affects speed and GPU memory
UNTRAINED_SEEDS = [0, 1, 2]
RUNS = {
    "jepa_baseline": [
        "results/train/2026-10-25_174542_jepa_d256_sw0.09_lr0.001_s0",
        "results/train/2026-10-25_232325_jepa_d256_sw0.09_lr0.001_s1",
        "results/train/2026-10-26_131158_jepa_d256_sw0.09_lr0.001_s2",
        "results/train/2026-11-03_104900_jepa_d256_sw0.09_lr0.001_s3",
        "results/train/2026-11-03_111054_jepa_d256_sw0.09_lr0.001_s4",
    ],
    "jepa_transformer": [
        "results/train/2026-11-03_113237_jepa_d256_sw0.09_lr0.001_tf_h10_s0",
        "results/train/2026-11-03_121433_jepa_d256_sw0.09_lr0.001_tf_h10_s1",
        "results/train/2026-11-03_125633_jepa_d256_sw0.09_lr0.001_tf_h10_s2",
    ],
}
NAMES = {"jepa_baseline": DISPLAY_NAMES["jepa_baseline"], "jepa_transformer": DISPLAY_NAMES["jepa_transformer"],
         "untrained": "untrained encoder"}
COLORS = {"jepa_baseline": LABEL_COLORS["jepa_baseline"], "jepa_transformer": LABEL_COLORS["jepa_transformer"],
          "untrained": "0.45"}
SUBSET_WORDS = {"all": "all steps", "contact": "contact steps", "other": "other steps"}

plt.rcParams["font.size"] = 8


def sample_states(data, seed):
    """N_STATES normalized test states (N, 34) float64, their contact labels (N,) and their (run, k) rows (N, 2).

    The candidates are the s_k of the valid test transitions in the order of pairs() in train_jepa.py.
    """
    runs = np.flatnonzero(data["split"] == "test")
    run_index, k_of = np.nonzero(data["valid"][runs])        # row major: the same order as pairs()
    run_of = runs[run_index]
    pick = np.sort(np.random.default_rng(seed).choice(len(run_of), N_STATES, replace=False))
    run, k = run_of[pick], k_of[pick]
    s = normalize(data["states"][run, k], data, "state")
    return s, data["contact_step"][run, k], np.stack([run, k], axis=1)


def float64_encoder(model, device):
    """A float64 copy of model.encoder on device (the float32 weights are copied exactly)."""
    return copy.deepcopy(model.encoder).to(device).double()


def jacobians(encoder, s, device):
    """J (N, 256, 34) float64 numpy: d encoder(s) / d s at each state, with vmap(jacrev)."""
    jac = torch.func.vmap(torch.func.jacrev(encoder))
    parts = []
    for start in range(0, len(s), CHUNK):
        x = torch.from_numpy(s[start:start + CHUNK]).to(device)
        parts.append(jac(x).detach().cpu().numpy())
    return np.concatenate(parts)


def finite_difference_jacobians(encoder, s, device):
    """J (N, 256, 34) float64 numpy by central differences: (f(s + eps e_i) - f(s - eps e_i)) / (2 eps)."""
    J = np.empty((len(s), EMBED_DIM, STATE_DIM))
    with torch.no_grad():
        for n in range(len(s)):
            x = torch.from_numpy(s[n]).to(device)
            for i in range(STATE_DIM):
                e = torch.zeros(STATE_DIM, dtype=torch.float64, device=device)
                e[i] = FD_EPS
                J[n, :, i] = ((encoder(x + e) - encoder(x - e)) / (2 * FD_EPS)).cpu().numpy()
    return J


def analyze(J):
    """Singular values (N, 34), relative values (N, 34) and group shares (N, N_WEAK, 6) of the N_WEAK weakest
    right singular vectors (weakest last), from torch.linalg.svd in float64."""
    _, S, Vh = torch.linalg.svd(torch.from_numpy(J), full_matrices=False)   # S descending, Vh (N, 34, 34)
    S, Vh = S.numpy(), Vh.numpy()
    weak = Vh[:, -N_WEAK:, :]                                                # (N, N_WEAK, 34) unit rows
    shares = np.stack([(weak[:, :, g] ** 2).sum(axis=2) for g in STATE_GROUPS.values()], axis=2)
    return S, S / S[:, :1], shares


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="seed of the state sample")
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = dict(np.load(os.path.join(REPO_ROOT, DATASET)))
    s, contact, rows = sample_states(data, args.seed)
    out = []

    def say(line=""):
        """Print a line and keep it for numbers.txt."""
        print(line, flush=True)
        out.append(line)

    say(f"dataset {DATASET}, test split, {N_STATES} valid states (sample seed {args.seed}), "
        f"{contact.sum()} contact steps, {(~contact).sum()} other steps, device {device}, float64")
    say()

    # the encoders: (model type, seed, folder or None, float64 encoder)
    encoders = []
    for label, run_dirs in RUNS.items():
        for seed, run_dir in enumerate(run_dirs):
            model = load_jepa(os.path.join(REPO_ROOT, run_dir), device)
            assert (model.encoder[0].in_features, model.encoder[-1].out_features) == (STATE_DIM, EMBED_DIM), run_dir
            assert model.predictor_type == ("transformer" if label == "jepa_transformer" else "mlp"), run_dir
            encoders.append((label, seed, run_dir, float64_encoder(model, device)))
    for seed in UNTRAINED_SEEDS:
        set_seed(seed)
        model = JEPA(EMBED_DIM, WIDTH, DEPTH).to(device)   # as in readout_controls.py, not trained
        model.eval()
        encoders.append(("untrained", seed, None, float64_encoder(model, device)))

    # check 1: autograd against central differences, MLP JEPA seed 0, first N_FD_STATES states
    label, seed, run_dir, encoder = encoders[0]
    J_ad = jacobians(encoder, s[:N_FD_STATES], device)
    J_fd = finite_difference_jacobians(encoder, s[:N_FD_STATES], device)
    rel_diff = (np.abs(J_ad - J_fd).max(axis=(1, 2)) / np.abs(J_fd).max(axis=(1, 2))).max()
    say(f"finite difference check ({NAMES[label]} seed {seed}, {N_FD_STATES} states, central differences, "
        f"step {FD_EPS:g}, float64):")
    say(f"   max relative difference {rel_diff:.3e}   (per state max |J_autograd - J_fd| / max |J_fd|, "
        f"max over states)")

    # all encoders
    results = {name: {"S": [], "rel": [], "shares": []} for name in NAMES}
    max_share_dev = 0.0
    for label, seed, run_dir, encoder in encoders:
        S, rel, shares = analyze(jacobians(encoder, s, device))
        assert np.isfinite(S).all() and (S[:, 0] > 0).all(), (label, seed)
        max_share_dev = max(max_share_dev, np.abs(shares.sum(axis=2) - 1).max())
        for key, value in [("S", S), ("rel", rel), ("shares", shares)]:
            results[label][key].append(value)
        print(f"   done {label} seed {seed}", flush=True)
    results = {name: {k: np.stack(v) for k, v in r.items()} for name, r in results.items()}
    say(f"group shares check: max |sum of the 6 shares - 1| over all encoders, states and weak directions "
        f"{max_share_dev:.2e}")
    assert max_share_dev < 1e-10
    say()

    in_subset = {"all": np.ones_like(contact), "contact": contact, "other": ~contact}
    width = max(len(n) for n in NAMES.values())
    say(f"directions with sigma_k / sigma_1 < {THRESHOLD:g}: mean over states per seed, then mean [min, max] "
        f"over seeds (of {STATE_DIM})")
    say(f"   {'model':<{width}}  {'seeds':>5}  " + "  ".join(f"{SUBSET_WORDS[x]:>22}" for x in in_subset))
    for name, r in results.items():
        n_small = (r["rel"] < THRESHOLD).sum(axis=2)                       # (seeds, N)
        cells = []
        for x, m in in_subset.items():
            per_seed = n_small[:, m].mean(axis=1)
            cells.append(f"{per_seed.mean():6.2f} [{per_seed.min():5.2f}, {per_seed.max():5.2f}]")
        say(f"   {NAMES[name]:<{width}}  {len(n_small):>5}  " + "  ".join(f"{c:>22}" for c in cells))
    say(f"of these, numerically zero (sigma_k / sigma_1 < {ZERO:g}), all steps:")
    for name, r in results.items():
        per_seed = (r["rel"] < ZERO).sum(axis=2).mean(axis=1)
        say(f"   {NAMES[name]:<{width}}  {per_seed.mean():6.2f} [{per_seed.min():5.2f}, {per_seed.max():5.2f}]")
    say()

    group_size = {g: sl.stop - sl.start for g, sl in STATE_GROUPS.items()}
    say(f"group shares of the {N_WEAK} weakest directions (smallest sigma_k): mean over states and the {N_WEAK} "
        f"directions per seed, then mean [min, max] over seeds; all steps")
    say(f"   {'model':<{width}}  " + "  ".join(f"{g:>20}" for g in STATE_GROUPS))
    say(f"   {'random direction':<{width}}  "
        + "  ".join(f"{group_size[g] / STATE_DIM:>20.3f}" for g in STATE_GROUPS))
    for name, r in results.items():
        per_seed = r["shares"].mean(axis=(1, 2))                          # (seeds, 6)
        say(f"   {NAMES[name]:<{width}}  " + "  ".join(
            f"{per_seed[:, i].mean():.3f} [{per_seed[:, i].min():.3f}, {per_seed[:, i].max():.3f}]"
            for i in range(len(STATE_GROUPS))))
    say(f"   random direction: group size / {STATE_DIM} (expected share of a uniformly random unit vector)")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO_ROOT, "results", "figures", f"{stamp}_encoder_jacobian")
    os.makedirs(out_dir)  # raises if the folder already exists: never overwrite

    k = np.arange(1, STATE_DIM + 1)

    def panel(ax, subset):
        for name, r in results.items():
            med = np.median(r["rel"][:, in_subset[subset]], axis=1)        # (seeds, 34)
            ax.fill_between(k, med.min(axis=0), med.max(axis=0), color=COLORS[name], alpha=0.2, linewidth=0)
            ax.plot(k, med.mean(axis=0), color=COLORS[name], linewidth=1.5,
                    label=f"{NAMES[name]} ({len(med)} seeds)")
        ax.axhline(THRESHOLD, color="black", linestyle="--", linewidth=1, label=f"{THRESHOLD:g}")
        ax.set_yscale("log")
        ax.set_xlabel("k (singular value index)")
        ax.set_xlim(1, STATE_DIM)
        ax.grid(True, which="major", alpha=0.3)

    fig, ax = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    panel(ax, "all")
    ax.set_ylabel(r"median $\sigma_k / \sigma_1$")
    ax.legend(frameon=False)
    save(fig, out_dir, "relative_singular_values")

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True, layout="constrained")
    for ax, subset in zip(axes, ["contact", "other"]):
        panel(ax, subset)
        ax.set_title(f"{SUBSET_WORDS[subset]} ({in_subset[subset].sum()} states)")
    axes[0].set_ylabel(r"median $\sigma_k / \sigma_1$")
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=4, frameon=False)
    save(fig, out_dir, "relative_singular_values_contact")

    with open(os.path.join(out_dir, "numbers.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    np.savez(os.path.join(out_dir, "jacobian.npz"), contact=contact, rows=rows,
             **{f"{name}_{key}": value for name, r in results.items() for key, value in r.items()})
    commit, dirty = git_commit()
    meta = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
        "command": "python scripts/encoder_jacobian.py " + " ".join(sys.argv[1:]),
        "dataset": DATASET,
        "split": "test",
        "n_states": N_STATES,
        "sample_seed": args.seed,
        "runs": RUNS,
        "untrained_seeds": UNTRAINED_SEEDS,
        "threshold": THRESHOLD,
        "fd_eps": FD_EPS,
        "jacobian.npz": "<model>_S (seeds, N, 34) singular values, <model>_rel sigma_k / sigma_1, <model>_shares "
                        "(seeds, N, 5, 6) group shares of the 5 weakest right singular vectors (weakest last, "
                        "groups in STATE_GROUPS order); rows (N, 2) = (run index, k); contact (N,)",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
