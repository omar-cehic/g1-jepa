"""How much each JEPA encoder squashes each direction of the normalized state: singular values of its Jacobian.

Only the encoder is used, never the predictor. The MLP JEPA and the transformer JEPA have the same encoder
(make_mlp(34, 256, 1024, 3) in src/models/jepa.py); both encode one state at a time.

Encoders (EMBED_DIM 256):
  MLP JEPA (lr 0.001) seeds 0 to 4, MLP JEPA (lr 0.0003) seeds 0 to 2 and transformer JEPA seeds 0 to 2: the
    encoder of model.pt (load_jepa() from score_jepa.py), RUNS below. Each run's config.yaml must have the
    expected lr (LRS), seed and dataset.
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
  fraction of each group ignored (does not depend on the SVD's choice of basis): P = sum of v v^T over the
    right singular vectors v with sigma_k / sigma_1 < ZERO (the projection onto the zero space of J). For each
    group g, (1/|g|) sum over i in g of ||P e_i||^2 = (1/|g|) sum over i in g of P_ii, from 0 (no direction of
    the group is ignored) to 1 (the encoder does not change at all along any of the group's numbers).
    A random subspace of the same size m gives m / 34 on average for every group. sum_i P_ii = m (checked).
A small sigma_k / sigma_1 means the encoder (near this state) barely changes along v_k: that direction of the
normalized state is squashed compared to the strongest one.

Unit activity, for each encoder and hidden layer (ReLU input > 0 = active), on the N_STATES states: the median
over states of the number of active units, and the number of units active at none of them (dead).

Global neighbor check (not local like J): candidates are all valid test states. For each sampled state (query),
the candidate from a different run whose embedding is nearest (Euclidean, float64). Per group: the RMS over the
group's normalized state numbers of query - neighbor, median over queries, divided by the same median for random
pairs (each query with one random candidate from a different run, np.random.default_rng(PAIR_SEED), the same
pairs for every encoder). Near 0: the embedding keeps the group; near 1: it ignores it.

Checks before the real numbers:
  the autograd J against a central difference J (float64, step FD_EPS in normalized units) on the first 5
  sampled states for the MLP JEPA seed 0 encoder. Relative difference per state = max |J_autograd - J_fd| /
  max |J_fd|; reported is the max over the 5 states. (The encoder is piecewise linear (ReLU), so the central
  difference is exact unless a ReLU switches inside +-FD_EPS.)
  the group shares of every weak direction sum to 1 (max deviation reported).
  ignored fractions on synthetic J (random, then with the joint_vel columns set to 0, then of rank 24): expected
  all 0; 1 for joint_vel and 0 for the rest; sum over groups of |g| x fraction = 10.
  gap at ZERO: the largest sigma_k / sigma_1 counted as zero and the smallest counted as nonzero.
  neighbor check on two known embeddings: the normalized state itself, and its joint_vel numbers only.

numbers.txt, per model type (mean over states for each seed, then mean [min, max] over seeds):
  the number of directions with sigma_k / sigma_1 < THRESHOLD, for all, contact and other steps, and how many
  of them are numerically zero (< ZERO: J has lower rank than 34 there, e.g. when few ReLUs are active);
  the mean group share of the 5 weakest directions (mean over states and the 5 directions), next to the share a
  random direction gets on average (group size / 34). When the zero space has more than 5 directions, which 5
  the SVD returns is arbitrary, so these shares depend on its choice of basis; the ignored fractions do not;
  the ignored fraction of each group, for all, contact and other steps, next to the random subspace value;
  unit activity per hidden layer; the neighbor ratios per group (seed mean [min, max] of the per seed ratio).

Plots (median over states of sigma_k / sigma_1 for each seed; line = mean over seeds, band = seed min to max,
log y, dashed black line at THRESHOLD; MLP JEPA lr 0.0003 is a dashed violet line): relative_singular_values
(all states, legend below the plot) and relative_singular_values_contact (two panels: contact steps, other steps).

Usage: python scripts/encoder_jacobian.py [--seed S]
       python scripts/encoder_jacobian.py --replot results/figures/<folder>_encoder_jacobian
Output: results/figures/<YYYY-MM-DD_HHMMSS>_encoder_jacobian/ with the two plots (pdf and png), numbers.txt,
        jacobian.npz (singular values, relative values, weak direction shares, ignored fractions, unit activity,
        neighbor ratios, contact labels, state rows) and meta.json.
        With --replot: only the two plots, redrawn from <folder>/jacobian.npz (no model is loaded), and a
        meta.json naming the source folder, in results/figures/<YYYY-MM-DD_HHMMSS>_encoder_jacobian_replot/.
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
import yaml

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
QUERY_CHUNK = 500     # queries per distance matrix in the neighbor check; only affects speed and GPU memory
PAIR_SEED = 1         # random pairs of the neighbor check
UNTRAINED_SEEDS = [0, 1, 2]
RUNS = {
    "jepa_baseline": [
        "results/train/2026-10-25_174542_jepa_d256_sw0.09_lr0.001_s0",
        "results/train/2026-10-25_232325_jepa_d256_sw0.09_lr0.001_s1",
        "results/train/2026-10-26_131158_jepa_d256_sw0.09_lr0.001_s2",
        "results/train/2026-11-03_104900_jepa_d256_sw0.09_lr0.001_s3",
        "results/train/2026-11-03_111054_jepa_d256_sw0.09_lr0.001_s4",
    ],
    "jepa_baseline_lr0.0003": [
        "results/train/2026-10-25_191602_jepa_d256_sw0.09_lr0.0003_s0",
        "results/train/2026-10-25_224213_jepa_d256_sw0.09_lr0.0003_s1",
        "results/train/2026-10-26_125206_jepa_d256_sw0.09_lr0.0003_s2",
    ],
    "jepa_transformer": [
        "results/train/2026-11-03_113237_jepa_d256_sw0.09_lr0.001_tf_h10_s0",
        "results/train/2026-11-03_121433_jepa_d256_sw0.09_lr0.001_tf_h10_s1",
        "results/train/2026-11-03_125633_jepa_d256_sw0.09_lr0.001_tf_h10_s2",
    ],
}
LRS = {"jepa_baseline": 0.001, "jepa_baseline_lr0.0003": 0.0003, "jepa_transformer": 0.001}
NAMES = {**{label: DISPLAY_NAMES[label] for label in RUNS}, "untrained": "untrained encoder"}
COLORS = {**{label: LABEL_COLORS[label] for label in RUNS}, "untrained": "0.45"}
# Plots only: lr 0.0003 gets its own color and a dashed line here, because its usual green (LABEL_COLORS) is
# too close to the MLP JEPA aqua. Violet is slot 7 of the dataviz palette, not used by any other model.
COLORS["jepa_baseline_lr0.0003"] = "#6a4ce2"
LINESTYLES = {"jepa_baseline_lr0.0003": "--"}
LEGEND_NAMES = {**NAMES, "jepa_baseline_lr0.0003": "MLP JEPA, lr 0.0003"}
SUBSET_WORDS = {"all": "all steps", "contact": "contact steps", "other": "other steps"}

plt.rcParams["font.size"] = 8


def test_states(data):
    """All valid test states: normalized s_k (M, 34) float64, their run index (M,) and k (M,).

    These are the s_k of the valid test transitions in the order of pairs() in train_jepa.py.
    """
    runs = np.flatnonzero(data["split"] == "test")
    run_index, k = np.nonzero(data["valid"][runs])            # row major: the same order as pairs()
    run = runs[run_index]
    return normalize(data["states"][run, k], data, "state"), run, k


def sample_states(data, seed):
    """N_STATES of test_states(), sampled without replacement: indices into test_states() (N,), sorted."""
    n_candidates = len(test_states(data)[1])
    return np.sort(np.random.default_rng(seed).choice(n_candidates, N_STATES, replace=False))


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


def ignored_fractions(S, Vh):
    """Ignored fraction of each group (N, 6) and the zero space size m (N,), from singular values S (N, 34),
    descending, and right singular vectors Vh (N, 34, 34) (rows).

    P = sum of v v^T over the rows v of Vh with S / S_1 < ZERO, so P_ii = ||P e_i||^2 = sum of v_i^2 over them.
    The fraction of group g is the mean of P_ii over i in g.
    """
    zero = S / S[:, :1] < ZERO                                       # (N, 34) zero space directions
    p_diag = (zero[:, :, None] * Vh ** 2).sum(axis=1)                # (N, 34) P_ii
    m = zero.sum(axis=1)
    assert np.abs(p_diag.sum(axis=1) - m).max() < 1e-10              # trace P = m
    return np.stack([p_diag[:, g].mean(axis=1) for g in STATE_GROUPS.values()], axis=1), m


def analyze(J):
    """Singular values (N, 34), relative values (N, 34), group shares (N, N_WEAK, 6) of the N_WEAK weakest
    right singular vectors (weakest last) and ignored fractions (N, 6), from torch.linalg.svd in float64."""
    _, S, Vh = torch.linalg.svd(torch.from_numpy(J), full_matrices=False)   # S descending, Vh (N, 34, 34)
    S, Vh = S.numpy(), Vh.numpy()
    weak = Vh[:, -N_WEAK:, :]                                                # (N, N_WEAK, 34) unit rows
    shares = np.stack([(weak[:, :, g] ** 2).sum(axis=2) for g in STATE_GROUPS.values()], axis=2)
    return S, S / S[:, :1], shares, ignored_fractions(S, Vh)[0]


def check_ignored_fractions():
    """Ignored fractions on three synthetic J: (max error of a full rank J (all 0), max error of J with the
    joint_vel columns set to 0 (1 for joint_vel, 0 for the rest), |sum_g |g| fraction_g - 10| for rank 24)."""
    rng = np.random.default_rng(0)
    J = rng.normal(size=(3, EMBED_DIM, STATE_DIM))
    J[1][:, STATE_GROUPS["joint_vel"]] = 0
    J[2] = J[2][:, :24] @ rng.normal(size=(24, STATE_DIM))           # rank 24: zero space of size 10
    _, S, Vh = torch.linalg.svd(torch.from_numpy(J), full_matrices=False)
    fractions, m = ignored_fractions(S.numpy(), Vh.numpy())
    expected = np.array([1.0 if g == "joint_vel" else 0.0 for g in STATE_GROUPS])
    sizes = np.array([sl.stop - sl.start for sl in STATE_GROUPS.values()])
    assert list(m) == [0, 12, 10], m
    return np.abs(fractions[0]).max(), np.abs(fractions[1] - expected).max(), abs(fractions[2] @ sizes - 10)


def unit_activity(encoder, s, device):
    """Per hidden layer (3,): the median over states of the number of active units (ReLU input > 0) and the
    number of units active at none of the states (dead)."""
    x = torch.from_numpy(s).to(device)
    median_active, dead = [], []
    with torch.no_grad():
        for layer in encoder:
            if isinstance(layer, torch.nn.ReLU):
                active = (x > 0).cpu().numpy()                       # (N, width), x is the ReLU input here
                median_active.append(np.median(active.sum(axis=1)))
                dead.append((~active.any(axis=0)).sum())
            x = layer(x)
    return np.array(median_active), np.array(dead)


def embed_all(encoder, s, device):
    """encoder(s) (M, 256) float64 numpy, in batches."""
    parts = []
    with torch.no_grad():
        for start in range(0, len(s), 4096):
            parts.append(encoder(torch.from_numpy(s[start:start + 4096]).to(device)).cpu().numpy())
    return np.concatenate(parts)


def group_rms(a, b):
    """RMS over each group's numbers of a - b: (n, 6) from (n, 34) and (n, 34)."""
    return np.stack([np.sqrt(((a[:, g] - b[:, g]) ** 2).mean(axis=1)) for g in STATE_GROUPS.values()], axis=1)


def nearest_other_run(z, run, query, device):
    """For each query (indices into z), the index of the row of z from a different run with the nearest z
    (Euclidean). z (M, d) float64, run (M,)."""
    z_t, run_t = torch.from_numpy(z).to(device), torch.from_numpy(run).to(device)
    nearest = []
    for start in range(0, len(query), QUERY_CHUNK):
        q = torch.from_numpy(query[start:start + QUERY_CHUNK]).to(device)
        d = torch.cdist(z_t[q], z_t)                                 # (n, M)
        d[run_t[q][:, None] == run_t[None, :]] = float("inf")        # same run: not allowed
        nearest.append(d.argmin(dim=1).cpu().numpy())
    nearest = np.concatenate(nearest)
    assert (run[nearest] != run[query]).all()
    return nearest


def random_partners(run, query, seed):
    """For each query, one random index from a different run, np.random.default_rng(seed)."""
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(np.flatnonzero(run != run[q])) for q in query])


def neighbor_ratios(z, s_all, run, query, random_median, device):
    """Per group (6,): median over queries of group_rms(query, nearest embedding neighbor from another run),
    divided by random_median (the same median for the random pairs)."""
    nearest = nearest_other_run(z, run, query, device)
    return np.median(group_rms(s_all[query], s_all[nearest]), axis=0) / random_median


def plot_relative(rel, contact, out_dir):
    """The two relative singular value plots. rel: model name -> (seeds, N, 34) sigma_k / sigma_1;
    contact: (N,) bool."""
    in_subset = {"all": np.ones_like(contact), "contact": contact, "other": ~contact}
    k = np.arange(1, STATE_DIM + 1)

    def panel(ax, subset):
        for name, r in rel.items():
            med = np.median(r[:, in_subset[subset]], axis=1)        # (seeds, 34)
            ax.fill_between(k, med.min(axis=0), med.max(axis=0), color=COLORS[name], alpha=0.2, linewidth=0)
            ax.plot(k, med.mean(axis=0), color=COLORS[name], linewidth=1.5,
                    linestyle=LINESTYLES.get(name, "-"), label=f"{LEGEND_NAMES[name]} ({len(med)} seeds)")
        ax.axhline(THRESHOLD, color="black", linestyle="--", linewidth=1, label=f"{THRESHOLD:g}")
        ax.set_yscale("log")
        ax.set_xlabel("k (singular value index)")
        ax.set_xlim(1, STATE_DIM)
        ax.grid(True, which="major", alpha=0.3)

    fig, ax = plt.subplots(figsize=(3.5, 3.8), layout="constrained")
    panel(ax, "all")
    ax.set_ylabel(r"median $\sigma_k / \sigma_1$")
    fig.legend(loc="outside lower center", frameon=False)  # below the plot: inside, it covers the drops
    save(fig, out_dir, "relative_singular_values")

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True, layout="constrained")
    for ax, subset in zip(axes, ["contact", "other"]):
        panel(ax, subset)
        ax.set_title(f"{SUBSET_WORDS[subset]} ({in_subset[subset].sum()} states)")
    axes[0].set_ylabel(r"median $\sigma_k / \sigma_1$")
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=4, frameon=False)
    save(fig, out_dir, "relative_singular_values_contact")


def replot(src_dir):
    """Redraw the two plots from src_dir/jacobian.npz into a new folder (src_dir is not changed)."""
    data = np.load(os.path.join(src_dir, "jacobian.npz"))
    rel = {name: data[f"{name}_rel"] for name in NAMES}
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO_ROOT, "results", "figures", f"{stamp}_encoder_jacobian_replot")
    os.makedirs(out_dir)  # raises if the folder already exists: never overwrite
    plot_relative(rel, data["contact"], out_dir)
    commit, dirty = git_commit()
    meta = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
        "command": "python scripts/encoder_jacobian.py " + " ".join(sys.argv[1:]),
        "source": os.path.relpath(os.path.abspath(src_dir), REPO_ROOT),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="seed of the state sample")
    parser.add_argument("--replot", help="only redraw the plots from this encoder_jacobian folder's jacobian.npz")
    args = parser.parse_args()
    if args.replot:
        replot(args.replot)
        return
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = dict(np.load(os.path.join(REPO_ROOT, DATASET)))
    s_all, run_all, k_all = test_states(data)               # all valid test states: the neighbor candidates
    query = sample_states(data, args.seed)                   # the N_STATES sampled states, indices into s_all
    s = s_all[query]
    contact = data["contact_step"][run_all[query], k_all[query]]
    rows = np.stack([run_all[query], k_all[query]], axis=1)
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
            with open(os.path.join(REPO_ROOT, run_dir, "config.yaml"), "r") as f:
                cfg = yaml.safe_load(f)
            assert (cfg["lr"], cfg["seed"], os.path.normpath(cfg["dataset"])) == \
                (LRS[label], seed, os.path.normpath(DATASET)), (run_dir, cfg)
            model = load_jepa(os.path.join(REPO_ROOT, run_dir), device)
            assert (model.encoder[0].in_features, model.encoder[-1].out_features) == (STATE_DIM, EMBED_DIM), run_dir
            assert model.predictor_type == ("transformer" if label == "jepa_transformer" else "mlp"), run_dir
            encoders.append((label, seed, run_dir, float64_encoder(model, device)))
    for seed in UNTRAINED_SEEDS:
        set_seed(seed)
        model = JEPA(EMBED_DIM, WIDTH, DEPTH).to(device)   # as in readout_controls.py, not trained
        model.eval()
        encoders.append(("untrained", seed, None, float64_encoder(model, device)))
    say("config check: every run's config.yaml has the expected lr, seed and dataset:")
    for label, run_dirs in RUNS.items():
        say(f"   {NAMES[label]}: lr {LRS[label]:g}, seeds 0 to {len(run_dirs) - 1}")
    say()

    # check 1: autograd against central differences, MLP JEPA seed 0, first N_FD_STATES states
    label, seed, run_dir, encoder = encoders[0]
    J_ad = jacobians(encoder, s[:N_FD_STATES], device)
    J_fd = finite_difference_jacobians(encoder, s[:N_FD_STATES], device)
    rel_diff = (np.abs(J_ad - J_fd).max(axis=(1, 2)) / np.abs(J_fd).max(axis=(1, 2))).max()
    say(f"finite difference check ({NAMES[label]} seed {seed}, {N_FD_STATES} states, central differences, "
        f"step {FD_EPS:g}, float64):")
    say(f"   max relative difference {rel_diff:.3e}   (per state max |J_autograd - J_fd| / max |J_fd|, "
        f"max over states)")

    # check 2: ignored fractions on synthetic J
    err_full, err_joint_vel, err_rank = check_ignored_fractions()
    say(f"ignored fraction check (synthetic J, 256 x 34): full rank max |fraction| {err_full:.1e}; "
        f"joint_vel columns 0 max error {err_joint_vel:.1e}; rank 24 |sum_g |g| fraction - 10| {err_rank:.1e}")
    assert max(err_full, err_joint_vel, err_rank) < 1e-10

    # random pairs for the neighbor check (the same for every encoder), and check 3: two known embeddings
    partner = random_partners(run_all, query, PAIR_SEED)
    assert (run_all[partner] != run_all[query]).all()
    random_median = np.median(group_rms(s, s_all[partner]), axis=0)          # (6,)
    width = max(len(n) for n in list(NAMES.values()) + ["embedding = joint_vel only"])
    say(f"neighbor check on known embeddings (ratio per group; {len(s_all)} candidates):")
    say(f"   {'':<{width}}  " + "  ".join(f"{g:>9}" for g in STATE_GROUPS))
    say(f"   {'random pairs median RMS':<{width}}  " + "  ".join(f"{v:>9.4f}" for v in random_median))
    for word, z in [("embedding = normalized state", s_all),
                    ("embedding = joint_vel only", s_all[:, STATE_GROUPS["joint_vel"]])]:
        ratio = neighbor_ratios(z, s_all, run_all, query, random_median, device)
        say(f"   {word:<{width}}  " + "  ".join(f"{v:>9.3f}" for v in ratio))

    # all encoders
    results = {name: {"S": [], "rel": [], "shares": [], "ignored": [], "median_active": [], "dead": [],
                      "neighbor_ratio": []} for name in NAMES}
    max_share_dev = 0.0
    for label, seed, run_dir, encoder in encoders:
        S, rel, shares, ignored = analyze(jacobians(encoder, s, device))
        assert np.isfinite(S).all() and (S[:, 0] > 0).all(), (label, seed)
        max_share_dev = max(max_share_dev, np.abs(shares.sum(axis=2) - 1).max())
        median_active, dead = unit_activity(encoder, s, device)
        ratio = neighbor_ratios(embed_all(encoder, s_all, device), s_all, run_all, query, random_median, device)
        for key, value in [("S", S), ("rel", rel), ("shares", shares), ("ignored", ignored),
                           ("median_active", median_active), ("dead", dead), ("neighbor_ratio", ratio)]:
            results[label][key].append(value)
        print(f"   done {label} seed {seed}", flush=True)
    results = {name: {k: np.stack(v) for k, v in r.items()} for name, r in results.items()}
    say(f"group shares check: max |sum of the 6 shares - 1| over all encoders, states and weak directions "
        f"{max_share_dev:.2e}")
    assert max_share_dev < 1e-10
    rel_all = np.concatenate([r["rel"].ravel() for r in results.values()])
    say(f"gap at {ZERO:g}: largest sigma_k / sigma_1 counted as zero {rel_all[rel_all < ZERO].max():.2e}, "
        f"smallest counted as nonzero {rel_all[rel_all >= ZERO].min():.2e} (all encoders and states)")
    say()

    in_subset = {"all": np.ones_like(contact), "contact": contact, "other": ~contact}
    width = max(len(n) for n in NAMES.values())

    def seed_range(per_seed, fmt=".3f"):
        """'mean [min, max]' of per seed values."""
        return f"{per_seed.mean():{fmt}} [{per_seed.min():{fmt}}, {per_seed.max():{fmt}}]"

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
    say(f"   (basis dependent: the zero space has more than {N_WEAK} directions for the trained encoders)")
    say()

    say(f"fraction of each group ignored (zero space of J, sigma_k / sigma_1 < {ZERO:g}; basis independent): "
        f"mean over states per seed, then mean [min, max] over seeds")
    say(f"   random subspace = zero space size / {STATE_DIM} (the same for every group)")
    for x, m in in_subset.items():
        say(f"   {SUBSET_WORDS[x]} ({m.sum()} states)")
        say(f"   {'model':<{width}}  " + "  ".join(f"{g:>20}" for g in list(STATE_GROUPS) + ["random subspace"]))
        for name, r in results.items():
            per_seed = r["ignored"][:, m].mean(axis=1)                          # (seeds, 6)
            random_value = (r["rel"][:, m] < ZERO).sum(axis=2).mean(axis=1) / STATE_DIM
            say(f"   {NAMES[name]:<{width}}  " + "  ".join(
                f"{seed_range(per_seed[:, i]):>20}" for i in range(len(STATE_GROUPS)))
                + f"  {seed_range(random_value):>20}")
    say()

    say(f"unit activity per hidden layer (ReLU input > 0) on the {N_STATES} states: mean [min, max] over seeds "
        f"(of {WIDTH} units)")
    say(f"   {'model':<{width}}  " + "  ".join(f"{f'layer {i + 1} median active':>24}" for i in range(DEPTH))
        + "  " + "  ".join(f"{f'layer {i + 1} dead':>24}" for i in range(DEPTH)))
    for name, r in results.items():
        say(f"   {NAMES[name]:<{width}}  "
            + "  ".join(f"{seed_range(r['median_active'][:, i], '.1f'):>24}" for i in range(DEPTH)) + "  "
            + "  ".join(f"{seed_range(r['dead'][:, i], '.1f'):>24}" for i in range(DEPTH)))
    say()

    say(f"global neighbor check: median over the {N_STATES} queries of the group RMS (normalized units) between "
        f"the query and its nearest embedding from another run, / the same median for random pairs from "
        f"different runs; mean [min, max] over seeds. 0 = group kept, 1 = group ignored")
    say(f"   {'model':<{width}}  " + "  ".join(f"{g:>20}" for g in STATE_GROUPS))
    for name, r in results.items():
        say(f"   {NAMES[name]:<{width}}  " + "  ".join(
            f"{seed_range(r['neighbor_ratio'][:, i]):>20}" for i in range(len(STATE_GROUPS))))

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO_ROOT, "results", "figures", f"{stamp}_encoder_jacobian")
    os.makedirs(out_dir)  # raises if the folder already exists: never overwrite

    plot_relative({name: r["rel"] for name, r in results.items()}, contact, out_dir)

    with open(os.path.join(out_dir, "numbers.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    np.savez(os.path.join(out_dir, "jacobian.npz"), contact=contact, rows=rows, random_partner_rows=np.stack(
             [run_all[partner], k_all[partner]], axis=1), random_median=random_median,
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
        "lrs": LRS,
        "threshold": THRESHOLD,
        "zero": ZERO,
        "fd_eps": FD_EPS,
        "pair_seed": PAIR_SEED,
        "n_candidates": len(s_all),
        "jacobian.npz": "<model>_S (seeds, N, 34) singular values, <model>_rel sigma_k / sigma_1, <model>_shares "
                        "(seeds, N, 5, 6) group shares of the 5 weakest right singular vectors (weakest last), "
                        "<model>_ignored (seeds, N, 6) ignored fractions, <model>_median_active and <model>_dead "
                        "(seeds, 3) per hidden layer, <model>_neighbor_ratio (seeds, 6); groups in STATE_GROUPS "
                        "order; rows (N, 2) = (run index, k); contact (N,); random_partner_rows (N, 2); "
                        "random_median (6,) median group RMS of the random pairs",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
