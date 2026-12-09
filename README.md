# g1-jepa

World models for a simulated Unitree G1 walking in MuJoCo, with a focus on foot contact. Two kinds of models are compared:

- Direct models, which predict the next state itself: an MLP and a transformer.
- JEPAs, which predict the next embedding of the state in a learned embedding space: one with an MLP predictor (MLP JEPA) and one with a transformer predictor (transformer JEPA).

Each rollout starts from a true state and feeds in the actions the walking policy actually took. The state has 34 numbers: pelvis height, gravity direction in the pelvis frame, pelvis linear and angular velocity, and the angles and velocities of the 12 leg joints. JEPA predictions are read back out with a small network (a probe) trained on embeddings of true states. Foot force is read from each model's predicted state or embedding with a second small network.

The training average is used as a baseline. It always predicts the average state and foot force of the training data. A model with a higher error than the training average does no better than this guess.

## Results

### Rollouts up to 4 s

At short horizons the direct models are far more accurate. Up to about 0.6 s, every direct model had a lower error than every JEPA on every part of the state, mostly because reading the state out of an embedding adds error. The direct models' errors grow much faster, though, and the comparison changes at longer horizons.

The results below are on the test split, using the 5,397 rollout windows that have 4 s of walking without a push. Seeds: 5 for each MLP, 3 for the direct transformer, 5 for the MLP JEPA and 3 for the transformer JEPA.

![Rollouts up to 4 s](docs/figures/horizon4s_test.png)

Median error against time on the test split. Solid lines are means over seeds and bands show the seed range. Dashed colored lines are each JEPA's readout floor, the error when the probe reads embeddings of the true states. The black dashed line is the same for the direct models' force readout.

**How "better" is decided.** The transformer JEPA is compared with MLP (0.003), the MLP trained with learning rate 0.003. It was the most accurate direct model at 2, 3 and 4 s. (The other MLP was trained with learning rate 0.001.) The comparison uses 10 measures:

- the error on each of the six parts of the state (height, gravity direction, linear velocity, angular velocity, joint angles, joint velocities);
- the foot force error on all steps, on contact steps (within 40 ms of a foot landing) and on other steps;
- the percentage of rollouts that left the training range, meaning at least one predicted state number (other than the vertical component of gravity direction) left the range seen in training or stopped being a finite number.

For each measure and each seed, the error is the median over the 5,397 windows of that window's error: the RMS over that part of the state in physical units, or newtons per foot for force. The transformer JEPA counts as better on a measure only if every one of its seeds has a lower value than every MLP (0.003) seed. It counts as worse if every MLP (0.003) seed is lower. Anything in between is a tie.

| | 2 s | 3 s | 4 s |
|---|---|---|---|
| Transformer JEPA better | 4 | 9 | 10 |
| Tie | 3 | 0 | 0 |
| MLP (0.003) better | 3 | 1 | 0 |

At 4 s, the transformer JEPA's errors were still 60 to 73% of the training average on every part of the state, so it was still tracking the motion. By then MLP (0.003) was above the training average on 5 of the 6 parts of the state, and 67% of its rollouts had left the training range. The MLP JEPA did not hold up the same way: at 4 s it was also above the training average on 5 of the 6 parts.

Two caveats. The training range measure favors the JEPAs somewhat, because the probe's outputs tend to stay inside that range. At 4 s, splitting errors into contact and other steps mostly sorts rollouts by where in the gait they started, so those rows say little about contact itself.

### What the JEPA encoder keeps

The JEPAs' short term error comes mostly from the probe's readout. This could mean the embedding dropped information, or that the probe can't read it back out. To separate the two without a probe, the Jacobian of each encoder was computed at 2,000 test states. The Jacobian shows how much each of the 256 embedding numbers changes when each of the 34 state numbers changes slightly. A singular value of zero means the state can change in some direction without the embedding changing at all.

![Encoder singular values](docs/figures/encoder_singular_values.png)

Each singular value divided by the largest, median over 2,000 test states.

- Near each state, the trained encoders were exactly flat along most directions of the state: about 22 of 34 for the MLP JEPA and 20 for the transformer JEPA. An untrained encoder of the same shape was flat along none.
- This comes from sparsity. At a given state, only about 11 to 13 of the 1,024 ReLU units in the encoder's last hidden layer are active.
- The ignored directions are mostly joint velocities and angular velocity, two of the parts of the state the probe read worst. For the MLP JEPA, 81% of the joint velocity directions were ignored, against 65% for a random subspace of the same size. On contact steps it was 87%, against 78% on other steps.
- An MLP JEPA trained with a smaller learning rate (0.0003) kept more units active and ignored about 15 directions instead of 22. The probe also read it more accurately on held-out runs.

So fine detail in joint and angular velocity is lost, not just hard to read. Nearby states that differ only along those directions get the same embedding. States farther apart turn on different units, so a coarser version of that information survives, which fits the probe doing much better than the training average.

## Setup
- unitree_rl_gym is cloned next to this repo (../unitree_rl_gym) at commit 276801e (Jul 25 2025). It is not pip installed.
- Environment: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Check the walking policy: `cd ../unitree_rl_gym && PYTHONPATH=$PWD python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml`

## Reproducing the results

Run these from the repo root with the environment from Setup activated.

- Rollouts up to 4 s and their summary (about 40 minutes on an RTX 3060): `bash scripts/run_horizon4s.sh`
- Encoder Jacobian analysis: `python scripts/encoder_jacobian.py`
- data/ and results/ are not in git. The dataset is built with scripts/collect_data.py, scripts/build_dataset.py and scripts/build_force.py.
