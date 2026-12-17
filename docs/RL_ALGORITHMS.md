# RL algorithms: mathematical foundations

This document defines what each of the seven algorithms implements, the
objectives they optimize, and how they interact with the single common
environment. Equations are written first so implementations can be reviewed
against them. All seven now exist as independent PyTorch modules under
`python/chopstick_rl/algorithms/` and have mock-environment smoke tests; real
Unity training has not been run here.

All algorithms are implemented **independently in PyTorch**. We do not import
complete implementations from Stable-Baselines3, CleanRL or Unity ML-Agents.
Infrastructure libraries (NumPy, PyTorch, Gymnasium, TensorBoard, YAML) are fine.
The seven learners are optional reference implementations; the environment
accepts any Gymnasium-compatible agent.

## 1. Common interface

Every learner consumes the same `ChopstickEnv` (illustrative step loop):

<!-- docs-test: illustrative -->
```python
obs, info = env.reset(seed=seed)                    # obs: normalized float vector
obs, reward, terminated, truncated, info = env.step(action)
```

- Observation vector is fixed and documented in [ENVIRONMENT.md](ENVIRONMENT.md).
- Reward $r_t$ comes from one shared function in Unity; no private reward shaping
  per algorithm. Algorithm-specific *normalization* of returns is allowed but
  must be logged.
- Episodes terminate on catch, crash, out-of-bounds or unsafe contact, and
  truncate at `max_episode_steps`.
- Seeds flow into both Python RNGs and Unity's disturbance RNG.

A single algorithm may be run against the real Unity environment or an
internal "sanity" environment used only for unit tests; final comparisons must
use the real environment.

### Notation

$s_t$ state, $a_t$ action, $r_t$ reward, $\gamma$ discount, $\lambda$ GAE
parameter, $\pi_\theta$ policy, $V_\phi$ value function, $Q_\theta$ action value,
$T$ episode length, $H$ planning horizon, $G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k$.

Advantage estimate with GAE:

$$
\hat A_t = \sum_{l=0}^{T-t-1}(\gamma\lambda)^l
\bigl(r_{t+l} + \gamma V(s_{t+l+1}) - V(s_{t+l})\bigr)
$$

## 2. Action-space differences

Five algorithms use the 8-dimensional **continuous** action vector from
[PHYSICS.md](PHYSICS.md). DQN and AlphaZero use a **discretized** representation
of that same controller; they do not solve a different task.

- Default discrete representation: each of the eight controls is quantized to
  three levels — throttle $\{0, 0.5, 1\}$, gimbal/RCS/grid-fin $\{-1, 0, 1\}$ —
  giving a Cartesian grid of $3^8 = 6561$ actions.
- Ablation to document: a reduced set of ~13 composite maneuvers (hover,
  ascend, descend, pitch/yaw/roll left-right, combinations).
- Continuous actions are mapped from network outputs to the documented ranges
  by `tanh` scaling or a squashed Gaussian; the mapping is part of the algorithm
  module and is logged.

All seven optimize the same catch objective. Any difference in action granularity
is reported alongside results.

---

## 3. DQN — Deep Q-Network (value-based, model-free)

**Objective.** Approximate the optimal action value
$Q^*(s,a)=\mathbb{E}[G_t\mid s_t=s,a_t=a]$ and act greedily (with exploration).

**Bellman target and loss.**

$$
y_t = r_t + \gamma\,(1-d_t)\,\max_{a'} Q_{\bar\theta}(s_{t+1}, a')
$$

$$
\mathcal L(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim\mathcal D}
\bigl[\operatorname{Huber}(Q_\theta(s,a) - y_t)\bigr]
$$

**Required components.**

- Q-network $Q_\theta$ and frozen target network $Q_{\bar\theta}$.
- Replay buffer $\mathcal D$ with capacity from YAML; uniform sampling (no
  prioritized replay in v1).
- $\epsilon$-greedy exploration with decay schedule; greedy action = $\arg\max_a Q$.
- Periodic target sync $\bar\theta \leftarrow \theta$ (hard update every $C$ steps).
- Checkpoint saving and deterministic evaluation with $\epsilon=0$.

**Environment interaction.** One real Unity step per sampled action. Discrete
action grid as described above. The 6561-action max over $a'$ is vectorized in
PyTorch for speed.

**Known limitation.** Off-policy bootstrapping with a large discrete grid is
sample-hungry; report sample efficiency separately from continuous algorithms.

---

## 4. REINFORCE (policy-based, model-free)

**Objective.** Maximize expected return
$J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\bigl[\sum_t r_t\bigr]$.

**Policy gradient.**

$$
\nabla_\theta J = \mathbb{E}\Bigl[\sum_{t=0}^{T-1}
\nabla_\theta \log \pi_\theta(a_t\mid s_t)\, G_t\Bigr]
$$

**Policy.** Gaussian with state-dependent mean
$a_t \sim \mathcal N(\mu_\theta(s_t), \operatorname{diag}(\sigma_\theta^2))$;
outputs are squashed to the control ranges. A state-independent diagonal
$\log\sigma$ parameter is allowed; a state-dependent one is an ablation.

**Required components.**

- Complete on-policy episode trajectory collection before each update.
- Monte Carlo returns $G_t$ with optional baseline $b(s_t)$ (learned value net as
  a separate, explicitly enabled experiment).
- Advantage $G_t - b(s_t)$ to reduce variance; no bootstrapping in the pure version.
- Continuous action distribution with documented log-probability and entropy.

**Environment interaction.** One real Unity step per action; updates only at
episode boundaries. Discounted returns are computed from the Unity reward stream.

---

## 5. GRPO — Group Relative Policy Optimization (policy-based, model-free)

**Origin.** GRPO was introduced for language-model RLHF: for a prompt, sample a
*group* of $G$ completions, score them with a reward model, and optimize using
advantages computed *relative to the group* rather than a learned critic. This
removes the value network and reduces variance.

**Why this is an adaptation, not a reuse.** Token-level GRPO assumes a fixed
prompt, exchangeable sequence positions, a reward at the end of the sequence,
and discrete token log-probabilities. Rocket control has a *dynamic* state
process, time-indexed actions that are **not exchangeable**, variable-length
episodes, continuous actions, and a reward at every timestep. We therefore
adapt the group-relative idea to episodic control as follows.

**Procedure.**

1. Sample $G$ trajectories $\{\tau_i\}_{i=1}^G$ from the **same policy and the
   same seeded initial conditions** (same Unity reset seed, same wind seed).
   Comparable initial conditions are essential; otherwise the group baseline
   is meaningless.
2. Compute trajectory returns $R_i=\sum_{t=0}^{T_i-1}\gamma^t r_{i,t}$.
3. Group-relative advantage:

$$
\tilde A_i = \frac{R_i - \operatorname{mean}(\{R_j\})}
{\operatorname{std}(\{R_j\}) + \epsilon}
$$

4. Optimize a clipped surrogate with a KL penalty to a frozen reference policy
   $\pi_{\text{ref}}$ captured at the start of the group:

$$
\mathcal J(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_i}
\sum_{t=0}^{T_i-1}
\min\!\left(
\rho_{i,t}\tilde A_i,\;
\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\tilde A_i
\right)
-\beta\, \mathrm{KL}(\pi_{\text{ref}}\| \pi_\theta)
$$

where $\rho_{i,t}=\pi_\theta(a_{i,t}|s_{i,t})/\pi_{\text{ref}}(a_{i,t}|s_{i,t})$.

5. Optional **time-aligned** variant: whiten rewards *at shared timestep $t$
   across the group* instead of whitening episode returns. This only applies
   while all $G$ trajectories are still alive; document which variant is used.

**Required components.** Group generation, group-return normalization,
clipped objective, KL regularization, no critic in the base version, and an
explicit ablation comparing group return vs time-aligned advantages.

**Environment interaction.** $G$ real Unity episodes per group update. Group
rollouts are counted in `real_env_steps`, not as model steps.

---

## 6. TRPO — Trust Region Policy Optimization (actor-critic, model-free)

**Objective.** Maximize the surrogate advantage subject to a KL trust region:

$$
\max_\theta\; L(\theta)=\mathbb{E}_{t}\!\left[
\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}
\hat A_t\right]
\quad\text{s.t.}\quad
\mathbb{E}_{t}\!\left[\mathrm{KL}(
\pi_{\theta_{\text{old}}}(\cdot|s_t)\|\pi_\theta(\cdot|s_t))\right]\le\delta
$$

**Implementation requirements.**

- Actor $\pi_\theta$ (Gaussian, continuous actions) and critic $V_\phi$.
- GAE advantages $\hat A_t$; critic fitted by regression on empirical returns.
- Fisher-vector product (empirical FIM):

$$
Fv = \mathbb{E}\bigl[\nabla_\theta\log\pi_\theta(a|s)\,
(\nabla_\theta\log\pi_\theta(a|s)^\top v)\bigr]
$$

  with the standard correction if a learned standard deviation is used.
- Conjugate gradient to solve $F x = g$, where $g=\nabla_\theta L$.
- Backtracking line search: candidate $\theta_{k+1}=\theta_k+\alpha\sqrt{2\delta/(x^\top F x)}\,x$;
  halve $\alpha$ until the KL constraint is satisfied **and** the surrogate improves.

The trust region must be *verified* and logged (measured KL per update), not
assumed. A run that exceeds $\delta$ is a failed update and must be reverted.

**Environment interaction.** On-policy real Unity rollouts; one batch per update.

---

## 7. PPO — Proximal Policy Optimization (actor-critic, model-free)

**Objective.**

$$
\mathcal L^{CLIP}(\theta)=\mathbb{E}_t\Bigl[
\min\bigl(\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\varepsilon,1+\varepsilon)\hat A_t\bigr)\Bigr],
\qquad
\rho_t=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}
$$

Total loss:

$$
\mathcal L = -\mathcal L^{CLIP} + c_v\mathcal L^{V} - c_e H(\pi_\theta)
$$

with $\mathcal L^V=(V_\phi(s_t)-\hat V_t)^2$ and GAE advantages.

**Required components.** Actor and critic networks, GAE, clipped surrogate,
value loss, entropy bonus, $K$ epochs over minibatches of one rollout batch,
gradient clipping, continuous Gaussian actions.

**Environment interaction.** On-policy real Unity steps; the rollout is
collected with $\pi_{\theta_{\text{old}}}$ and reused for $K$ epochs.

---

## 8. PETS — Probabilistic Ensembles with Trajectory Sampling (model-based)

**Model.** An ensemble of $B$ probabilistic neural networks
$f_{\psi_b}(s_t,a_t)\rightarrow(\mu_b,\sigma_b)$ predicting the normalized
state difference $\Delta s$. Training uses Gaussian negative log-likelihood:

$$
\mathcal L_b = \sum_t \Bigl[
\frac{\lVert s_{t+1}-s_t-\mu_b(s_t,a_t)\rVert^2}{2\sigma_b^2}
+ \log \sigma_b \Bigr]
$$

Ensemble disagreement gives epistemic uncertainty; aleatoric uncertainty is
the predicted $\sigma$. Input normalization and output denormalization are part
of the model module.

**Planning (MPC + CEM).**

1. At state $s_t$, sample $K$ action sequences
   $\{a_{t:t+H}^{(k)}\}$ from a diagonal Gaussian CEM distribution.
2. For each sequence, roll out a trajectory of length $H$ using the learned
   ensemble: at each step select a model (e.g. random model per rollout, TS∞)
   and sample $s_{t+1}\sim\mathcal N(\mu_b,\sigma_b^2)$.
3. Score each sequence with the cumulative predicted reward
   $S^{(k)}=\sum_{h=0}^{H-1}\hat r(s_{t+h}^{(k)},a_{t+h}^{(k)})$.
4. Fit CEM to the top $K_{\text{elite}}$ sequences (mean/variance update), repeat
   for $N_{\text{CEM}}$ iterations.
5. Execute only the first action $a_t$, then replan at the next real step.

**Required components.** Ensemble training, uncertainty-aware rollout, CEM,
planning horizon, and a learned or analytically known reward predictor
(the shared reward is documented and can be evaluated in Python from predicted
states; if this proves inaccurate, learn a reward head and say so).

**Sample accounting.** Every imagined transition increments `model_sim_steps`,
never `real_env_steps`. PETS may use far fewer Unity steps while consuming far
more compute; comparisons must show both.

---

## 9. AlphaZero-inspired MCTS (neural-guided planning)

**Origin.** AlphaZero combined a policy-value network with Monte Carlo Tree
Search and self-play for deterministic, two-player, discrete board games.
Rocket catching is a single-agent continuous-control problem in a stochastic
environment. This is therefore an **adaptation**, not an unmodified AlphaZero.

**Network.** $f_\theta(s)\rightarrow(\mathbf p, v)$: a prior over a **discretized**
action set and a scalar value estimating expected return from $s$.

**Search.** Build a tree whose edges are discrete actions. Selection uses
PUCT:

$$
a^* = \arg\max_a \left[
Q(s,a) + c_{\text{puct}}\,P(s,a)\,
\frac{\sqrt{N(s)}}{1+N(s,a)}\right]
$$

- Expansion evaluates $f_\theta(s_{\text{child}})$ to get $(P, v)$.
- Backup propagates $v$ (or the realized terminal return) up the path and
  increments visit counts.
- Root Dirichlet noise and temperature control exploration.
- The environment transition is sampled from Unity or a learned model; using
  Unity inside search is expensive, so the v1 design uses a learned dynamics
  model for inner nodes and real Unity steps only at the root (documented).

**Training targets from self-generated data.**

$$
\pi_{\text{MCTS}}(s) \propto N(s,a)^{1/\tau}, \qquad z = \text{realized episode return}
$$

$$
\mathcal L(\theta) = (z - v_\theta(s))^2
- \boldsymbol\pi_{\text{MCTS}}(s)^\top \log \mathbf p_\theta(s)
+ c\lVert\theta\rVert^2
$$

**Adaptations to document.** No adversary (self-play replaced by self-generated
episodes), stochastic transitions, continuous-to-discrete action mapping,
search simulations counted separately, terminal conditions from the catching
rules rather than a win/loss game result. The full grid has 6561 actions, so
each expanded node keeps only the **top `max_children` actions by prior**
(default 32) and renormalizes their priors; this root/node candidate pruning is
the v1 widening rule. The policy target is still a full 6561-way distribution,
with zero mass on unexpanded actions.

**Sample accounting.** MCTS simulations count as `search_sim_steps`; only root
actions sent to Unity count as `real_env_steps`.

---

## 10. Shared comparison rules

| Algorithm | Category | Action space | Extra step counter |
|---|---|---|---|
| DQN | Value-based, model-free | discrete (6561) | none |
| REINFORCE | Policy-based, model-free | continuous | none |
| GRPO | Policy-based, model-free | continuous | group rollouts (real) |
| TRPO | Actor-critic, model-free | continuous | none |
| PPO | Actor-critic, model-free | continuous | none |
| PETS | Model-based | continuous | `model_sim_steps` |
| AlphaZero | Neural-guided planning | discrete | `search_sim_steps` |

Rules:

1. Never compare sample efficiency without stating which counter is used.
2. Report all seeds and variability; no "best run only".
3. Log wall-clock training time and hardware.
4. Log fuel consumption, position error and catch relative velocity from the
   shared `info` dictionary, not from algorithm-specific estimates.
5. Include the PID baseline as a non-RL reference in every comparison plot.
