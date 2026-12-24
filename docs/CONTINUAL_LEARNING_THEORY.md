# Native-Weight Continual Meta-Learning: Theory and Derivations

This document presents the mathematical formulation, mixed-precision
mechanics, retention controls, and verified empirical readouts for **Phase 2**
(`src/native_meta/`), built on `Qwen/Qwen3.5-4B`. For **Phase 1** (the
frozen-base 83.4M ladder side transformer), see
[`docs/THEORY_AND_DERIVATIONS.md`](THEORY_AND_DERIVATIONS.md).

---

## 1. Bilevel Fast-Weight Decomposition

Partition the native language-model parameters into two disjoint sets:

- $\psi$: all persistent backbone parameters (embeddings, decoder layers
  $1, \dots, L-1$, final-layer attention and norms, and output head), stored
  and updated in `bfloat16` with Kahan-compensated AdamW.
- $w$: the three linear projections (`gate_proj`, `up_proj`, `down_proj`) of
  the terminal decoder layer's feed-forward block (`layers[-1].mlp`), held in
  `float32` during training (`src/native_meta/meta.py::prepare_fast_block`).

Each meta-training unit consists of a support experience $S$, a distinct query
task $Q$, and a retention anchor set $R$. Starting from current persistent
weights $(\psi, w)$, the inner loop performs $K \ge 1$ temporary SGD steps on
$w$ alone:

$$w^{(0)} = w, \qquad w^{(k)} = w^{(k-1)} - \alpha_k \nabla_w \mathcal{L}_S\!\left(\psi, w^{(k-1)}\right), \qquad w_{\text{adapted}} = w^{(K)}.$$

The outer meta-objective evaluates query transfer and retention at the
temporarily adapted fast block:

$$\mathcal{J}(\psi, w) = \mathcal{L}_Q\!\left(\psi, w_{\text{adapted}}(\psi, w)\right) + \lambda \, \mathcal{L}_R\!\left(\psi, w_{\text{adapted}}(\psi, w)\right).$$

After differentiating $\mathcal{J}$ through the inner step(s) and applying one
outer AdamW update to $(\psi, w)$, the temporary branch $w_{\text{adapted}}$ is
discarded; experience persists in $(\psi, w)$. During continual-learning
evaluation (`src/native_meta/adapt.py::fast_adapt`), outer meta-training is
disabled and in-place SGD steps on $w$ carry forward across fresh support
episodes with chat history and recurrent state cleared between tasks.

---

## 2. Exact Second-Order Mixed Meta-Gradient

Let $\mathcal{L}_{\text{outer}}(\psi, w') = \mathcal{L}_Q(\psi, w') + \lambda \mathcal{L}_R(\psi, w')$
evaluated at $w' = w_{\text{adapted}} = w - \alpha \nabla_w \mathcal{L}_S(\psi, w)$
for a single inner step ($K = 1$). Applying the total derivative with respect
to $(\psi, w)$:

$$\nabla_\psi \mathcal{J} = \frac{\partial \mathcal{L}_{\text{outer}}(\psi, w')}{\partial \psi} - \alpha \left(\frac{\partial^2 \mathcal{L}_S(\psi, w)}{\partial \psi \, \partial w}\right)^{\!\top} \frac{\partial \mathcal{L}_{\text{outer}}(\psi, w')}{\partial w'},$$

$$\nabla_w \mathcal{J} = \left(I - \alpha \frac{\partial^2 \mathcal{L}_S(\psi, w)}{\partial w^2}\right) \frac{\partial \mathcal{L}_{\text{outer}}(\psi, w')}{\partial w'}.$$

### 2.1 Terminal Non-Feedback Separation

Because $w$ lives in the **terminal** feed-forward block (`layers[-1].mlp`), it
never feeds back into the upstream hidden representation $h_S(\psi)$ entering
that block on the support pass. Consequently:

1. Computing $\nabla_w \mathcal{L}_S(\psi, w)$ with `create_graph=True` builds
   a second-order autograd graph only over the terminal MLP and output head
   (not through the full 36-layer backbone).
2. Backpropagating the mixed vector-Jacobian product
   $-\alpha \bigl(\partial^2 \mathcal{L}_S / \partial \psi\,\partial w\bigr)^\top g_{w'}$
   into $\psi$ requires only a **first-order** backward pass through the
   backbone layers $1, \dots, L-1$, provided support features entering
   `layers[-1].mlp` are **not** detached.
3. **Gradient-checkpointing invariant:** `src/native_meta/train.py::_configure_checkpointing`
   enables gradient checkpointing on layers $0, \dots, L-2$ and explicitly
   disables it on layer $L-1$. Checkpointing the terminal layer would recompute
   its forward using the original module parameters $w$ instead of the
   functional adapted tensor $w'$ supplied via `torch.func.functional_call`,
   silently collapsing the update to first-order.

Both the exact central finite-difference agreement (`float64`) and the nonzero
separation from first-order (`create_graph=False`) and detached-feature
(`detach_fast_input=True`) ablations are unit-tested in
`tests/test_native_meta.py`.

### 2.2 First-Order Taylor Expansion & Direct-Exposure Comparison

Expanding $\mathcal{L}_{\text{outer}}(\psi, w - \alpha g_S)$ to first order in
$\alpha$, where $g_S = \nabla_w \mathcal{L}_S$, $g_Q = \nabla_w \mathcal{L}_Q$,
and $g_R = \nabla_w \mathcal{L}_R$:

$$\mathcal{J}(\psi, w) \approx \mathcal{L}_Q(\psi, w) + \lambda \mathcal{L}_R(\psi, w) - \alpha \, (g_Q + \lambda g_R)^\top g_S.$$

With an optional direct term $\beta (\mathcal{L}_S + \mathcal{L}_Q)$ at
unadapted weights (`--beta`), the objective becomes approximately
$\beta \mathcal{L}_S + (1 + \beta)\mathcal{L}_Q + \lambda \mathcal{L}_R - \alpha (g_Q + \lambda g_R)^\top g_S$:
standard supervised training plus an inner-product gradient-alignment term on
the terminal MLP. Note also the **dose difference** against standard
support+query SFT (`sft_objective(..., query_only=False)`): ordinary SFT
computes $\mathcal{L}_S + \mathcal{L}_Q + \lambda \mathcal{L}_R$ (each lesson
enters directly twice per pass), whereas pure meta (`--beta 0`) differentiates
directly on $\mathcal{L}_Q$ once per pass. `sft_objective(..., query_only=True)`
implements the exact dose-matched control $\mathcal{L}_Q + \lambda \mathcal{L}_R$.

### 2.3 Backtracking Alpha Guard & Second-Order Diagnostics

Fixed inner step sizes can overshoot on short answer-line lessons when
$\alpha \lambda_{\max}(H_S) > 1$. `_accepted_alpha` evaluates detached trial
candidates $\alpha / 2^m$ for $m \in \{0, 1, 2, 3\}$ without graph construction
and accepts the largest step satisfying $\mathcal{L}_S(\psi, w_{\text{trial}}) < \mathcal{L}_S(\psi, w)$,
then differentiates only through the accepted $\alpha_{\text{used}}$.

`src/native_meta/second_order_probe.py` isolates the empirical magnitude of the
second-order term by differentiating identical weights with `create_graph=True`
and `create_graph=False`, accumulating streaming `float64` relative differences
$\|g_{\text{full}} - g_{\text{fo}}\|_2 / \|g_{\text{fo}}\|_2$ and cosines
separately for $\psi$ (noting the `bf16` quantization floor near $4\times 10^{-3}$)
and the `float32` fast block $w$.

### 2.4 Mixed-Precision Stability: Kahan Compensation & AdamW $\varepsilon$

Two numerical effects proved decisive at 4B scale:

1. **Kahan-compensated `bf16` AdamW + `fp32` fast-block sidecar:** At
   $\eta = 10^{-5}$, plain `bf16` AdamW rounds small updates to zero (retaining
   only ~35% of `fp32` parameter drift in `test_06b_kahan_bf16_drift_matches_fp32`),
   whereas Kahan-compensated `bf16` AdamW retains ~93%. Holding $w$ in `fp32`
   and saving `fast_block_fp32.safetensors` beside the `bf16` serving shards
   prevents small fast-block updates from vanishing across checkpoints, while
   `bf16_fast_block(model)` ensures in-process evaluations read the exact
   `bf16`-rounded serving weights.
2. **Gradient-proportional steps ($\varepsilon = 10^{-4}$ vs. $10^{-8}$):**
   With $\varepsilon = 10^{-8}$, early AdamW updates approximate
   $-\eta\,\mathrm{sign}(g)$, moving nearly every weight by $\sim \eta$
   regardless of gradient magnitude and rapidly breaking tool-calling behavior.
   Raising $\varepsilon = 10^{-4}$ (`--adam-eps 1e-4`) scales step size
   proportionally to gradient magnitude on low-gradient parameters, preserving
   agentic tool-calling at roughly one-fifth the drift.

---

## 3. KL-Anchored Retention, Drift Control, and Interpolation

### 3.1 Chunked Reference KL and Window Warm-Up

With `--retention-mode kl`, $\mathcal{L}_R$ penalizes mean full-vocabulary
reverse KL to the untouched frozen reference $p_{\text{ref}}$ on the base
model's own agent trajectories:

$$\mathcal{L}_R(\psi, w') = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \mathrm{KL}\!\left(p_{\text{ref}}(\cdot \mid x_{<t}) \,\|\, p_{(\psi, w')}(\cdot \mid x_{<t})\right).$$

To bound VRAM at $V \approx 152\text{k}$, `kl_to_reference` materializes
logits in activation-checkpointed chunks of `KL_CHUNK = 256` positions
($\approx 155\text{ MB}$ per `fp32` buffer). When long trajectories are cropped
to a retention window (`window_example`), the first `RETENTION_WARMUP = 64`
positions are masked out (`loss_mask[:, :64] = 0`) so tokens lacking their
preceding prefix are never penalized.

### 3.2 Overall vs. Turn-Opening Decision Drift (`drift.py`)

`src/native_meta/drift.py::heldout_drift` tracks two distinct KL diagnostics
against the frozen base on held-out agent trajectories:

- `drift_kl`: mean $\mathrm{KL}(p_{\text{ref}} \| p_\theta)$ across all
  supervised assistant tokens.
- `decision_kl`: mean $\mathrm{KL}(p_{\text{ref}} \| p_\theta)$ restricted to
  the first `DECISION_TOKENS = 8` tokens of each assistant turn — where tool
  selection and formatting decisions occur.

### 3.3 Linear Update Interpolation (`interpolate.py`)

Given base checkpoint $\theta_{\text{base}}$ and trained checkpoint
$\theta_{\text{ckpt}}$, `src/native_meta/interpolate.py` writes the scaled
direction $\theta(S) = \theta_{\text{base}} + S(\theta_{\text{ckpt}} - \theta_{\text{base}})$
in `float32` one safetensors shard at a time, tracing the knowledge-vs-drift
frontier from a single training run.

---

## 4. Clipped Score-Function Choice Credit

To credit acquisition choices (which experiment or source to run) without
corrupting the bilevel gradient, `src/native_meta/choice_credit.py` applies a
separate post-episode PPO-style pessimistic surrogate on the choice token
sequence $c$ given prompt $x$:

$$r(\theta) = \exp\!\left(\log p_\theta(c \mid x) - \log p_{\theta_{\text{old}}}(c \mid x)\right), \qquad A = R - \bar{R},$$

$$\mathcal{L}_{\text{choice}}(\theta) = -\min\!\bigl(r(\theta) A,\; \mathrm{clip}(r(\theta), 0.8, 1.2) A\bigr),$$

where $\bar{R}$ is the running mean of prior episode rewards. It executes as a
standalone AdamW step (`lr = 1e-6`) with gradients zeroed before and after so
it never mixes with $\nabla \mathcal{J}$. (Note: choice-policy updates were
unit-tested on CPU and disabled during the September 19 run.)

---

## 5. Verified September 19 Readout and Scientific Caveats

All scalar scores below are preserved in
[`eval/native_meta_evidence/summary.json`](../eval/native_meta_evidence/summary.json)
and [`eval/native_meta_evidence/per_case_scores.json`](../eval/native_meta_evidence/per_case_scores.json).

### 5.1 Main Readout (122 Steps, $\text{lr} = 10^{-5}$, $\varepsilon = 10^{-4}$, $\lambda = 10$, KL-Anchored)

| Metric | Base (`Qwen3.5-4B`) | Ordinary SFT (`R7`) | Bilevel Meta (`M2`) |
| --- | ---: | ---: | ---: |
| **Claim Exam B (cold, 96 cases, 16 samples/case)** | 0.495 `[0.469, 0.519]` | **0.727** `[0.656, 0.792]` | **0.650** `[0.586, 0.713]` |
| Exam B off-grid half (unseen factor values) | 0.487 | 0.758 | 0.643 |
| Dev Exam A (cold, 96 cases) | 0.497 `[0.470, 0.525]` | 0.755 `[0.692, 0.815]` | 0.692 `[0.633, 0.747]` |
| Agent panel `dev_rnd` (3 seeds, 12 runs) | 4 / 12 (7 patches) | 4 / 12 (7 patches) | 6 / 12 (10 patches) |
| Continuity panel `final_rnd` (8 tasks) | 4 / 8 (historical) | 3 / 8 (4 patches) | 3 / 8 (5 patches) |
| Held-out anchor `drift_kl` (nats/tok) | 0.000 | **0.0101** | **0.0119** |
| Turn-opening `decision_kl` (nats/tok) | 0.000 | 0.0320 | 0.0268 |
| Training compute (122 steps, 0 non-finite) | — | 2,167 GPU-s (62.9 GB peak) | 2,518 GPU-s (64.1 GB peak) |

By contrast, earlier unanchored checkpoints sat at `drift_kl = 0.44–0.84`
nats/tok and collapsed to `0/8` on agent panels.

### 5.2 Two-Topic Sequential Contrast (Opposing Rules, Zero Rehearsal)

Training Topic B sequentially after Topic A (where Topic A and Topic B have
opposing optimal learning-rate rules) without rehearsing Topic A produced
divergent behavior across two seeds on development Exam A:

- **Bilevel Meta (`M2` recipe):** reached `0.81–0.89` on Topic B while
  retaining `0.60–0.75` on Topic A (down from `0.96–0.97`).
- **Ordinary SFT (`R7` recipe):** reached `0.56–0.65` on Topic B and
  `0.50–0.68` on Topic A, initially collapsing toward a constant answer.

### 5.3 Explicit Scientific Caveats

1. **Dose confound unresolved:** Ordinary SFT (`R7`) trained directly on both
   support and query ($S + Q$, twice per lesson), whereas `M2` trained directly
   on post-adaptation query ($Q$) once per lesson with small inner step
   $\alpha = 0.001$. Whether the sequential contrast stems from the
   second-order meta-gradient or simply half the direct lesson dose requires
   the matched `--control-query-only` control, whose GPU readout is not present
   in the portable evidence bundle (`matched_query_only_control_present: false`).
2. **Scope and replication:** Results reflect one training seed per main
   checkpoint on a narrow configuration-prediction task; magnitude-bucket
   accuracy remained below majority-class reference, and `final_rnd` (`3/8` vs
   historical `4/8`) is a previously inspected continuity panel, not proof of
   improved general R&D competence.
3. **Acquisition selection:** Choice-policy updates were disabled in this cycle;
   model-selected comparisons (`0.755`) did not outperform random comparisons
   (`0.786`).
