# Phase 1 Theory and Mathematical Derivations: Frozen-Base Side Transformer

This document collects the mathematical formulations, parameter and memory
scaling laws, identifiability analyses, and statistical derivations underlying
**Phase 1**: the frozen-base ladder side-transformer (`src/ladder/`) and the P5
evaluation campaign (`eval/`, `docs/P5_REPORT.md`, `docs/SCALING_THESIS.md`).
For **Phase 2** (native-weight continual meta-learning on `Qwen3.5-4B`), see
[`docs/CONTINUAL_LEARNING_THEORY.md`](CONTINUAL_LEARNING_THEORY.md). Every
equation and numerical bound below corresponds directly to the implemented
PyTorch modules and verified empirical logs.

---

## 1. Frozen-Base Ladder Side-Transformer Architecture

Let $M$ denote a frozen causal decoder transformer with $L$ layers, residual
width $d_M$, vocabulary size $V$, final RMSNorm $\mathrm{LN}_f$, and
unembedding matrix $E_{\text{head}} \in \mathbb{R}^{V \times d_M}$. For the
studied Qwen3-4B-Instruct-2507 backbone:

$$d_M = 2560, \quad L = 36, \quad V = 151{,}936, \quad \theta_{\text{RoPE}} = 5 \times 10^6, \quad \varepsilon = 10^{-6}.$$

### 1.1 Forward Equations

Select an ordered set of $T$ residual tap indices
$\mathcal{T} = (t_1, t_2, \dots, t_T)$ with $1 \le t_1 < \dots < t_T = L$.
In the 9-tap configuration, $\mathcal{T} = (4, 8, 12, 16, 20, 24, 28, 32, 36)$.
Let $h_{t_k} \in \mathbb{R}^{N \times d_M}$ denote the detached residual stream
leaving decoder block $t_k$ for a sequence of length $N$.

Initializing the side stream at $s_0 = \mathbf{0} \in \mathbb{R}^{N \times w}$,
for each tap $k = 1, \dots, T$:

$$u_k = W_k^{\text{down}} \, \mathrm{RMSNorm}_k\!\left(\mathrm{sg}[h_{t_k}]\right), \qquad W_k^{\text{down}} \in \mathbb{R}^{w \times d_M}$$

$$s_k = \mathrm{Block}_k\!\left(s_{k-1} + u_k\right)$$

where $\mathrm{sg}[\cdot]$ is stop-gradient (`.detach()`), and each
$\mathrm{Block}_k$ is a bias-free, zero-dropout pre-norm transformer block of
width $w$ with $n_h$ causal attention heads (head dimension $d_h = w / n_h$)
and a SwiGLU MLP of inner dimension $h_{\text{mlp}}$:

$$\mathrm{SwiGLU}(x) = W_{\text{down}}\!\left(\mathrm{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x\right).$$

The side network's sole intervention is an additive residual correction
injected immediately before the frozen backbone's final normalization:

$$c = \lambda \, W^{\text{out}} \, \mathrm{RMSNorm}_{\text{out}}(s_T), \qquad W^{\text{out}} \in \mathbb{R}^{d_M \times w}$$

$$z = E_{\text{head}} \, \mathrm{LN}_f\!\left(h_L + c\right),$$

where $\lambda \in \mathbb{R}_{\ge 0}$ is an inference-time dose scalar
($\lambda = 1$ during training; $\lambda = 0$ recovers the exact frozen base).

### 1.2 FP32 RoPE Precision Invariant

Side attention uses rotary positional embeddings at head dimension $d_h = 64$
with base frequency $\theta_{\text{RoPE}}$ inherited from the backbone:

$$\omega_j = \theta_{\text{RoPE}}^{-2j / d_h}, \qquad j = 0, 1, \dots, \frac{d_h}{2} - 1.$$

While side weights run in `bfloat16`, the inverse-frequency buffer $\omega_j$
and angle products $m \cdot \omega_j$ are strictly preserved in `float32`
(`src/ladder/model.py`, `_SideAttention._apply`). At
$\theta_{\text{RoPE}} = 5 \times 10^6$ and long positions $m \sim 10^4$,
truncating $\omega_j$ to
7-bit `bfloat16` mantissa introduces severe phase error; holding $\omega_j$
and angles in `float32` eliminates phase drift before writing $\cos/\sin$ back
to `bfloat16`.

### 1.3 Exact Parameter Scaling Law

Because all linear projections in `LadderSideNet` are bias-free, the exact
linear-projection parameter count as a function of side width $w$, SwiGLU
hidden width $h$, tap count $T$, and backbone width $d_M$ is:

$$P_{\text{linear}}(w, T) = T \cdot \bigl(\underbrace{d_M w}_{W_k^{\text{down}}} + \underbrace{4 w^2}_{q, k, v, o} + \underbrace{3 w h}_{\text{SwiGLU}}\bigr) + \underbrace{w d_M}_{W^{\text{out}}}.$$

Including all RMSNorm scale vectors ($T$ tap norms of size $d_M$, $2T$
per-block norms of size $w$, and one output norm of size $w$):

$$P_{\text{norm}}(w, T) = T (d_M + 2w) + w, \qquad P_{\text{total}}(w, T) = P_{\text{linear}}(w, T) + P_{\text{norm}}(w, T).$$

Evaluating at the pinned configuration ($d_M = 2560$, $w = 768$, $n_h = 12$,
$h = 2048$, $T = 9$):

| Component | Formula | Exact Parameters |
| --- | --- | ---: |
| Tap down-projections $W^{\text{down}}$ ($9\times$) | $9 \cdot 2560 \cdot 768$ | 17,694,720 |
| Self-attention $q, k, v, o$ ($9\times$) | $9 \cdot 4 \cdot 768^2$ | 21,233,664 |
| SwiGLU MLP `gate, up, down` ($9\times$) | $9 \cdot 3 \cdot 768 \cdot 2048$ | 42,467,328 |
| Output projection $W^{\text{out}}$ | $768 \cdot 2560$ | 1,966,080 |
| **Linear subtotal** $P_{\text{linear}}(768, 9)$ | | **83,361,792** |
| RMSNorm weights $P_{\text{norm}}(768, 9)$ | $9(2560 + 1536) + 768$ | 37,632 |
| **Total trainable** $P_{\text{total}}(768, 9)$ | | **83,399,424** |

In `bfloat16`, the side network occupies $\approx 166.8\text{ MB}$ of weights
($\approx 0.67\text{ GB}$ for `fp32` AdamW optimizer moments). Its per-token
FLOPs overhead relative to the frozen 4B decoder is
$\approx 83.4\text{M} / 4.0\text{B} \approx 2.1\%$; in memory-bound
autoregressive decode, eager-mode
kernel launch overhead dominates FLOPs (measured at $+39.87\%$ wall-clock
overhead at batch 8).

Scaling table of $P_{\text{linear}}(w, T)$ at $d_M = 2560$ with $h = \frac{8}{3}w$:

| Side width $w$ ($h$) | $T = 5$ | $T = 9$ | $T = 18$ | $T = 36$ |
| --- | ---: | ---: | ---: | ---: |
| $w = 768$ ($h = 2048$) | 47.2M | **83.4M** | 164.8M | 327.5M |
| $w = 1536$ ($h = 4096$) | 165.2M | 294.1M | 584.3M | 1,164.7M |

Verified directly in `tests/test_ladder_model.py::TestRuntimeDimensionsAndScaling::test_exact_83_4m_parameter_scaling_formula_on_meta_device`.

---

## 2. Zero-Init Residual Preservation and Two-Step Gradient Bootstrap

All side-network weights except $W^{\text{out}}$ are initialized from
$\mathcal{N}_{\text{trunc}}(0, 0.02^2; [-0.04, 0.04])$, while $W^{\text{out}}$
is initialized identically to zero:

$$W^{\text{out}}_{(0)} = \mathbf{0} \in \mathbb{R}^{d_M \times w}.$$

### 2.1 Exact Identity at Step 0

At step $t = 0$, for every input token sequence $x$ and any dose $\lambda$:

$$c_{(0)} = \lambda \, \mathbf{0} \cdot \mathrm{RMSNorm}_{\text{out}}(s_T) = \mathbf{0} \implies z_{(0)}(x) = E_{\text{head}}\,\mathrm{LN}_f(h_L + \mathbf{0}) = z_{\text{base}}(x).$$

Thus $\mathrm{KL}(p_{\theta_0} \| p_M) = 0$ identically prior to the first
optimizer step, verified bitwise (`rtol=0, atol=0` in `bfloat16`) in
`tests/test_ladder_model.py`.

### 2.2 Exact Two-Step Gradient Bootstrap

Let $\tilde{s}_T = \mathrm{RMSNorm}_{\text{out}}(s_T) \in \mathbb{R}^{N \times w}$,
which is generically nonzero at $t = 0$ because the interior weights and taps
are nonzero. For any differentiable loss $\mathcal{L}(z)$ with upstream
gradient $g_c = \partial \mathcal{L} / \partial c \in \mathbb{R}^{N \times d_M}$:

1. **Step 1 ($W^{\text{out}}_{(0)} = \mathbf{0}$):**
   $$\frac{\partial \mathcal{L}}{\partial W^{\text{out}}} = \lambda \, g_c^\top \tilde{s}_T \neq \mathbf{0} \quad \text{(generically)},$$
   whereas every interior gradient factors through
   $$\frac{\partial \mathcal{L}}{\partial \tilde{s}_T} = \lambda \, g_c W^{\text{out}}_{(0)} = \mathbf{0},$$
   so all interior block parameters have **identically zero gradient** on step 1.
2. **Step 2 ($W^{\text{out}}_{(1)} \neq \mathbf{0}$):**
   Once the optimizer updates $W^{\text{out}}_{(1)} = -\eta \, \partial \mathcal{L}/\partial W^{\text{out}}$,
   $\partial \mathcal{L} / \partial \tilde{s}_T = \lambda \, g_c W^{\text{out}}_{(1)}$ is
   generically nonzero, unlocking full backpropagation through all $T$ side
   blocks while base weights remain frozen ($\mathrm{sg}[h_{t_k}]$).

This exact two-step transition is asserted by unit test in
`tests/test_ladder_model.py::TestLadderIdentity::test_interior_parameters_receive_gradient_after_the_output_gate_moves`.

### 2.3 Structural Recoverability vs. Behavioral Non-Regression

Because the frozen base weights are never updated, setting $\lambda = 0$
recovers $z_{\text{base}}(x)$ exactly at any checkpoint. However, **freezing
the backbone guarantees recoverability, not behavioral non-regression when
$\lambda > 0$**: an additive residual shift $c \neq 0$ before $\mathrm{LN}_f$
can flip a base-correct argmax prediction to an incorrect token. Moreover, for
a fixed prefix, $c$ cannot modify intermediate backbone activations or
key-value caches; it only influences subsequent backbone states indirectly
through generated tokens.

---

## 3. Training Objectives, Chunked Forward-KL Leash, and RLOO

### 3.1 Supervised Distillation with Forward-KL Leash (Arm G / P5)

Given supervised completion positions $\mathcal{M}$ within a presentation
$(x, y)$:

$$\mathcal{L}_{\text{G}}(\theta) = -\sum_{t \in \mathcal{M}} \log p_\theta(y_t \mid x, y_{<t}) + \beta \, \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \mathrm{KL}\!\left(p_\theta(\cdot \mid x, y_{<t}) \,\|\, p_M(\cdot \mid x, y_{<t})\right).$$

Forward KL $\mathrm{KL}(p_\theta \| p_M)$ penalizes placing policy mass where
the frozen base places negligible probability. In P5 continuation, eight
presentations are accumulated per optimizer step with fixed $\beta = 0.16$;
note that completion NLL is summed over each presentation's label tokens while
KL is averaged over selected positions, making raw per-step loss scale with
presentation label count (mean $242.3$ label tokens/presentation over $16{,}000$
presentations = $3{,}877{,}332$ label tokens).

For online runs (`src/ladder/rl.py::BetaController`), $\beta$ is regulated on a
40-step cadence against a target divergence $\kappa = 0.05$ nats/token with a
strict deadband $[\kappa/2,\, 1.5\kappa]$:

$$\beta_{t+1} = \begin{cases} 2\beta_t & \text{if } \overline{\mathrm{KL}}_t > 1.5\kappa, \\ \beta_t / 2 & \text{if } \overline{\mathrm{KL}}_t < \kappa/2, \\ \beta_t & \text{otherwise.} \end{cases}$$

### 3.2 Memory-Bounded Chunked KL via Activation Checkpointing

At vocabulary size $V = 151{,}936$ and sequence length $N = 4{,}096$, storing
full `fp32` log-softmax activations for backward passes requires
$B \cdot N \cdot V \cdot 4\text{ bytes} \approx 2.49\text{ GB}$ per tensor per
microbatch element. `src/ladder/rl.py::chunked_distribution_stats` partitions
the sequence axis into chunks of width $C$ (default $C = 128$) and wraps each
chunk's forward-KL accumulation in `torch.utils.checkpoint.checkpoint(...,
use_reentrant=False)`, bounding saved vocabulary-width tensors to
$B \times C \times V$ while matching unchunked gradients to `float64` machine
precision (`atol=1e-12`, verified in `tests/test_ladder_rl.py`).

### 3.3 Leave-One-Out Policy Gradient (RLOO, Arm F)

For a group $g$ of $n \ge 2$ on-policy rollouts $\{y_1, \dots, y_n\}$ on the
same task with scalar rewards $R_i$, the leave-one-out advantage is:

$$A_i = R_i - \frac{1}{n - 1} \sum_{j \in g,\, j \neq i} R_j = \frac{n}{n - 1}\!\left(R_i - \bar{R}_g\right), \qquad \bar{R}_g = \frac{1}{n}\sum_{j \in g} R_j.$$

Two exact properties follow immediately (and are unit-tested in
`tests/test_ladder_rl.py`):
1. **Zero-sum baseline:** $\sum_{i \in g} A_i = \frac{n}{n-1}\sum_{i \in g}(R_i - \bar{R}_g) = 0$.
2. **Degenerate-group skip:** If $R_1 = \dots = R_n$, then $A_i = 0\;\forall i$,
   so the group contributes zero loss and zero gradient automatically.

---

## 4. Dialect-vs-Content NLL Decomposition and Upper-Bound Proof

A critical question for any teacher-forced evaluation on agent trajectories is
whether likelihood gains merely reflect memorizing tool-call serialization
tokens (e.g. inline XML `<function=...>` openers) rather than substantive
content prediction.

### 4.1 Full 1,773-Trajectory Confirmation Accounting

Across all $1{,}773$ fresh confirmation trajectories (SWE-smith XML split,
zero overlap with the $8{,}292$ training or $436$ validation instance IDs),
containing $N_{\text{tok}} = 7{,}576{,}479$ supervised assistant tokens:

$$\mathrm{NLL}_{\text{base}} = 2{,}515{,}261\text{ nats} \quad (0.3320\text{ nats/tok}),$$
$$\mathrm{NLL}_{\text{side}} = 1{,}516{,}316\text{ nats} \quad (0.2001\text{ nats/tok}),$$
$$\Delta\mathrm{NLL} = \mathrm{NLL}_{\text{base}} - \mathrm{NLL}_{\text{side}} = 998{,}945\text{ nats} \quad (-39.7\%).$$

Token accuracy rose from $0.9249$ to $0.9377$, and deep-bucket
(`[16000,inf)`) assistant-span first-token accuracy delta was $+0.2404$
(trajectory-clustered 95% CI $[0.2324, 0.2486]$, $n = 1{,}254$ contributing
trajectories).

### 4.2 Upper Bound on Span-Opening / Format-Token Share

Let $\mathcal{O}$ be the set of all assistant-span opening tokens across the
confirmation split. Exactly $|\mathcal{O}| = 46{,}290$, representing only:

$$\frac{|\mathcal{O}|}{N_{\text{tok}}} = \frac{46{,}290}{7{,}576{,}479} = 0.611\%$$

of all scored assistant tokens. Decompose the total NLL reduction as
$\Delta\mathrm{NLL} = \Delta\mathrm{NLL}_{\mathcal{O}} + \Delta\mathrm{NLL}_{\text{content}}$.
Since $\mathrm{NLL}_{\text{side}}(t) \ge 0$, if the base model incurs an
average NLL of at most $\bar{\ell}_{\mathcal{O}}$ nats on span-opening tokens:

$$\Delta\mathrm{NLL}_{\mathcal{O}} \le |\mathcal{O}| \cdot \bar{\ell}_{\mathcal{O}}, \qquad \frac{\Delta\mathrm{NLL}_{\text{content}}}{\Delta\mathrm{NLL}} \ge 1 - \frac{|\mathcal{O}| \cdot \bar{\ell}_{\mathcal{O}}}{\Delta\mathrm{NLL}}.$$

Evaluating at two reference regimes:
- **Conservative upper bound ($\bar{\ell}_{\mathcal{O}} = 5.0\text{ nats/token}$):**
  $\Delta\mathrm{NLL}_{\mathcal{O}} \le 231{,}450\text{ nats}$ ($23.17\%$),
  yielding **$\ge 76.83\%$ ($\ge 77\%$) of total $\Delta\mathrm{NLL}$ on content tokens**.
- **Realistic estimate ($\bar{\ell}_{\mathcal{O}} = 2.0\text{ nats/token}$):**
  $\Delta\mathrm{NLL}_{\mathcal{O}} \approx 92{,}580\text{ nats}$ ($9.27\%$),
  yielding **$\approx 90.7\%$ ($\approx 91\%$) of total $\Delta\mathrm{NLL}$ on content tokens**.

Positionally, the degenerate shallow bucket `[0,1500)` — where base first-token
accuracy collapses to $3/378$ ($0.79\%$) under XML serialization while the side
network scores $378/378$ ($100\%$) — contributes only **$2.4\%$** of the
$998{,}945$-nat total $\Delta\mathrm{NLL}$, whereas the two deep buckets
`[8000,16000)` and `[16000,inf)` carry **$77.1\%$**.

### 4.3 Stratification by Training Task-Family Dialect

Stratifying the $3{,}772{,}121$ deep-bucket (`[16000,inf)`) assistant tokens
of the $1{,}773$ confirmation trajectories by the serialization dialect present
for each trajectory's `(repo | bugtype)` task family during training:

| Training dialect of task family | Trajectories | Deep tokens | Base NLL | Side NLL | Deep $\Delta\mathrm{NLL}/\text{tok}$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train_native_tool_call_only` | 720 | 1,377,583 | 401,315 | 258,691 | 0.1035 |
| `train_both_dialects` | 533 | 1,042,642 | 304,894 | 195,996 | 0.1044 |
| `train_inline_xml_only` | 263 | 655,146 | 182,680 | 118,046 | 0.0987 |
| `family_unseen_in_training` | 257 | 696,750 | 202,030 | 135,265 | **0.0958** |
| **All confirmation rows** | **1,773** | **3,772,121** | **1,090,919** | **707,999** | **0.1015** |

Task families trained exclusively under native JSON `<tool_call>` achieve
$0.1035$ nats/tok when evaluated on inline XML (above the overall mean), and
task families **never seen during training** retain
$0.0958 / 0.1015 = \mathbf{94.4\%}$ of the overall mean deep-bucket NLL gain. (This stratification
is observational because all 85 confirmation repositories appear in training
under other bug types; a full upstream XML-to-native re-serialization test was
preregistered to test scored-token invariance causally.)

---

## 5. Side-Attention Locality, KV Memory, and H1/H2 Identifiability

### 5.1 Bounded Pairwise Geometries and Reindexed Side RoPE

`src/ladder/geometry.py::SideAttentionGeometry` defines a causal key set for
absolute query index $q$ with $S$ persistent sink tokens and a recent window of
$W$ keys:

$$r(q) = \max(S,\, q - W + 1), \qquad \mathcal{K}(q) = \{0, \dots, \min(S, q+1)-1\} \cup \{r(q), \dots, q\}.$$

Under optional side-position reindexing (`reindex_side_positions=True`), key
and query rotary positions are mapped to a contiguous span $[0, S + q - r(q)]$:

$$\tilde{p}(q, k) = \begin{cases} k & \text{if } k < S, \\ S + k - r(q) & \text{if } k \ge r(q), \end{cases} \qquad \Delta\tilde{p}(q, k) = \tilde{p}(q, q) - \tilde{p}(q, k).$$

Pairwise RoPE scores are computed directly from the relative distance
$\Delta\tilde{p}(q, k)$ via exact trigonometric rotation in `float32`
(`src/ladder/model.py::_SideAttention._pairwise_rope_scores`).

### 5.2 Empirical Geometry Invariance vs. Function Disagreement

Across the full 1,773-trajectory confirmation split, deep-bucket (`[16000,inf)`)
first-token accuracy delta over the frozen base is virtually identical across
all four side-attention geometries:

| Side attention geometry | Deep-bucket $\Delta$ (1,773 traj) | Share of full-causal $\Delta$ |
| --- | ---: | ---: |
| `side_full_causal_absolute_rope` | +0.2404 | 100.0% |
| `side_recent_1500_absolute_rope` | +0.2400 | 99.8% |
| `side_sink4_recent1500_reindexed_rope` | +0.2394 | 99.6% |
| `side_recent_512_absolute_rope` | **+0.2387** | **99.3%** |

However, aggregate equality does **not** imply identical token functions. On
the 436 held-out and 624 confirmation-prefix splits (`eval/STATS.json`):
- Full-causal and recent-512 produce identical per-trajectory deep correct
  counts on only $142/219$ ($64.8\%$) and $288/432$ ($66.7\%$) of deep
  trajectories.
- By the triangle inequality on per-trajectory count differences, they disagree
  on at least $\sum_i |c_{i,\text{full}} - c_{i,512}| = 93/3{,}479$ ($2.7\%$)
  and $184/6{,}591$ ($2.8\%$) of deep spans, with signed cross-entropy gap
  $-5.1\times 10^{-5}$ and $-7.1\times 10^{-6}$ nats/tok — opposite-sign
  disagreements cancel in aggregate.

### 5.3 Retained KV-Cache and Prefill-Transient Memory Arithmetic

For Qwen3-4B (36 layers, GQA KV cache) plus the 9-layer side network ($w = 768$,
12 heads, `bfloat16`):
- **Frozen base KV cache:** $\approx 144\text{ KiB/token}$.
- **Unwindowed side KV cache:** $9 \text{ layers} \times 2\text{ (K,V)} \times 768 \times 2\text{ B} = 27{,}648\text{ B} = \mathbf{27\text{ KiB/token}}$.

Bounding the side KV cache to $W = 512$ keys therefore reduces **retained
per-token memory** by at most $27 / (144 + 27) = \mathbf{15.8\%}$ at long $L$.
Its primary operational benefit is bounding the **quadratic prefill score
transient** ($\sim 1.34\text{ MiB/token}$ on the longest stream before query
chunking) and trimming cached decode keys via `side_window=512` (verified
exact against the pairwise geometry to $0.0$ max abs diff in
`tests/test_ladder_model.py`).

### 5.4 Non-Identifiability of Locality (H1 vs. H2)

Because every evaluation arm feeds the side network taps $h_{t_k}$ computed by
running the frozen backbone over the **entire** trajectory, observing that
`recent-512` retains $99.3\%$ of `full-causal` establishes only that *long-range
side-to-side attention is unnecessary given full-context base taps*. It cannot
separate two hypotheses:

- **H1 (Local correction):** Next-action prediction only requires local recent
  context; long-range trajectory history is unnecessary.
- **H2 (Tap-carried context):** Long-range context is required, but arrives
  through the frozen backbone's residual stream taps $h_{t_k}$ rather than
  through side-network self-attention.

Separating H1 from H2 requires a single evaluation-only $2\times 2$ ablation:
`{full-context base taps, truncated-K base taps (K=2048 or 4096)} × {full-causal
side, recent-512 side}`. If deep accuracy holds under truncated base taps, H1
follows; if it collapses toward the base floor, H2 follows.

---

## 6. Statistical Methodology: Clustered Bootstrap & Replay-Seed Bias

### 6.1 Trajectory-Clustered Bootstrap Confidence Intervals

Assistant spans within a trajectory are strongly correlated (shared repository,
problem statement, and history). Let trajectory $i \in \{1, \dots, K\}$ contain
$n_i$ deep-bucket spans with $s_i$ side-correct and $b_i$ base-correct first
tokens. The pooled micro-averaged paired delta is the ratio estimator:

$$\hat{\Delta} = \frac{\sum_{i=1}^K (s_i - b_i)}{\sum_{i=1}^K n_i}.$$

`eval/analyze.py::boot_ci` and `eval/trajectory_ci.py` resample **whole
trajectories** with replacement ($B = 20{,}000$ draws in `analyze.py`,
$10{,}000$ in `trajectory_ci.py`), computing $\hat{\Delta}^{(r)}$ on each
bootstrap resample and taking empirical $2.5\%$ and $97.5\%$ quantiles. This
yields:
- 436 held-out set ($K = 219$ deep trajectories): $\hat{\Delta} = +0.2084$,
  95% CI $[0.188, 0.229]$ ($\mathrm{SE} = 0.0103$, $10.5\sigma$ above the $0.10$ floor).
- 624 confirmation prefix ($K = 432$): $\hat{\Delta} = +0.2346$,
  95% CI $[0.220, 0.249]$.
- Full 1,773 confirmation ($K = 1{,}254$): $\hat{\Delta} = +0.2404$,
  95% CI $[0.2324, 0.2486]$.

### 6.2 Exact Replay-Seed False-Positive Counterexample

Suppose $n = 77$ evaluation tasks are selected because the parent model scored
$0/8$ on them under selection seeds $\mathcal{S}_0$. Suppose a fraction
$p_{\text{live}} = 0.058$ of those tasks actually have true per-attempt solve
probability $p = 0.15$ (having scored $0/8$ by chance), while the remaining
$1 - p_{\text{live}}$ have $p = 0$.

If an evaluation erroneously **reuses** $\mathcal{S}_0$ for the parent (which
deterministically replays $0/8$ on all 77 tasks), while an *equally capable*
child model (same true $p = 0.15$ on the live subset, zero true improvement
$H_0$) induces a different seed-to-output mapping, then each task opens for the
child independently with probability:

$$q = 0.058 \cdot \left(1 - (1 - 0.15)^8\right) \approx 0.042195.$$

Under a one-sided Fisher exact test at $\alpha = 0.05$ comparing $k$ child
openings out of $77$ against $0/77$ parent openings, the rejection cutoff is
$k \ge 5$, giving a true Type-I error rate under $H_0$ of:

$$P(\text{reject} \mid H_0) = \sum_{k=5}^{77} \binom{77}{k} q^k (1 - q)^{77 - k} = \mathbf{22.52\%} \gg 5\%.$$

This exact counterexample demonstrates why post-selection evaluation **must**
use freshly offset, paired seeds disjoint from selection seeds.

---

## 7. Window-Coverage Defect and Exact `causal-prefix-v2` Fix

In the initial P5 candidate enumerator (`legacy-exact-4096`), each training
window of length $W = 4{,}096$ ending at assistant-span boundary $e$ placed its
start at $s = e - 4{,}096$ and enforced the gate $s \ge 0$. Consequently, every
assistant span terminating before absolute token $4{,}096$ produced **zero**
training candidates.

Replaying the exact Cycle-1 absorption corpus ($23$ kept wins across $13$
tasks, $274$ assistant spans, $50{,}319$ distinct assistant tokens) under the
pinned tokenizer reveals the exact structural omission:

- **Omitted spans:** $58 / 274$ ($21.2\%$), all ending before token $4{,}096$
  (max stop $4{,}044$).
- **Pre-edit vs. post-edit asymmetry:** Post-edit tokens received loss at
  $38{,}820 / 40{,}755 = \mathbf{95.3\%}$, whereas pre-edit tokens received
  loss at $4{,}189 / 9{,}564 = \mathbf{43.8\%}$ — and pre-edit investigation
  actions (`bash` + file `view`) at only $1{,}582 / 3{,}552 = \mathbf{44.5\%}$.
- **Trimming distortion:** Tail-trimming to a label budget erased $722$
  additional distinct tokens, reducing the final sorted trajectory
  (`petl-developers__petl-634 a0`) to $3$ distinct supervised tokens.

Replacing the gate with `causal-prefix-v2`, where $s = \max(0, e - 4{,}096)$
(requiring only at least one masked causal predecessor token) and trimming only
repeated `(trajectory_id, token_pos)` occurrences with multiplicity $> 1$,
raises distinct supervised token coverage from **$85.473\%$ ($43{,}009 / 50{,}319$)
to $100.000\%$ ($50{,}319 / 50{,}319$)** across all $274$ spans.

---

## 8. Evolution Strategies (ES) Isotropic Directional Floor

For Gaussian ES with population size $N$ over $d$ trainable parameters, an
isotropic random-projection gradient estimator has expected directional cosine
with the true gradient $g_{\text{true}}$ scaling as:

$$\mathbb{E}\!\left[\cos(g_{\text{ES}}, g_{\text{true}})\right] \approx \sqrt{\frac{N}{d}}, \qquad d_{\text{eff}} = N\!\left(\frac{1}{\cos^2} - 1\right).$$

Measured directly on the real `LadderSideNet` ($d = 83{,}399{,}424$ trainable
parameters) against exact autograd gradients:

| Setting | Measured $\cos(g_{\text{ES}}, g_{\text{true}})$ | Isotropic $\sqrt{N/d}$ | Implied $d_{\text{eff}}$ |
| --- | ---: | ---: | ---: |
| $N = 8,\; \sigma = 10^{-3}$ | $3.253 \times 10^{-4}$ | $3.097 \times 10^{-4}$ | $7.6 \times 10^7$ |
| $N = 32,\; \sigma = 10^{-3}$ | $6.375 \times 10^{-4}$ | $6.194 \times 10^{-4}$ | $7.9 \times 10^7$ |
| $N = 128,\; \sigma = 10^{-3}$ | $1.273 \times 10^{-3}$ | $1.239 \times 10^{-3}$ | $7.9 \times 10^7$ |
| $N = 32,\; \sigma = 3\times 10^{-4}$ | $6.379 \times 10^{-4}$ | — | $7.9 \times 10^7$ |
| $N = 32,\; \sigma = 3\times 10^{-3}$ | $6.275 \times 10^{-4}$ | — | $8.1 \times 10^7$ |
| $N = 32$ antithetic | $4.599 \times 10^{-4}$ | — | $1.5 \times 10^8$ |

The measured cosine tracks $\sqrt{N/d}$ within $3\text{–}5\%$ across a $16\times$
range of $N$ ($d_{\text{eff}} \in [0.91d, 0.97d]$), while antithetic sampling
halves the number of distinct directions at fixed evaluations. Combined with
the per-iteration cost ratio $b + N(1-b)/3$ GD steps (where $b$ is the shared
frozen-base tap-capture fraction), compute-parity ES is strictly dominated on
differentiable imitation objectives.

---

## 9. Honest Negative-Result Synthesis: Why Local NLL Did Not Lift End-to-End Solves

Despite bitwise-reproducible optimization ($587/587$ steps, $0.0$ max diff) and
a confirmed $-39.7\%$ teacher-forced NLL reduction across $7.58\text{M}$
assistant tokens, the P5 side network and its Cycle-1 self-trained child did
**not** yet demonstrate a lift in end-to-end SWE task solves (parent $0/32$,
child $0/30$ on the 4-task first look; $0$ verified solves across $15$
development and $16$ confirmation qualified outcomes in the subsequent
incomplete overnight comparison). Four quantitative diagnostics isolate the
mechanisms behind this gap:

1. **Decision-step weakness:** On structured-submit spans (the action that ends
   an episode), first-token accuracy gain was less than half the overall gain
   ($+0.106$ vs. $+0.253$ on the 436 held-out split), *despite* $3\times$
   training loss weight on submit spans.
2. **Scaffold and dialect friction:** Early live loops suffered a parser/tool
   contradiction (leaked editor calls returning `rc=2` on $190/190$ calls;
   prompt template requesting `<mswea_bash_command>` while the system parser
   required `<function=...>`), decoupling teacher-forced likelihood from
   tool-execution competence.
3. **Early-turn coverage omission:** As proven in §7, `legacy-exact-4096`
   omitted $55.5\%$ of pre-edit investigative actions (`bash`/`view`) during
   self-training absorption, training overwhelmingly on post-edit repair tokens
   ($95.3\%$) rather than bug localization.
4. **Attention-window mismatch ruled out as the hidden cause:** A 32-cell
   diagnostic ($8$ frozen trajectories $\times$ $2$ checkpoints $\times$ $2$
   attention settings, scoring the exact same $17{,}307$ assistant tokens) found
   child minus parent NLL was $+0.001680$ nats/tok under training-matched
   $4{,}096$-token windows and $+0.001584$ nats/tok under serving `recent-512`
   (interaction $-9.5\times 10^{-5}$ nats/tok) — restoring training attention did
   not uncover a hidden child advantage.

Earlier E0 continual-learning diagnostics on LoRA-adapted Qwen3-4B similarly
decomposed retention decline into **reliability dispersion rather than
knowledge erasure**: $66\text{–}72\%$ of performance drop came from tasks that
remained nonzero ($1\text{–}5/8$) while answer diversity dispersed (mode share
$0.99 \to 0.74\text{–}0.93$, distinct signatures $1.06 \to 2.74$), with only
$1.1\text{–}8.1\%$ hitting zero-pass. Taken together, these findings establish
both a clean, reproducible residual side-network substrate and the exact
measurement gap between next-token imitation and verified multi-step software
repair.
