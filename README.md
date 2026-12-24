# Curious-Training

**Frozen-base ladder side-transformer architecture, mathematical derivations,
and position-resolved evaluation on long-horizon software-engineering trajectories.**

This repository releases the self-contained PyTorch implementation of an
**83.4M-parameter side transformer** (`LadderSideNet` + `LadderCausalLM`)
attached to a frozen 4B decoder (`Qwen3-4B-Instruct-2507`), along with its
multi-geometry position-resolved evaluator, trajectory-clustered bootstrap
statistics, sealed P5 quantitative evidence, and honest negative-result
post-mortems.

> **Scientific honesty first:** The P5 side network achieved a
> bitwise-reproducible, confirmed **$-39.7\%$ negative log-likelihood reduction**
> across $7.58\text{M}$ held-out assistant tokens and **$+0.2404$ deep-position
> ($\ge 16\text{k}$ tokens) first-token accuracy gain** (95% CI $[0.2324, 0.2486]$).
> However, **local teacher-forced likelihood gains did not yet translate into
> end-to-end SWE task-solve lifts** in subsequent live agent evaluations. Both
> the positive representation/calibration results and the negative task-solving
> diagnostics are documented in full here.

---

## Architecture Overview

`LadderSideNet` keeps the pretrained 4B backbone strictly frozen and trains a
9-layer side transformer ($w = 768$, $12$ heads, $d_h = 64$, SwiGLU $h = 2048$,
no biases) that reads detached residual-stream taps at layers
$\mathcal{T} = \{4, 8, 12, 16, 20, 24, 28, 32, 36\}$ and injects a single
zero-initialized correction immediately before the backbone's final RMSNorm:

$$u_k = W_k^{\text{down}}\,\mathrm{RMSNorm}_k\!\left(\mathrm{sg}[h_{t_k}]\right), \qquad s_k = \mathrm{Block}_k(s_{k-1} + u_k), \qquad s_0 = \mathbf{0}$$

$$c = \lambda\, W^{\text{out}}\,\mathrm{RMSNorm}_{\text{out}}(s_T), \qquad z = E_{\text{head}}\,\mathrm{LN}_f(h_L + c)$$

- **Exact zero-init preservation:** $W^{\text{out}}_{(0)} = \mathbf{0} \implies z_{(0)}(x) \equiv z_{\text{base}}(x)$ bitwise at initialization, with a provable two-step gradient bootstrap into all interior blocks (`docs/THEORY_AND_DERIVATIONS.md` §2).
- **Exact parameter scaling:**
  $$P_{\text{linear}}(w, T) = T(d_M w + 4w^2 + 3wh) + w d_M = \mathbf{83{,}361{,}792}$$
  plus $37{,}632$ RMSNorm scale parameters $= \mathbf{83{,}399{,}424}$ total trainable parameters ($\approx 166.8\text{ MB}$ in `bfloat16`, $\approx 2.1\%$ per-token FLOPs overhead).
- **Bounded-window side KV cache & FP32 RoPE:** `side_window=512` slices the exact absolute-RoPE attention function (`0.0` max abs logit difference against the pairwise reference) while keeping RoPE inverse frequencies strictly in `float32` at $\theta = 5 \times 10^6$.

---

## Headline Results (P5 Continuation & Confirmation)

| Measurement | Split / Scope | Value | Notes |
| --- | --- | --- | --- |
| **Bitwise determinism** | Independent continuation runs | **587 / 587 steps identical** | Max $|\Delta\text{loss}| = \mathbf{0.0}$; 20/20 rehearsal steps exact |
| **Total NLL reduction** | 1,773 confirmation traj (7.58M asst tok) | **$-39.7\%$** ($2.515\text{M} \to 1.516\text{M}$ nats) | CE $0.3320 \to 0.2001$ nats/tok; token acc $0.9249 \to 0.9377$ |
| **Content-token share of $\Delta\text{NLL}$** | Upper-bound decomposition | **$\ge 76.8\%$ ($\sim 91\%$ realistic)** | Span-opening tokens are $0.611\%$ of tokens ($46{,}290 / 7.58\text{M}$) |
| **Deep-bucket $\Delta$ ($\ge 16\text{k}$ pos)** | 1,773 fresh confirmation ($n = 1{,}254$) | **$+0.2404$**, 95% CI **$[0.2324, 0.2486]$** | Trajectory-clustered bootstrap; clears $0.10$ floor by $2.4\times$ |
| **Deep-bucket $\Delta$ ($\ge 16\text{k}$ pos)** | 436 held-out validation ($n = 219$) | **$+0.2084$**, 95% CI **$[0.188, 0.229]$** | $85.0\%$ positive trajectories; $99.5\%$ CE/accuracy sign agreement |
| **Side-attention window invariance** | `recent-512` vs. `full-causal` (1,773 traj) | **$99.3\%$ retained** ($+0.2387$ vs $+0.2404$) | Geometry spread $0.0009$ on 624 prefix; H1/H2 locality still open |
| **Unseen task-family transfer** | 257 confirmation traj (unseen `repo\|bugtype`) | **$94.4\%$ of mean deep $\Delta\text{NLL}/\text{tok}$** | $0.0958$ vs $0.1015$ nats/tok overall |
| **Caveat: structured-submit step** | 436 held-out (501 submit spans) | **$+0.106$** ($0.567 \to 0.673$) | Less than half the $+0.253$ overall gain despite $3\times$ training weight |
| **Caveat: live SWE solves** | First-look (4 tasks) & overnight partial | **No verified lift over base** | Root causes: scaffold dialect conflict, early-turn window omission ($55.5\%$ pre-edit omitted), weak decision-step gain |

### Training Dynamics & Bitwise Reproducibility

![P5 Training Dynamics](figures/fig1_training_dynamics.png)

### Deep-Position Side-Attention Geometry Comparison

![Side-Attention Geometry](figures/fig6_geometry.png)

---

## Repository Guide

| Path | Description |
| --- | --- |
| [`src/ladder/model.py`](src/ladder/model.py) | Exact 83.4M `LadderSideNet` and `LadderCausalLM` wrapper (zero-init residual injection, FP32 RoPE, query-chunked prefill, exact `side_window` KV cache) |
| [`src/ladder/geometry.py`](src/ladder/geometry.py) | `SideAttentionGeometry` (causal recent-key windows, persistent sink tokens, query-relative side RoPE reindexing) |
| [`src/ladder/rl.py`](src/ladder/rl.py) | Grouped RLOO leave-one-out advantages, activation-checkpointed chunked forward/reverse KL, adaptive `BetaController` |
| [`src/ladder/window_cache.py`](src/ladder/window_cache.py) | Pickle-free `dbm` tokenization memoization keyed by corpus and tokenizer SHA-256 |
| [`eval/position_eval.py`](eval/position_eval.py) | Self-contained 5-geometry teacher-forced evaluator (`PositionResolvedRuntime`, `MetricAccumulator`, SVG curve renderer) |
| [`eval/trajectory_ci.py`](eval/trajectory_ci.py) | Standalone trajectory-clustered bootstrap 95% CI calculator (`--self-check` included) |
| [`eval/analyze.py`](eval/analyze.py) & [`eval/STATS.json`](eval/STATS.json) | P5 quantitative analysis pipeline and sealed machine-readable statistics |
| [`tests/`](tests/) | 25 PyTorch CPU unit tests covering parameter scaling, zero-init identity, 2-step gradient bootstrap, windowed KV cache exactness, RLOO/KL memory bounds, and multi-geometry evaluation |
| [`docs/THEORY_AND_DERIVATIONS.md`](docs/THEORY_AND_DERIVATIONS.md) | Full mathematical derivations: scaling laws, zero-init proof, dialect-vs-content NLL bound, H1/H2 identifiability, clustered CI & replay-seed bias proof, coverage-gate math, ES directional floor, and negative-result synthesis |
| [`docs/P5_REPORT.md`](docs/P5_REPORT.md) | Complete quantitative review of P5 training dynamics, determinism, held-out & confirmation splits, geometry, and methodological findings |
| [`docs/SCALING_THESIS.md`](docs/SCALING_THESIS.md) | Counterargument-first scaling analysis: established vs. untested claims, recurrent depth vs. consolidation, saturation axes, and pre-registered falsification experiments |
| [`figures/`](figures/) | All six publication figures (`fig1_training_dynamics.png` through `fig6_geometry.png`) |

---

## Quickstart

```bash
# Install dependencies (PyTorch >= 2.4, NumPy >= 1.26)
pip install -r requirements.txt

# 1. Run all 25 PyTorch architecture, RL/KL, geometry, and eval unit tests
PYTHONPATH=src:. python3 -m unittest discover -s tests -v

# 2. Verify the trajectory-clustered bootstrap CI estimator
PYTHONPATH=src:. python3 eval/trajectory_ci.py --self-check

# 3. Print a verified summary directly from the shipped P5 statistics
PYTHONPATH=src:. python3 eval/analyze.py --summary-from-stats eval/STATS.json
```

### Minimal PyTorch Usage

```python
from types import SimpleNamespace
import torch
from ladder import LadderSideNet, LadderCausalLM

# Example Qwen3-4B-Instruct-2507 dimensions (read from base_model.config in practice)
cfg = SimpleNamespace(
    hidden_size=2560,
    num_hidden_layers=36,
    vocab_size=151936,
    rope_theta=5_000_000.0,
    rms_norm_eps=1e-6,
)

# Instantiating on meta device verifies the exact 83,399,424 parameter layout instantaneously
with torch.device("meta"):
    side_net = LadderSideNet(
        cfg,
        taps=(4, 8, 12, 16, 20, 24, 28, 32, 36),
        side_width=768,
        num_heads=12,
        mlp_hidden=2048,
        dtype=torch.bfloat16,
    )

print(f"Total trainable params: {sum(p.numel() for p in side_net.parameters()):,}")
# Total trainable params: 83,399,424 (83,361,792 linear + 37,632 RMSNorm)
```

To wrap any Qwen-compatible HuggingFace causal LM (`model.layers`, `model.norm`, `lm_head`):

```python
ladder_lm = LadderCausalLM(frozen_base_model, side_net, dose=1.0)
out = ladder_lm(input_ids, use_cache=True, logits_to_keep=1, side_window=512)
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
