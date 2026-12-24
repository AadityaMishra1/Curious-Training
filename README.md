# Curious-Training

Continual-learning experiments on long-horizon coding trajectories.

This repo contains the code, math, and evaluation scripts from the **frozen-base side-transformer** phase (P5): an 83.4M-parameter 9-layer side transformer (`LadderSideNet`) attached to a frozen `Qwen3-4B` backbone and trained on 8,292 coding trajectories.

Later experiments moved past side networks into direct native-weight continual learning. This release covers the self-contained side-transformer architecture, position-resolved evaluation, and P5 results.

## Architecture

`LadderSideNet` leaves the 4B backbone frozen, taps detached residual states at layers $\mathcal{T} = \{4, 8, 12, 16, 20, 24, 28, 32, 36\}$, and adds a zero-initialized correction before the final RMSNorm:

$$u_k = W_k^{\text{down}}\,\mathrm{RMSNorm}_k(\mathrm{sg}[h_{t_k}]), \qquad s_k = \mathrm{Block}_k(s_{k-1} + u_k), \qquad s_0 = \mathbf{0}$$

$$c = \lambda\, W^{\text{out}}\,\mathrm{RMSNorm}_{\text{out}}(s_T), \qquad z = E_{\text{head}}\,\mathrm{LN}_f(h_L + c)$$

- **Zero-init identity:** $W^{\text{out}}_{(0)} = \mathbf{0}$ so the model matches the base model at step 0, with gradients flowing into all interior blocks by step 2 ([`docs/THEORY_AND_DERIVATIONS.md`](docs/THEORY_AND_DERIVATIONS.md)).
- **Size:** 83,361,792 linear + 37,632 RMSNorm = **83,399,424** trainable parameters (~167 MB in `bf16`, $w = 768$, 12 heads, SwiGLU $h = 2048$).
- **Side KV window:** `side_window=512` with `fp32` RoPE ($\theta = 5 \times 10^6$).

## Summary of P5 Results

| Metric | Scope | Result |
| --- | --- | --- |
| Held-out next-token loss | 1,773 SWE-smith trajectories (7.58M assistant tokens) | **-39.7%** (CE `0.332` → `0.200`) |
| Unseen-repo transfer | 257 trajectories from unseen repos | **94.4%** of mean deep gain retained |
| Deep-context first-token acc ($\ge 16\text{k}$) | 1,254 trajectories | **+24.0 pp** (95% CI `[+23.2, +24.9]`) |
| Side-window locality | `recent-512` vs. full causal | **99.3%** of gain retained |
| End-to-end SWE solve rate | Live agent eval | **No lift over base yet** (local NLL did not transfer to task solves) |

![P5 Training Dynamics](figures/fig1_training_dynamics.png)

![Side-Attention Geometry](figures/fig6_geometry.png)

## Layout

- `src/ladder/` — `LadderSideNet`, `LadderCausalLM`, attention geometries, RLOO/chunked KL, tokenization cache
- `eval/` — multi-geometry position-resolved evaluator (`position_eval.py`), trajectory-clustered bootstrap CI (`trajectory_ci.py`), P5 analysis (`analyze.py`, `STATS.json`)
- `tests/` — 25 PyTorch CPU unit tests
- `docs/` — [`THEORY_AND_DERIVATIONS.md`](docs/THEORY_AND_DERIVATIONS.md), [`P5_REPORT.md`](docs/P5_REPORT.md), [`SCALING_THESIS.md`](docs/SCALING_THESIS.md)
- `figures/` — training, calibration, and geometry plots

## Quickstart

```bash
pip install -r requirements.txt

# Run unit tests (25 CPU tests)
PYTHONPATH=src:. python3 -m unittest discover -s tests -v

# Check trajectory-clustered bootstrap CI estimator
PYTHONPATH=src:. python3 eval/trajectory_ci.py --self-check

# Print P5 summary from STATS.json
PYTHONPATH=src:. python3 eval/analyze.py --summary-from-stats eval/STATS.json
```

```python
from ladder import LadderSideNet, LadderCausalLM

side_net = LadderSideNet(
    base_model.config,
    taps=(4, 8, 12, 16, 20, 24, 28, 32, 36),
    side_width=768,
    num_heads=12,
    mlp_hidden=2048,
)
model = LadderCausalLM(base_model, side_net, dose=1.0)
out = model(input_ids, use_cache=True, logits_to_keep=1, side_window=512)
```

## License

MIT
