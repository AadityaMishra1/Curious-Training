# Curious-Training

Continual learning and bilevel meta-gradient experiments on coding agents,
covering native fast-weight meta-updates (`Qwen3.5-4B`) and a frozen-base
side transformer (`Qwen3-4B`).

## Phase 2 — Native-Weight Continual Meta-Learning (`src/native_meta/`)

Split weights into persistent backbone $\psi$ (`bf16`, Kahan-compensated AdamW)
and terminal fast FFN block $w$ (`fp32` `layers[-1].mlp`), then differentiate
query and KL-anchored retention losses through a temporary inner SGD step:

$$w_{\text{adapted}} = w - \alpha \nabla_w \mathcal{L}_S(\psi, w), \qquad \mathcal{J}(\psi, w) = \mathcal{L}_Q(\psi, w_{\text{adapted}}) + \lambda \, \mathcal{L}_R(\psi, w_{\text{adapted}})$$

With full-vocabulary KL anchoring ($\lambda = 10$, $\varepsilon = 10^{-4}$),
cold Exam B accuracy rose from `0.495` (base) to `0.727` (ordinary SFT `R7`)
and `0.650` (meta `M2`) while keeping held-out drift at `0.010–0.012` nats/tok
and preserving agent operation (`4/12` base, `4/12` R7, `6/12` M2 on `dev_rnd`).
Caveat: `R7` trained directly on $S+Q$ while `M2` trained directly on $Q$ after
adaptation, so dose vs. second-order mechanism remains unresolved pending the
matched `--control-query-only` control (see `docs/CONTINUAL_LEARNING_THEORY.md`).

## Phase 1 — Frozen-Base Side Transformer (`src/ladder/`)

A trainable 83.4M side transformer ($P_{\text{linear}} = T(d_M w + 4w^2 + 3wh) + w d_M = 83{,}361{,}792$;
$83{,}399{,}424$ with RMSNorms) reads 9 detached residual taps from frozen
`Qwen3-4B` and adds a zero-initialized correction before final normalization:

$$u_k = W_k^{\text{down}}\mathrm{RMSNorm}_k(\mathrm{sg}[h_{t_k}]), \quad s_k = \mathrm{Block}_k(s_{k-1} + u_k), \quad z = E_{\text{head}}\mathrm{LN}_f\!\left(h_L + \lambda W^{\text{out}}\mathrm{RMSNorm}_{\text{out}}(s_T)\right)$$

Confirmed **−39.7% NLL** across 7.58M held-out assistant tokens (`+0.2404`
deep-bucket first-token delta, 95% CI `[0.2324, 0.2486]`, `587/587` bitwise
deterministic steps, `99.3%` retained at `recent-512`), though teacher-forced
gains did not yet lift end-to-end SWE solves (`docs/THEORY_AND_DERIVATIONS.md`).

## Structure

- `src/native_meta/` — Phase 2 bilevel meta-learner, KL anchor, drift/exam reads, choice credit, and probes.
- `src/ladder/` — Phase 1 83.4M side transformer, bounded attention geometries, RLOO/chunked KL, and tokenization cache.
- `eval/` — Multi-geometry evaluator, clustered bootstrap CI, P5 analysis script, `STATS.json`, and score-only Sep 19 evidence.
- `docs/` — Mathematical derivations (`CONTINUAL_LEARNING_THEORY.md`, `THEORY_AND_DERIVATIONS.md`) and P5 reports.
- `figures/` — P5 training, determinism, held-out, confirmation, and geometry plots.
- `tests/` — CPU unit tests for both phases (finite-difference second-order check, KL anchor, zero-init identity, windowed KV cache).

## Quickstart

```bash
pip install -r requirements.txt
PYTHONPATH=src:. python3 -m unittest discover -s tests -v
```

MIT License — see `LICENSE`.
