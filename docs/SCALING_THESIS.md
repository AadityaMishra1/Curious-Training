# Scaling Thesis: What P5 Established, and What Compounding Requires

Analysis date: 2026-09-04. Read-only synthesis over sealed repository evidence
and cited external research. Every section opens with its strongest
counterargument and carries an explicit confidence label.

Three load-bearing factual corrections to earlier assumptions:

- **Base agentic solve rate was unmeasured.** Early pilot pools held only one
  verified solve (`mjs__imapclient-277`, base arm, 551-byte patch) from an
  arm-invalid episode against 0/76 under an earlier 10-step scaffold. No task's
  edge-band membership was established prior to full harness repair.
- **Serving on the fixed path is memory-bounded.** Profiling the repaired path
  measured **7 concurrent streams at $L = 24{,}314$ for 41,258 MiB peak
  (5,894 MiB/stream)**, and live runs averaged **~34 s per real agent step at 6
  in flight**. All three architectural serving optimizations landed in
  `src/ladder/model.py`: `logits_to_keep=1` (slicing before `lm_head` to avoid
  projecting 33k prompt positions into 151,936 logits), bounded
  `side_window=512`, and query-chunked prefill attention.
- **Recurrent depth in frontier models is single-digit, not deep loops.**
  Publicly reported computation-graph depth bounds for looped reasoning models
  sit in the single digits (2–4 loops), consistent with published saturation
  studies below.

---

## 1. Established Versus Untested

**Counterargument first.** P5 established a *teacher-forced measurement*, not a
*live task-solving capability*: every positive number is agreement with expert
transcripts, and the first live loop produced zero file edits across twelve
episodes due to a tool-parser mismatch. However, the full NLL ledger bounds how
much of the gain can be dismissed as formatting. Over all **7,576,479**
assistant tokens of the full 1,773-trajectory confirmation split, side NLL sum
is **1,516,316 vs. base 2,515,261 — a 39.7% reduction** (cross-entropy
`0.3320 → 0.2001` nats/token), with token accuracy rising `0.9249 → 0.9377`.
Those are the primary numbers; span-opening first-token accuracy covers only
0.611% of tokens.

| # | Claim | Evidence | Confidence |
| --- | --- | --- | --- |
| 1 | Side arm is substantially better-calibrated than the frozen base on fresh data | **NLL sum 1,516,316 vs. 2,515,261 over 7,576,479 assistant tokens (−39.7%)**; token accuracy `0.9249 → 0.9377`; deep-bucket first-token delta **+0.2404**, clustered 95% CI **[0.2324, 0.2486]** ($n = 1{,}254$). Training is bitwise reproducible: **587/587 steps identical**, max abs diff **0.0** | **Very high** (as measured) |
| 2 | Gain needs no long-range *side* attention — while true locality remains unseparated | `recent-512` delta `0.2387` vs. `full-causal` `0.2404` = **99.3% retained**; four geometries spread `0.0009` on 624 prefix (**high**). True locality is **not separated**: every arm receives full-trajectory base taps, and the truncated-base-tap control (`docs/P5_REPORT.md` §4) has not yet been run (**low**) | **High / Low** |
| 3 | Dialect explains the *first-token* shallow spike, **not** the overall likelihood gain | Shallow `[0, 1500)` is degenerate (base 3/378 vs. side 378/378), yet contributes only **2.4%** of the 998,945-nat $\Delta\text{NLL}$, while deep buckets carry **77.1%**. Span-opening tokens are 46,290 of 7.58M (**0.611%**); even at 5 nats base NLL each they cap at **23.2%** of $\Delta\text{NLL}$ (~9.3% at 2 nats). **$\ge 77\%$, realistically ~91%, of $\Delta\text{NLL}$ is on content tokens** | **High** |
| 4 | Gain is weakest on episode-ending submit decisions | Structured-submit delta **+0.106** vs. +0.253 overall on 436 held-out, *despite* 3× training loss weight on submit spans | **High** |
| 5 | Initial zero edits were a scaffold/parser defect | 190/190 leaked editor calls returned `rc=2`; arm separation on shared tasks Fisher $p = 5.8\times 10^{-22}$ in the trained direction | **High** |
| 6 | Fixed serving path is memory-bounded | 7 streams at $L = 24{,}314$ peak at 41,258 MiB (5,894 MiB/stream); 99.0% prefix KV reuse | **High** |
| 7 | Base solve rate on agentic SWE tasks | **Unmeasured** in a clean, repaired scaffold at evaluation time | — |
| 8 | Continual learning slope vs. matched-compute twin; amortization; $R = \text{wins opened} / \text{consumed}$ | **Untested / unestablished.** Subsequent 4-task Cycle-1 self-training first look yielded parent 0/32, child 0/30 | — |
| 9 | Side-network forgetting under sequential updates; ES vs. GD consolidation; cross-domain transfer | **Untested** | — |

---

## 2. Test-Time Recurrent Depth Versus Weight Consolidation

**Counterargument first, in three parts.** (a) A frozen model's inference
efficiency is not static — curated external skills and scaffolds can lift a
frozen model substantially with zero weight updates. (b) Adaptive recurrent
depth is itself a compute-scaling mechanism. (c) Published elasticity analysis
finds depth is an unusually cheap scaling axis: doubling a no-CoT task horizon
costs $\times 1.3$ in layers, $\times 2.1$ in active parameters, $\times 3.1$
in pretraining FLOPs, and $\times 4.2$ in total parameters
([arXiv:2606.07157](https://arxiv.org/html/2606.07157)).

**The counterargument to pure depth: test-time recurrence saturates, and the
literature has fitted the ceiling.** Parcae finds FLOP-optimal *training* loops
scale as a power law while *test-time* looping follows a **saturating
exponential decay** ([arXiv:2604.12946](https://arxiv.org/abs/2604.12946));
STARS shows accuracy that improves and then **degrades** past an optimal loop
count ([arXiv:2605.26733](https://arxiv.org/pdf/2605.26733)); Huginn's mean-32
loops at 3.5B ([arXiv:2502.05171](https://arxiv.org/abs/2502.05171)) remains
the high-water mark as practical loop counts at larger scale sit around 2–4.

The two axes are **mechanically orthogonal** (recurrence inside the forward
pass; consolidation across episodes in parameter updates). In a looped backbone,
the cleanest amortization metric is "iterations needed to solve," and reducing
it over time *is* consolidation. On a non-looped 4B backbone, the decisive gap
is not competing with frontier models on raw capability — it is turning
teacher-forced prediction improvements into verified multi-step task solves.

---

## 3. Where the Side-Network Mechanism Saturates

**Counterargument first.** Asking how the gain scales assumes the gain is
task-solving capability. Because the metric includes format openers (3/378 →
378/378) and shows its smallest lift on structured submit steps (+0.106), much
of the easy likelihood headroom may already be spent before behavioral solve
rate moves (confidence: medium-high).

**Published scaling precedent.** "Ladder Up, Memory Down"
([arXiv:2512.14237](https://arxiv.org/abs/2512.14237)) fits
$L(C) = B / C^\lambda + E$ for ladder side networks against QLoRA: Qwen-1.5B
$\lambda = 0.22$ vs. $0.26$; Qwen-7B $\lambda = 0.26$ vs. $0.27$. **A side
network buys activation memory reduction, not a steeper scaling exponent.**
Original Ladder Side-Tuning (LST) similarly trails LoRA slightly at matched
parameters while winning at matched memory.

**Exact parameter scaling** (`src/ladder/model.py`, base width $d = 2560$,
SwiGLU hidden $h \approx \frac{8}{3}w$):

$$P_{\text{linear}}(w, T) = T \cdot (d w + 4 w^2 + 3 w h) + w d.$$

At $w = 768, h = 2048, T = 9$ this gives **83,361,792** linear parameters
(**83,399,424** including 37,632 RMSNorm weights). Across tap counts
$T \in \{5, 9, 18, 36\}$:
- $w = 768$ ($h = 2048$): `47.2M / 83.4M / 164.8M / 327.5M`
- $w = 1536$ ($h = 4096$): `165.2M / 294.1M / 584.3M / 1,164.7M`

| Axis | Current | Predicted Saturation | Confidence |
| --- | --- | --- | --- |
| **Side width $w$** | 768 (83.4M) | Likely already past width saturation for the P5 dose: 3.88M label tokens implies **21 trainable parameters per label token**. Width sweeps in Ladder Up (160 → 224) showed modest fluctuation. Data and objective, not width, are the active bottlenecks | Medium-high |
| **Taps $T$** | 9 of 36 layers | Possibly above optimum: Ladder Up's depth sweep peaks around ~6 side blocks at 1.5B and ~4 at 7B | Low-medium |
| **Base size** | 4B frozen | **Primary representational ceiling.** Because $c = W^{\text{out}}\mathrm{RMSNorm}_{\text{out}}(s_T)$ is injected only before final norm (`src/ladder/model.py`), the side net reshapes a readout of representations the base already computes; it cannot alter intermediate backbone keys/values for a fixed prefix | Medium-high |
| **Training data** | 16,000 presentations | Loss fell 14.8% while eval first-token accuracy rose 26% relative — steep diminishing returns on token-prediction proxies before end-to-end solve rate moves | Medium |

### Memory Budget of the 512-Key Side Window

Retained per-token KV state is $\approx 144\text{ KiB/token}$ for the frozen 4B
base plus $9 \times 2 \times 768 \times 2\text{ B} = 27\text{ KiB/token}$ for
the 9-layer side network. Bounding side attention to `side_window=512` saves
$27 / 171 = \mathbf{15.8\%}$ of retained KV memory at long context, caps the
quadratic prefill transient ($\sim 1.34\text{ MiB/token}$ on the longest stream
prior to chunking), and preserves **99.3%** of the full-causal deep-bucket gain
on confirmation data.

### Alternative Update Channels

- **In-context retrieval of verified wins:** zero new parameters and the
  essential control to test whether weight updates earn their complexity.
  Caveat: published benchmarks report that self-generated skills can degrade
  performance unless strictly adoption-gated on held-out solve rate.
- **Evolution Strategies (ES) on episode outcomes:** resists reward hacking
  without an explicit KL penalty, but independent measurements report
  **3.72–11.16× GRPO FLOPs** at matched accuracy with benchmark-dependent
  retention (Hoy, Wang & Pan,
  [arXiv:2604.01499](https://arxiv.org/abs/2604.01499), COLM 2026: ES −3.7%
  MMLU vs. GRPO +0.8%, while ES +2.2% IFEval vs. GRPO −1.3%). On differentiable
  side-network losses, our local Gate-0 measurement confirmed ES follows the
  isotropic directional floor
  $\cos(g_{\text{ES}}, g_{\text{true}}) \approx \sqrt{N/d}$ within 3–5%
  (`docs/THEORY_AND_DERIVATIONS.md` §8).

---

## 4. What Compounding ($R > 1$) Requires

**Counterargument first.** Defining
$R = (\text{previously-unsolved probe tasks opened}) / (\text{edge tasks consumed})$
measures generalization, not caching.
Published self-improvement studies in software engineering commonly plateau
(e.g., agent-framework saturation in SICA, archive-driven rather than
self-modification-driven gains in DGM, weak correlation between benchmark score
and descendant productivity in HGM). Clean multi-iteration ceiling movement has
so far been demonstrated primarily in non-coding domains (e.g., SOAR on
ARC-AGI, boundary-aware curriculum RL on math).

| Requirement | Target Regime | Status |
| --- | --- | --- |
| **Edge-band density** | Fraction of tasks with pass@8 $\in [1, 7]$; literature target solve rate $\approx 0.125\text{–}0.20$ | Unmeasured on clean repaired scaffold |
| **Absorption efficiency** | Meaningful held-out lift from 50–100 verified wins per cycle | Untested against matched-compute twin |
| **Forgetting / retention** | Bounded degradation on previously mastered tasks | Unmeasured on side network over multi-cycle updates |

**Does a 4B backbone starve the loop? No.** SWE-Master trains **this exact
backbone (`Qwen3-4B-Instruct-2507`)** on SWE-Gym + SWE-rebench + R2E-Gym +
SWE-smith and achieves **27.6% SWE-bench Verified pass@1 after SFT and 33.4%
after RL** ([arXiv:2602.03411](https://arxiv.org/html/2602.03411)). That sits
*above* the ideal edge band. The bottleneck in our 4B runs was the scaffold,
window coverage, and training target — not backbone parameter count. If a
backbone upgrade is ever warranted after scaffold and objective fixes,
`Qwen3-Coder-30B-A3B` (30.5B total / 3.3B active parameters, ~0.82× decode cost
vs. dense 4B) is the only scale step that increases capacity without
multiplying active decode FLOPs.

---

## 5. Three Verification-Rich Domains

| Domain | Verification Mechanism | Self-Posing at the Edge | Priority |
| --- | --- | --- | --- |
| **Agentic coding** | Fail-to-pass / pass-to-pass test suites in pinned containers | External mutation generators (e.g., SWE-smith bug injection) | Primary |
| **SQL / data science** | Deterministic execution against fixture DBs and differential result comparison | Schema + query synthesis with differential execution | Secondary |
| **Formal math / Lean** | Kernel type-checking (sub-second, ungameable) | Conjecture / `sorry` generation | Tertiary (zero-dialect-overlap portability probe) |

Note on self-posing at 4B scale: published self-play studies (e.g.,
Single-R-Zero) show that repo-level self-posing collapses at 4B scale, whereas
external task generators and function-scoped self-posing remain stable.

---

## 6. Pre-Registered Falsification Experiments

Three low-compute, no-training experiments isolate the key scientific questions
before committing to further multi-cycle updates:

1. **Upstream dialect-transfer rescoring:** Rewrite all 1,773 confirmation
   trajectories upstream from inline XML `<function=NAME>...</function>` to
   native JSON `<tool_call>{"name": ..., "arguments": ...}</tool_call>` while
   holding checkpoint, tokenizer, and evaluator byte-identical. Pre-registered
   predicate on deep-bucket `[16000, inf)` $\Delta\text{NLL}/\text{token}$
   (reference `0.1015`):
   - **PASS (content):** $\ge 0.070$ nats/token ($\ge 69\%$ retained)
   - **FAIL (dialect-bound):** $< 0.030$ nats/token ($< 30\%$ retained)
   - **Unresolved:** $0.030 \le \Delta < 0.070$
   *(Stage-1 local stratification already showed task families trained
   exclusively on native JSON score `0.1035` on inline XML, and unseen task
   families retain `0.0958 / 0.1015 = 94.4\%`; Stage 2 causally tests the scored
   tokens themselves.)*
2. **Truncated-base-tap $2\times 2$ control:** Compute frozen-base taps over
   only the trailing $K \in \{2048, 4096\}$ tokens while holding side geometry
   at `{full-causal, recent-512}` on the 436 split. Directly separates H1
   (local correction) from H2 (tap-carried long-range context).
3. **Retrieval-only control:** Supply recent verified wins purely in context to
   the frozen base (no side weights) on the same live coding panel, measuring
   whether parametric consolidation adds value beyond non-parametric retrieval.
