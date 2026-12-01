# RiseTogether example: notes for hgf.dart

Observations from fitting the RiseTogether models (`bin/risetogether.dart`) on
real data, kept as input for optimising hgf.dart. Data shape: one subject is
one participant × condition, a single series of ~18 000 steps (individual) to
~71 000 steps (joint) at 20 Hz; 6 participants per session, 54 in all.

## Performance

- **Long series, few subjects.** The cost is dominated by the sequential scan
  over time, not by the number of parameter sets. MAP + Laplace for 6
  subjects × 18 000 steps, 8 parameters, one isolate (JIT): 50–150 s for MAP,
  10–15 s for Laplace. The precision-weighted readout (`sqrt(pi_cue)`) needs
  about 2× the L-BFGS passes of the plain one (138–167 vs 55–74).
- **Single core by default.** The first harness called `fitMap` / `laplace`
  directly, so each process used one core. It now runs on `FitWorkers`
  (`--workers`, default every core). With 6 subjects, how well a pass splits
  over 8 isolates depends on `minSliceTrials` and the elements per pass.
- **GPU (RX 7600 XT, wgpu-native, radv).** NUTS on 6 subjects × 2 chains
  keeps the GPU at 100% for a long time. One GPU thread per element
  (subject × chain, plus tangent directions) walking 18 000 steps in sequence
  gives low occupancy, and one thread is slower per step than a CPU core. The
  GPU should pay off for recovery studies (hundreds of agents) and for all 54
  participants × chains. To measure: wall time pool vs GPU by number of
  elements and series length. `GpuFitter.trialsPerDispatch` may matter for
  series this long.
- **Measured: GPU vs CPU pool** (AOT, drift model, 8 parameters, 54 subjects
  × ~18 000 steps, 4 chains):

  | | GPU (RX 7600 XT) | CPU pool, 8 isolates |
  |---|---|---|
  | MAP | 221 passes, 20 s (92 ms/pass) | 2 507 passes, 508 s (203 ms/pass) |
  | NUTS | 75 ms/pass (216 chains) | not reached |

  A NUTS pass costs about the same for 6 subjects × 2 chains (65 ms) as for
  54 × 4 (75 ms): the GPU is far from full at this size. Run everything at
  once.
- **f32 L-BFGS stops early.** The GPU's MAP used 11× fewer passes than the
  CPU's, and ended 0.1–3.5 nats worse in negative log posterior, with
  parameters that differed a lot along flat directions (ζ 94 vs 710). The
  convergence test probably trips on f32 noise in the objective and
  gradients. Workaround in the harness: finish the MAP on the CPU pool in
  f64, from the GPU's estimates. Worth fixing in `GpuFitter.fitMap`, e.g. f64
  for the last iterations, or a tolerance scaled to f32.
- **Graphics vs compute engine.** On the GPU monitor the work shows as the
  graphics engine, not compute. This is probably wgpu submitting compute
  passes on its single general queue, which radv runs on the graphics ring.
  wgpu exposes no async-compute queue. Whether that limits throughput here,
  next to the low occupancy, is open.
- **Batched NUTS costs the slowest chain.** Chains advance independently
  (a chain starts its next transition as soon as its tree ends), so the
  passes are the total leapfrog steps of the slowest of all chains (216
  here). The batch shrinks as chains finish, but the GPU does not get
  cheaper per pass by much. For 2 000 iterations at 75 ms/pass, that
  is ~5 h at a mean of 127 steps per iteration and ~43 h at the depth-10
  limit. The harness now has `--max-depth` (Stan's `max_treedepth`,
  PyMC's `max_treedepth`) and reports draws at the limit. Still open:
  tree depth reported during the run.
- **Empirical Bayes on the GPU runner is mostly CPU.** Its Laplace steps
  take finite-difference Hessians marked `precise`, which `GpuFitter`
  sends to the f64 pool: 54 subjects × 8 parameters × 18 000 steps on
  every outer iteration. The GPU sits idle between the MAP steps. Options:
  analytic or forward-mode Hessians, or Hessians on the GPU in f32, with
  f64 kept for the final evidence.
- **No progress during sampling.** `sampleNuts` takes a `SamplingProgress`
  (the harness now prints it every minute). `sampleHierarchical` takes
  none.
- **AOT vs JIT.** Run AOT (faster, and no JIT OSR cost for many live
  generators). `dart compile exe` does not run build hooks, so the GPU build
  needs `dart build cli`, or `WGPU_LIB` pointing at a system wgpu-native.

- **Apple M3 Pro (Metal), 2026-12-01.** Hierarchical NUTS, 54 subjects,
  4 chains:

  | run | passes | ms/pass |
  |---|---|---|
  | partner, 200 iterations, alone | 112 216 | 3.5 |
  | partner, 2 000 iterations, next to the eval run | 199 445 | 1.5 |
  | eval (65 steps/subject), next to the partner run | 225 147 | 1.6 |
  | eval, 4 000 iterations, alone | 437 241 | 4.6 |

  Runs went 2–3x faster per pass when two shared the GPU. Alone, the GPU
  showed 100% busy at about 700 MHz. Probably each pass is one small
  dispatch plus a readback, so the GPU idles between passes and macOS
  keeps its clock low. In practice: run jobs side by side. In hgf_gpu:
  more work per submission (several leapfrog steps or chains per
  dispatch, fewer round trips). The CPU pool (12 cores) was slower than
  the GPU for this. Empirical Bayes was not: 6–11 s on the pool, 18 s
  with the GPU runner (its Hessians go to the pool anyway).
- **`HierarchicalFit.summary` recomputed every parameter (fixed).** Each
  call ran `draws.summary()` (ESS and R̂ for all ~950 joint parameters),
  so per-subject summaries took minutes. It is now computed once.
- **Hierarchical progress (done).** `sampleHierarchical` takes a
  `SamplingProgress`, and the harness prints it every minute.
- **GPU runner starves the event loop.** The native `read` blocks in
  `wgpuDevicePoll` inside an `async` function, so a run on `GpuFitter`
  never yields: timers don't fire and stdout redirected to a file isn't
  flushed until the end. `GpuFitter.yieldInterval` (null by default) fixes
  it. The harness sets 1 s. Candidate for the default.

## Modelling (see RiseTogether-analysis `docs/analysis-plan.md`, section 6)

- Choices identify the cue weight, stickiness and biases well. The
  volatility level ω₂ is identified only when the values are
  precision-weighted. The cue's ω₁ is identified in no choice model.
- The perception-only fit (`ObservationSurprise`) degenerates on real ball
  velocity (ω₁ −33 or +5): a smooth physical trajectory is not a Gaussian
  random walk.

## Evaluation and partner models (2026-11-30, evening)

`lib/evaluation.dart` (`--model eval`, trial clock, ~65 steps per subject)
and `lib/partner.dart` (`--model partner`, 15 s windows, ~300 steps per
subject). Both are short series, so MAP + Laplace for all 54 subjects
takes 1–4 s, and recovery with 216 agents takes under a minute.

- **Readout covariates (done, 2026-11-30).** Both models first fed their
  per-step data (the rating's item, the outcome just seen, ball speed, the
  previous gain) through pass-through nodes: an input of precision 1e4
  under a parent with tonic volatility 12. `ExprReadout` now reads them
  directly (`covariates:`, from the columns of the same names). The fits
  are unchanged (log evidence identical to 0.1 nat), and Laplace is about
  3x faster without the extra nodes. The GPU fitter reads them too.
- **Multi-parent inputs work as needed.** A team outcome is the child of
  `self` (coupling = a fitted parameter, `credit`) and `mates_r` (2/3).
  The prediction error splits by the parents' precisions and couplings,
  which is the credit-assignment model.
- **Empirical Bayes stalls on unidentified parameters.** EB on the
  evaluation model with four poorly identified learning parameters (recovery
  slopes 0.17–0.43) ran over 15 min on 54 × 65 steps without finishing.
  The readout-only variants finish in 20–35 s. Probably populations whose sd
  collapses towards 0 make the Laplace-EM crawl. Worth a progress callback
  and an iteration cap with a warning. The modelling fix is shared (not
  pooled) learning parameters.
- **Team belief weights (changed 2026-11-30, late).** The team rating's
  belief was `(self + 2 mates_r) / 3`: a fixed self share of a third,
  while the perception model fits that share (`credit`, the coupling
  self -> team_r). It now reads `credit * self + 2/3 * mates_r` (one
  parameter for both; `2/3 * mates_r` without credit). Fits of the `b`
  variants from before this change need re-running.
