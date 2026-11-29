# hgf.dart roadmap

Picks up after the feasibility spike (phases 1–3, see
[FEASIBILITY.md](FEASIBILITY.md)).

## Where things stand (2026-11-10, after MAP, Laplace, NUTS, exact gradients, hierarchical models, worker pools, GPU fitting, the playground's fitting view and settings, HGF neural networks on the CPU and GPU, GPU ensembles of sequential fits, the playground's parameter recovery, fit host isolate and worker, categorical and dp fitting, data import/export, hgf_deep's data loading and model saving, choice tasks, and export to code)

- `packages/hgf` covers:
  - continuous, binary, constant (bias), exponential-family (`ef-state`)
    nodes, the latter with fixed or HGF-implied (`hgf-1/2/3`) learning,
    categorical nodes (`categorical-state`) and Dirichlet process nodes
    (`dp-state`);
  - standard, eHGF and unbounded volatility updates, relaxed or mean-field;
  - named and custom coupling functions, missing observations, irregular
    time steps;
  - `inputData`, `predict`/`step`, `setInitial`, `Trajectories`,
    `NetworkSpec`;
  - `BatchNetwork`: lock-step batches with per-element parameters and
    data, bit-identical to `Network` (W4); ef-state and categorical nodes
    too since 2026-11-10, and dp-state (so every node kind);
  - surprise and response functions (`Network.surprise`), generative
    sampling (`Network.sample`), `saveState`/`restoreState`; a dp-state
    surprise (`DpSurprise`, an hgf.dart extension, 2026-11-10).
- 834 engine tests pass (plus 812 fitting, 120 hgf_deep, 16 widget and
  159 playground tests; counts of 2026-11-19). Parity with float64 pyhgf JAX holds to 1e-9 on 61 fixtures
  (1 of them against a patched pyhgf, `dp_missing`; 11 ef-state, 7
  categorical, 6 dp-state; since 2026-11-18 the fixtures are at pyhgf
  `4db3b093`, which has the P1 fix),
  on the VM, dart2js, dart2wasm, and a dart2wasm `-O4` release build.
  `BatchNetwork` matches `Network` bit for bit on all of them, on the same
  four targets.
- Performance on AOT, after W1/W3 (`docs/benchmark_results.md`): Dart is
  1.9× faster than native rshgf, 1.4× faster than float64 JAX and 1.2×
  faster than float32 JAX on single series. On batched fitting,
  `BatchNetwork` on 8 isolates (62 ms) is 2.1× faster than float64 JAX
  `vmap`; float32 `vmap` is still 1.65× faster (38 ms).
- Performance on Wasm (`-O4`): about 1.6× slower than AOT in every update
  mode, which is about the speed of float64 JAX.

- `packages/hgf_fit` (Phase 6, first part): MAP estimation of per-subject
  parameters with priors and response models, every subject fitted in one
  batched pass per optimiser step. On pyhgf's parameter-recovery problem it
  is 3.2× (20 agents) to 5.4× (200 agents) faster than pyhgf + JAX
  gradients + SciPy L-BFGS-B, single-threaded, and evaluates the same
  objective to 3e-13. `laplace` adds standard errors, intervals and the log
  evidence (within 0.01 nats of quadrature) in one more pass. `sampleNuts`
  draws full posteriors (Stan's NUTS, all chains of all subjects in lock
  step). Gradients are exact (forward-mode tangents through the batched
  filter): MAP is now 6.9× (20 agents) to 13× (200 agents) faster than
  pyhgf + JAX + SciPy, and NUTS on the notebook's 20 agents 3.3× faster
  than NumPyro in wall time on one core and ahead in ESS/s (1.2× min,
  1.08× median).
  `HierarchicalModel` adds group-level inference: `sampleHierarchical`
  (joint NUTS; on pyhgf's multilevel notebook 1.2× NumPyro's and 1.85×
  PyMC's ESS/s on one core) and `fitEmpiricalBayes` (Laplace-EM, 45 ms).
  `FitWorkers` runs all of these on a pool of isolates with bit-identical
  results: 3.5–3.8× on 4 cores for large problems (MAP and NUTS on 200
  agents), 3× for NUTS on 20 agents (42 s → 13.8 s), 2.6× for
  hierarchical NUTS. On the web the same pool runs on Web Workers (a
  separately compiled worker, models as JSON): 3.3–4.2× on 4 cores with
  Wasm workers, 2.1–3× with JS ones. The playground fits on them too
  (MAP + Laplace in ~50–80 ms, NUTS in 11–18 s on 4 Wasm workers, 60 fps
  throughout).

- `packages/hgf_gpu` (Phase 7 probe, 2026-11-07): **GPU is a go.**
  `HgfKernel` compiles a `Network` into a WGSL compute shader (one GPU
  thread per parameter set), and `GpuBatch` runs it on WebGPU in the
  browser or on wgpu-native through `dart:ffi`, from the same host code.
  For 1000 parameter sets × 1000 trials, the end-to-end time is 2.2 ms
  (native) or 2.7–4 ms (browser) on an RX 7600 XT for the 2-level unbounded
  HGF. That is 28× / 15–23× faster than `BatchNetwork` on 8 AOT isolates,
  and 17× / 9–14× faster than JAX float32 `vmap`. At 10⁶ parameter sets it takes
  40–115 ms. Accuracy is f32: the GPU matches f64 to ~1e-6, which is how
  close pyhgf's own float32 mode gets. See Phase 7.
  Since 2026-11-09 (Phase 7b) the fitting functions run on it too:
  `GpuFitter` evaluates hgf_fit's passes with exact gradients from
  forward-mode tangents compiled into the kernel. MAP on 2000 agents takes
  89 ms (8 isolates: 332 ms), and NUTS on 200 agents 5.0–5.4 s (34 s),
  on 2000 agents 30 s (319 s).
  Since 2026-11-19 every node kind has a kernel: ef-state, categorical
  and dp-state too (dp: one cooperative workgroup per element sharing the
  20 000-proposal candidate search, ~110× one core from 16 elements up).

- `packages/hgf_deep` (2026-11-09): pyhgf's vectorised `DeepNetwork` (HGF
  neural networks) in f64, matching JAX to 1e-9 on 74 fixtures (28 of them
  continuous-layer filters, since 2026-11-12). Sequential
  `fit` is ahead of pyhgf on small networks and ~2× behind JAX on wider ones.
  Since 2026-11-10 the batched work runs on the GPU too (`GpuDeepNetwork`
  in hgf_gpu, f32, ~1e-6 from f64): a learning step on 256 samples takes
  0.55–0.75 ms on an RX 7600 XT, 1.7–16× faster than JAX f32 on one core
  and 3.6–120× faster than the f64 CPU engine; at 4096 samples per step it is
  40–470× faster than the CPU engine. See "hgf_deep on the GPU".
  The sequential `fit` runs on the GPU for ensembles (`GpuDeepEnsemble`,
  2026-11-10): one workgroup per network, 1024 medium networks ~200×
  faster than one core runs them. See "Sequential fit on the GPU".
  Networks save to and load from JSON, and `Dataset.fromCsv`,
  `minibatches` and `example/workflow.dart` cover the usual workflow on
  your own data (see "Data loading, model saving").

- CI (`.github/workflows/ci.yml`, every push and PR): lint, VM + Flutter
  tests, parity on dart2js/dart2wasm in Chrome and Node, and the `-O4`
  parity build. `pages.yml` deploys the playground (Wasm `-O4`, JS
  fallback) to GitHub Pages after CI passes on `main`.

## Decisions so far

| decision | why |
|---|---|
| Pure-Dart engine, no FFI to rshgf | runs everywhere, including the web; FFI stays a fallback |
| melos/pub workspace laid out like liblsl.dart; packages created only when their phase starts | independent builds, tests and publishing; low maintenance |
| Port from rshgf's imperative code, use JAX as the semantic reference | rshgf is closest to the Dart shape; JAX is canonical |
| Struct-of-arrays `Float64List`, CSR edges, int-coded schedule, no per-step allocation | measured: as fast as rshgf |
| `vm:unsafe:no-bounds-checks` on the hot path, with invariants validated in `build()` | 35–45% on the standard/eHGF updates; indices guaranteed by construction |
| Parity tolerance 1e-9 rel against JAX f64; widened to the measured JAX↔rshgf gap where those disagree, with a strict 1e-9 check against rshgf instead | the port can't be more exact than pyhgf agrees with itself |
| **Wasm is the preferred web target** | the direction the platform is heading; JS stays tested |
| MIT licence | as in liblsl.dart (pyhgf's LICENSE says MIT, its pyproject says GPL-3.0: worth settling upstream, [P9](upstream/README.md#p9)) |

## Measured runtime facts that shape the design

From `benchmark/bin/runtime_probe.dart` (re-run it on new Dart releases):

- **`dart:math` exp/log are slower on Wasm**: they are JS imports. Per call,
  exp costs 11 ns on Wasm vs 6 ns on AOT, and 25 vs 10 ns when each call
  waits on the previous one. The table-driven `tableExp` (math.dart, 1 ulp)
  costs 8 ns (17 chained) on both, so `fastExp` uses it on dart2wasm only.
  (An earlier, coarser probe had found no difference.)
- **`Float32x4`/`Float64x2` are emulated in dart2wasm**, 10–15× slower than
  scalar. On AOT, `Float32x4` mul-add is 2.5× faster than scalar and
  `Float64x2` 1.3×. Any SIMD work is AOT-only until dart2wasm lowers these to
  Wasm SIMD. Re-check each release. (2026-11-10: re-measured on 3.13.7, a
  Float64x2 GEMM is still ~10× slower than scalar on Wasm. The SDK's SIMD
  tracking issue, dart-lang/sdk#64170, lists `v128` backing for
  `Float32x4`/`Float64x2` and their lists in dart2wasm as landed on main, so
  a 3.14+ release may change this; `useSimd` in hgf_deep's `kernels.dart` is
  the switch to flip.)
- **`-O4` helps Wasm** by about 10% on the engine, and 15–40% on plain
  typed-data loops.
- **Many live `sync*` generators are slow on the JIT VM** (`dart run`,
  `dart test`, Flutter debug and `flutter test`; not AOT, Wasm or JS). A
  suspended frame resumes in the code it started in, so once the
  function is hot, each live generator compiles its own OSR copy of its
  loop at its next back edge, 10–25 ms apiece (`--trace-compiler` showed
  197 OSR compiles of `Lbfgs.minimize` in one `fitMap`; `--no-use-osr`
  removed the cost). Hundreds of optimisers or chains alive at once must be
  explicit state machines (`Lbfgs`, `NelderMead`, `NutsEnsemble`).
- The cost is set by transcendental calls. Per 4-node trial on AOT, the
  standard/eHGF updates take about 200 ns and the unbounded update about
  1 µs.

## Next phases

Suggested order: 4, then W (performance, Wasm first), then 5 / 6 / 7. W1–W2
are cheap and also benefit everything after them.

**Decision (2026-11-05): Phase W comes next, starting with W1.** Phase 4
is done except the vector-valued node kinds (ef-state, categorical,
dp-state), which come back after W. The user considers them important, so
the constraint for W is: **nothing in W may make these node kinds need a
major rewrite.** Concretely:

- Keep the scalar struct-of-arrays columns and the int-coded schedule
  open to more step codes and node kinds (the `_kind`/`UpdateStep` dispatch
  must stay extensible; no hard-coding of "continuous or binary").
- Leave room for a vector-attribute side store: per vector field one
  `Float64List` plus per-node offsets (CSR-like), read by kind-specific
  steps outside the scalar hot loop.
- W4's `BatchNetwork` (`[field][node][batch]`) must be able to grow the
  same side store per batch element (`[vectorField][offset][batch]`), or
  fall back to the scalar engine for networks containing such nodes.
- The Dirichlet process node changes which branches are active at run
  time; don't bake in the assumption that the schedule never changes
  after `build()` (e.g. keep the per-step dispatch, or allow a schedule
  swap between trials).

### Phase 4: complete the nodalised engine

- [x] `surprise()` per node and total (Gaussian, binary), plus the response
      functions from `pyhgf/response.py`. Fitting needs these first.
      Done 2026-11-05: `ResponseFunction` (pyhgf's five plus
      `GaussianResponse` and closures), `Network.surprise`,
      `Trajectories.nodeSurprise`/`totalSurprise`; surprise references in
      every fixture. Overhead per trial on AOT: ~10 ns (one-node models),
      ~50 ns (`TotalGaussianSurprise`, 4 logs). On Wasm `TotalGaussian`
      costs ~150 ns, mostly `Network.get` (see W1).
- [ ] Node kinds:
  - [x] constant-state (bias). Done 2026-11-05; 5 fixtures. Parameters are
        rejected (pyhgf ignores them), volatility edges too (JAX raises;
        rshgf would allow volatility children).
  - [x] exponential-family (`ef-state`). Done 2026-11-05, following JAX
        (rshgf has only the univariate fixed-rate update and ignores
        `observed`). `Network.addEfState(dimension, learning, nus, xis)`;
        `hgf-1/2/3` adds pyhgf's implied chains in pyhgf's node order
        (reverse node order for `nNodes > 1`). 11 fixtures: fixed d=1 (also
        vs rshgf), fixed with missing data, fixed d=3, hgf-1/2/3, hgf-2 with
        missing data (ν = −∞ there, as in pyhgf) and with eHGF, d=2 hgf-2,
        two nodes, and mixed with a continuous HGF.
    - **Vector side store** as planned: per `VectorField` (`mean`, `xis`,
      `observation_ss`) one `Float64List` plus CSR offsets per node (`xis`
      and `observation_ss` share them); read only by the three ef step
      codes (10–12), outside the scalar hot loop. Saved by `saveState`,
      reset from per-field initial arrays, recorded by `Trajectories`
      (node-major blocks of `nTime × len`). `NodeField.nus` is a scalar
      column.
    - **Inputs can be wider than one column:** `nInputColumns`, per-input
      column offset/width. `observed` became one flag per input node, as in
      pyhgf (same as before for scalar inputs). The scalar input loop is
      unchanged; networks with ef inputs take a separate one.
    - **pyhgf quirk, replicated:** `get_update_sequence` moves the ef
      posteriors to the end with `remove` + `append` while iterating the
      same list, which skips the element after each move; with two ef nodes
      the order comes out reversed. `_moveDeferredSteps` replays it
      ([P3](upstream/README.md#p3); categorical nodes go through the same
      loop).
    - The parity suite now also checks the update steps against pyhgf's JAX
      schedule (`UpdateStep.pyhgfName`) on every fixture. Predictions are
      compared as a set: JAX schedules them a pass at a time, rshgf (and
      hgf.dart) one node at a time, so independent nodes differ in order
      (already the case on `multi_structure_*`; no effect on values).
    - Not yet: `BatchNetwork` (rejects the step codes, as planned), `sample`
      (throws), multivariate `TotalGaussianSurprise` terms (none in pyhgf
      either). A spec ef node can't declare edges; pyhgf allows
      `value_children` (for dp-state parents), to add with dp-state.
    - Cost (`profile_modes.dart ef`, ns/trial, AOT | Wasm -O4): fixed d=1
      50 | 41, fixed d=3 76 | 65, hgf-2 d=1 802 | 1265. pyhgf JAX f64 on the
      same trials (recording, as JAX always does): 296, 434, 1937.
    - Regression check (A/B against a copy with the hot-path changes
      reverted, interleaved runs): AOT within noise on every mode. Wasm: the
      filter modes within noise; recording 3–7% slower, not fully pinned
      down (the vector-recording hook explains part; it now sits in `_run`
      as a never-inlined call behind a loop-invariant flag).
  - [x] categorical-state. Done 2026-11-06, following JAX (rshgf has no
        nodalised categorical node). `Network.addCategoricalState(nCategories,
        ...)` adds pyhgf's `2n + 2` nodes in pyhgf's order: the categorical
        input, n binary nodes (its value parents), their n continuous value
        parents, one shared volatility parent (pyhgf's docstring says
        `3n + 2`). 7 fixtures: n = 3 under unbounded / eHGF / standard /
        mean-field updates, n = 4 (pyhgf's default), missing observations,
        and a categorical node followed by a continuous HGF.
    - **Vector store:** `VectorField.alpha` (own offsets); the categorical
      node's `VectorField.mean` holds the one-hot observation until its
      posterior replaces it with σ(μ) of each value parent, as pyhgf does.
      Scalar `NodeField.klDivergence` and `NodeField.surprise` (not in the
      default recorded fields: record them explicitly).
    - **Steps:** `predictionErrorCategorical` (indicators and `observed` to
      the binary nodes) and `posteriorCategorical` (α from ν = δ/Δ − 1, KL
      divergence, summed binary surprise), deferred to the end through the
      same replayed move loop as ef ([P3](upstream/README.md#p3)).
    - **Math:** `logGamma` (Lanczos, g = 7), `gammaSign`, `digamma`
      (recurrence + asymptotic series, reflection below 0),
      `dirichletKullbackLeibler` in log space: equal to pyhgf's where
      pyhgf's is finite, finite where pyhgf's Γ ratio overflows to NaN
      ([P13](upstream/README.md#p13)).
    - **Differences from pyhgf, all upstream bugs:** a categorical node may
      follow a continuous one (pyhgf crashes: [P7](upstream/README.md#p7),
      now reproduced); one node per `addCategoricalState` call, any number
      of them (pyhgf's `n_nodes > 1` is broken,
      [P10](upstream/README.md#p10)); the implied nodes take parameters
      (pyhgf ignores `binary_parameters`, [P11](upstream/README.md#p11)).
      Same as pyhgf: α = ±∞ on a missing observation
      ([P12](upstream/README.md#p12)). `categorical_test.dart` checks that a
      continuous HGF before the node, and a second categorical node after
      it, leave its trajectories bit-identical.
    - Not yet: `BatchNetwork` (rejects the step codes), `sample` (throws).
    - Cost (`profile_modes.dart categorical`, ns/trial, AOT | Wasm -O4):
      n = 3 1505 | 2360, n = 8 4806 | 7952. pyhgf JAX f64 (recording):
      6192 (n = 3), 20195 (n = 8); its jitted scan 5593 and 19377. The 2n + 2
      lgamma and n + 1 digamma calls of the KL divergence are a sizeable
      part; skip them when it isn't recorded, if that ever matters.
    - **Regression check (A/B, pinned core):** AOT filter modes within
      noise; AOT recording ~7% slower (278 → 296 ns/trial) with *fewer*
      instructions and ~20% more branch misses, i.e. code layout, not work.
      Moving the vector-kind step codes (10–14) out of the inlined
      `_dispatch` into a never-inline `_dispatchVectorStep` recovered
      ~4 ns (→ 292). Wasm -O4: every mode within noise of the baseline.
  - [x] Dirichlet process (`dp-state`). Done 2026-11-06, following JAX
        (rshgf has none). `Network.addDpState(batchSize, alpha,
        sensoryPrecision)`, then the clusters with
        `addEfState(nNodes: batchSize, valueChildren: [dp])`, as in pyhgf
        (`NetworkSpec`: ef-state nodes take `value_children`). 6 fixtures:
        3 clusters, pyhgf's defaults (10 clusters, α = 1), more openings
        than clusters, sensory precision 3, missing observations (patched
        JAX, [P14](upstream/README.md#p14)), and dp followed by a continuous
        HGF.
    - **Cluster proposals:** pyhgf's `get_candidate` weighs 20000 proposals
      drawn from `random.key(42)` on every trial (the same draws each time).
      `lib/src/jax_random.dart` ports JAX's threefry-2x32 (partitionable
      mode, the default since JAX 0.5), `split`, and float64 `normal` with
      XLA's `erf_inv` (Giles' polynomials, coefficients read off the
      compiled HLO). The draws match JAX to ≤ 4 ulp, not bit for bit: XLA's
      CPU backend fuses the Horner steps into FMAs and has its own `log1p`;
      Dart has neither. Drawn once per process (`DpProposals.instance`).
      pyhgf's own tests pin the legacy PRNG mode and expect float32 values
      ([P15](upstream/README.md#p15)).
    - **Store:** scalar `NodeField.alpha`, `sensoryPrecision`, `nTotal`,
      `nActiveCluster`; `VectorField.n`, `expectedMeans`, `expectedSigmas`,
      `activated`, one per cluster, sharing `_dpStart`. Clusters reuse the
      ef-state store; the dp step writes their mean, `observed` and, for a
      new cluster, `xis`. Openings past `batchSize` only count (pyhgf's
      out-of-bounds writes are dropped).
    - **Steps:** `predictionDp` (cluster means and sigmas from the parents'
      `xis`) and `predictionErrorDp` (assignment), in
      `_dispatchVectorStep`. As in pyhgf, an ef-state node without parents
      takes its step on the first update pass even when it has children,
      so the clusters run right after their dp node.
    - **Differences from pyhgf:** missing observations are skipped (pyhgf
      clusters them, and a NaN opens a NaN cluster: P14); a dp node may
      follow a continuous one (pyhgf crashes: [P7](upstream/README.md#p7));
      a cluster count other than `batchSize` fails at `build()` (pyhgf:
      broadcasting error in the scan, [P16](upstream/README.md#p16)).
      Clusters must be univariate with a fixed learning rate. `dp_state_test`
      checks that a continuous HGF before the node, and a second dp node
      after it, leave its trajectories bit-identical.
    - **The W constraint held:** pyhgf switches branches on and off through
      the clusters' `observed` flags, not by changing the schedule, so the
      int-coded schedule and per-step dispatch needed no change.
    - Not yet: `BatchNetwork` (rejects the step codes), `sample` (throws).
    - **Cost** (`profile_modes.dart dp`, µs/trial, 300 trials):

      | | 3 clusters | 10 clusters |
      |---|---|---|
      | pyhgf JAX f64 (`input_data`) | 3820 | 4447 |
      | hgf.dart AOT | 1281 | 1466 |
      | hgf.dart Wasm -O4 | 1827 | 2365 |

      A straight port took 2625 / 6128 µs on AOT. What brought it down:
      each cluster's two rows of 20000 densities are cached, keyed on its
      (mean, sigma), so only the cluster that learned is recomputed (same
      sums in the same order, so the same result); the four min-max passes
      became one (`max(v − min) = max − min` under monotonic rounding);
      the top-1000 quickselect runs on the ~1600 weights above a cutoff from
      a stride sample, exact because everything at or above the 1000th
      largest passes it (375 → 125 µs); `/ −2` became `· −0.5`. What is left
      is about 3 exps and 4 divisions per proposal per trial. 320 KB of
      cache per cluster.
    - **Regression check (A/B against HEAD, pinned core):** AOT recording
      ~6% faster, unbounded and categorical within noise; standard, eHGF,
      2-node and ef d=3 3–6% slower but with 3–5% *fewer* instructions and
      fewer branch misses (code layout again, as with categorical). Wasm
      -O4: every mode within noise.

  These need vector-valued attributes (`xis`, `alpha`, cluster means, ...):
  one side store per vector field (offsets per node, as CSR), recorded in
  `Trajectories`; these nodes are few per network, so they live outside the
  scalar hot path.
- [x] Custom coupling functions: `Coupling` interface, `CustomCoupling`
      (g, g', g'' plus a finite-difference `check()`), named in
      `NetworkSpec` via `build(couplings:)`. The named enum keeps its fast
      path (no measurable change). Fixtures: sin and softplus, against JAX
      autodiff.
- [x] Generative mode: `Network.sample` (Bernoulli / Gaussian draws from
      the predictive distribution, seeded `math.Random`), and
      `saveState`/`restoreState` for several futures from one state.
      Checked by replaying the draws through `inputData` (identical
      trajectories) and by moment tests; random streams can't match JAX.
- [ ] Per-child coupling functions, as JAX allows, if anyone needs them.
- [ ] One fixture per new feature in `tool/parity/gen_fixtures.py`, and each
      new node type added to the benchmark suite.
- Accept when parity holds on VM, dart2js and dart2wasm, and there is no
  ns/trial regression on `benchmark/bin/profile_modes.dart`.

### Phase W: performance, Wasm first

- **W1 done, W2 done, W3 done for the unbounded update (2026-11-05).**
  ns/trial from `profile_modes.dart`, AOT | Wasm -O4:
  standard 185 | 308; eHGF 225 | 365; unbounded 645 | 1030;
  2-node floor 79 | 130; recording, reusing a `Trajectories`, 260 | 505.
  Mean-field is within ±10% of relaxed on both. Parity is unchanged: the
  max rel err vs JAX per fixture is the same as before, 0–4e-7.
  `melos run bench`, 3-level 10k series: AOT 13.8 → 9.20 ms, Wasm
  24.2 → 13.6 ms; batch loop on Wasm 1109 → 549 ms.
  - **Benchmark artifact (fixed):** on the benchmark's 3-level spec, relaxed
    eHGF goes NaN after 48 trials and relaxed standard after 2229, in pyhgf
    as well. The earlier standard/eHGF numbers and the "mean-field is 20%
    slower on Wasm" puzzle were measuring NaN propagation, which Wasm runs
    faster. `profile_modes` now uses ω2 = ω3 = −6 on 3000 trials, where all
    modes stay finite, and warns if a mode goes non-finite. The gate
    benchmarks use the unbounded update, which stays finite.
  - **Fixed:** CSR strength columns were assigned through a record in
    `_compile`. dart2wasm's TFA then lost the exact type, so every `_vpK[e]`
    read was a `call_indirect` returning a *boxed double*.
    Rule: assign hot-path columns straight from a typed-data constructor.
  - **Fixed:** `vm:prefer-inline` doesn't reach dart2wasm, so
    `wasm:prefer-inline` sits beside it.
  - **Fixed:** `fastExp` uses `tableExp` on dart2wasm (see the runtime
    facts). Write float coefficients as double literals: dart2wasm doesn't
    fold `1 / 6` (BoxedInt.toDouble calls).
  - **W3 (unbounded update):**
    - S/(S+P), 1/(S+P) and log(S+P) in linear space, with a log-space
      fallback above logS = 700 (fixture `continuous_2level_unbounded_overflow`;
      mutation-checked on expansion 1 and the x* expansions);
    - `logT = 0` at t = 1;
    - wArg without logs;
    - no exp(0) in the softmax;
    - `lambertW0` stops when the step is ≤ 1e-12·|w| (≈4 instead of 6
      iterations, 1 ulp from pyhgf).
  - **Recording:** the recorder stages 64 trials time-major and then writes
    each node-major series a block at a time, instead of one strided store
    per value. On Wasm the stage copy is a `setRange`. Also
    `inputData(into: traj)` reuses a `Trajectories`, so there are no
    first-touch page faults (playground re-runs). On the 10k series, AOT
    recording went from ~430 to ~200 ns/trial over the filter, and to ~70
    with `into:`.
  - **Inherent to dart2wasm:**
    - Wasm GC `array.get` is always bounds-checked;
    - once any view exists in the program, reads of Float64Lists held in
      fields load `_offsetInElements` (lists passed straight as arguments
      keep their exact type). Removing all views gains 8–10%, which isn't
      achievable in real apps ([D1](upstream/README.md#d1));
    - i64→i32 index wraps;
    - top-level `final` tables (`_pow2`, `_exp2Frac`) are null-checked at
      every use, with the initialiser inlined there, ~1.5% of the eHGF
      profile ([D3](upstream/README.md#d3)).
  - **Upstream (pyhgf):** `lambert_w0` returns NaN for z ≳ 2.7e151 because
    `f1²` overflows; the unbounded update then drops that expansion
    ([P2](upstream/README.md#p2)).
  - **Upstream (pyhgf), relaxed eHGF diverges.** The eHGF increment
    re-predicts the child's volatility as `t·exp(κμ_b + ω̃)`. The relaxed
    prediction includes the MGF terms `Σ κ²/(2π̂_b)`, which the re-prediction
    leaves out. So "at μ_b = μ̂_b the re-predicted precision is the child's
    marginal predicted precision" (the docstring) holds only under
    mean-field. As a result:
    - in relaxed mode the increment is floored at 0 on ~95% of trials, so
      volatility parents never gain precision;
    - the 3-level continuous HGF then goes NaN on every ω setting tried
      (trial 44 on USD/CHF, `continuous_3level_eHGF` fixture), in JAX and
      in Dart alike.

    (2026-11-18: pyhgf adopted the fix in #480; the flag is gone and the
    terms are always on. What follows is the history.)
    **Implemented as the opt-in `Network.ehgfMgfCorrection`** (off by
    default, so the default engine keeps pyhgf parity). It adds
    `Σ_p κ_p²/(2π̂_p)` over all of the child's volatility parents to ω̃,
    in relaxed mode only. The fixtures below come from pyhgf JAX with the
    same patch applied to `precision_update_ehgf` (mean-field left alone),
    and Dart matches them to 1e-9:
    - `continuous_3level_eHGF_mgf_correction`;
    - `..._two_volatility_parents_...`, with a second parent at κ = 0.5;
    - `continuous_3level_mean_field_eHGF_mgf_correction`, where the flag is
      a no-op.

    Demo: `example/ehgf_mgf_correction.dart`. The stock update goes NaN at
    trial 44; corrected, it stays finite and x2 gains precision on 586/614
    trials instead of 28. The patch in `gen_fixtures.py` is the shape of the
    upstream PR; rshgf needs the same change. If upstream adopts it, flip
    the default and regenerate the fixtures.
  - Tools: `profile_modes.dart` is platform-neutral (takes a mode arg),
    and `tool/web/run_wasm.mjs` passes args. Profile with
    `--no-strip-wasm`, and disassemble with the SDK's
    `bin/cache/dart-sdk/bin/utils/wasm-opt --all-features --print`.
  - Left, optional: an AOT breakdown of the unbounded update with `perf`.
- [x] **W1: find out why Wasm is 2× slower.** Answer: there was no single
      cause. Exp/log are JS imports, a lost exact type caused boxed doubles,
      and inlining pragmas were missing; all are fixed above. What remains
      (~1.6×) is mostly inherent to dart2wasm's typed-data access.
      The suspects were checked as follows:
  - typed-data views: inherent, see above;
  - the `switch` dispatch: a `br_table`, cheap;
  - the record destructuring in the trajectory copy: replaced by the
    staged recorder.
- [x] **W2: ship `-O4` for Wasm release builds.** `melos run
      test:wasm-release` compiles `packages/hgf/tool/parity_check.dart` (the
      parity suite as an app; `fixtureMismatches` in
      `test/src/parity_check.dart` is shared with `web_parity_test.dart`)
      with `-O4` and runs it under Node: 34/34 match. The playground:
      `flutter build web --wasm --release` defaults to **`-O2`** (checked on
      Flutter 3.47.9 with `-v`), so `build:playground`, `bench:playground`
      and the Pages workflow pass `-O4` explicitly (filter 6–8% faster,
      see phase 5).
- [x] **W3: cut transcendentals in the unbounded update.** Done (above). The
      standard/eHGF updates have one exp per node and nothing to cut.
- [x] **W4: batched lock-step engine** (`BatchNetwork`), scalar version done
      2026-11-05. B copies of a network with the same graph, stored
      `[field][node][element]`. Per element: initial values, coupling
      strengths (κ/α can be fitted), and optionally the observations
      (`perElement`). Also `inputData`, `surprise` (per-element totals and
      per-trial values, via `ResponseFunction.batchSurprise`) and `step`.
      No recording. Each element matches `Network` bit for bit; checked on
      all fixtures with perturbed parameters, per-element data and missing
      observations, on VM, dart2js, dart2wasm and `-O4`
      (`test/src/batch_check.dart`).
  - **What worked: stage-wise kernels.** The first version looped
    element-outermost inside each step (the scalar step per element, one
    dispatch per block). It gained only 7–20% on AOT and 5–15% on Wasm, so
    the per-step dispatch was never the cost. Each element's update is a
    chain of dependent exps and divisions, about 1,000 instructions long,
    too long for the CPU to overlap two elements. The kernels now run each
    stage (an edge's contribution, an exp, one Halley iteration of a
    block-wide `lambertW0`) across the block before the next stage starts,
    with per-element partial results in block scratch. Independent work
    then pipelines: `lambertW0` alone is 1.6× faster on AOT and 1.5× on
    Wasm. ns per element-trial (`benchmark/bin/batch_blocks.dart`,
    Network loop → BatchNetwork, block 256):

    | | AOT | Wasm -O4 |
    |---|--:|--:|
    | 2-level standard | 151 → 78 | 214 → 146 |
    | 2-level eHGF | 201 → 112 | 249 → 177 |
    | 2-level unbounded | 376 → 259 | 575 → 475 |
    | 3-level standard | 184 → 111 | 305 → 204 |
    | 3-level eHGF | 223 → 149 | 359 → 280 |
    | 3-level unbounded | 655 → 476 | 1029 → 883 |

    Block size: larger blocks help the unbounded update up to about 256,
    while eHGF is flat from 64 on. The default is 256.
  - Profile (AOT, unbounded, 2-level): the batched unbounded kernel 35%,
    libm exp/log 28%, `lambertW0` 13%, prediction 12%. What remains is
    mostly divisions and the libm calls (each spills the live XMM
    registers).
  - The batch scenario: 1,000 ω × 1,000 trials, 2-level unbounded
    (`melos run bench`, `docs/benchmark_results.md`):

    | | loop of `Network` | `BatchNetwork` |
    |---|--:|--:|
    | AOT, 1 isolate | 360 ms | 263 ms |
    | AOT, 8 isolates | 88.2 ms | **62.2 ms** |
    | JIT, 8 isolates | 128 ms | 92.7 ms |
    | Wasm -O4 | 554 ms | 443 ms |
    | JS | 785 ms | 500 ms |

    For comparison, JAX `vmap` takes 133 ms in f64 and 37.6 ms in f32. So the
    batch on 8 isolates is 2.1× faster than JAX f64 `vmap`, and JAX f32
    is still 1.65× faster (it was 2.3×). On one isolate, Dart is 2× slower
    than JAX f64 `vmap`: XLA vectorises exp/log over the batch.
  - **Vector-node constraint, kept:**
    - the batch shares the network's graph arrays and int-coded schedule;
    - step codes above `_kLastBatchedStep` make the constructor throw
      `UnsupportedError`, so networks with new node kinds fall back to
      `Network` until those kinds get batched kernels;
    - dispatch is still per step, so a schedule swap (dp-state) stays
      possible;
    - a vector side store would be `[offset][element]`, next to the
      columns.
  - The scalar engine's unbounded mixture moved into `_Unbounded.mix` (no
    measurable change on AOT or Wasm).
  - [ ] Open: an AOT-only `Float64x2`/`Float32x4` variant. It needs a SIMD
    exp/log without bit casts (dart2wasm emulates SIMD, so AOT only).
    `Float64x2` measured 1.3× on mul-add, and results would no longer be
    bit-identical to `Network`. Only worth it if fitting throughput on
    desktop is the bottleneck; phase 7's GPU kernel targets the same
    layout.
  - [ ] Optional, both engines: cache `exp(ω)` for nodes without volatility
    parents (constant over trials at Δt = 1). That saves 2 of about 16 exps
    per trial in the 2-level unbounded network.
- [ ] **W5 (deferred): float32 mode.** Only pays off with SIMD, so AOT only
      for now. Semantics change: the 1e-128 variance floor is below float32's
      range (it flushes to 0, as in JAX f32). It needs its own fixtures from
      JAX's default float32 mode, with a looser tolerance.
- [ ] Optional upstream: suggest the rshgf hot-path fixes to pyhgf
      ([R2](upstream/README.md#r2)).

Reference: `vector_math`/`vector_math_64` are fixed-size (2–4) graphics
types without exp/log, so they don't help the nodalised engine or arbitrary
layer widths. They're a useful idiom reference for typed-data/SIMD code
(W4, phase 7).

### Phase 5: Flutter playground (teaching / real time)

First version done 2026-11-06.

- [x] `packages/hgf_widgets`:
  - `TrajectoryPlot`: a `CustomPainter` (as in liblsl.dart's
    `signal_viewer`), no chart library. Each layer (line, points, band
    `μ ± scale/√π`, reference line) is reduced to at most two points per
    pixel column (`SeriesReducer`, min/max in order, so spikes survive),
    then drawn with `drawRawPoints` / triangle-strip `Vertices`. Linked
    hover cursor with a readout; `limit` for playback; `revision` for data
    overwritten in place.
  - `HgfTrajectoryView`: one panel per node, top level first, plus the
    total surprise (pyhgf's `plot_trajectories`). Colours by role (belief,
    observation, surprise), CVD-checked, stepped for light and dark.
  - `NetworkGraph` + `NetworkLayout`: inputs at the bottom, value edges
    solid, volatility dashed, shapes by kind, tap to select, captions.
  - Needed `Network.valueParentsOf` & co. (read-only edges, strengths,
    `couplingOf`) in `packages/hgf`.
- [x] `apps/hgf_playground`: presets (binary 3-level, continuous 2- and
      3-level) on simulated data (reversal learning; a random walk with
      calm/volatile phases) with the hidden truth overlaid; CSV loading
      (NaN = missing); sliders for ω, μ₀, π₀, ρ, λ, π_u and the coupling
      strengths; the volatility update scheme; trial-by-trial playback with
      `predict`/`step` (tested to record exactly what `inputData` does);
      runaway/NaN warnings; light and dark themes following the system by
      default, overridable and saved (`easy_shared_preferences`); wide and
      phone layouts. Re-filters into the same buffers (`inputData(into:)`),
      records only the 3 plotted fields, and coalesces slider events to one
      re-filter per frame.
- [x] Frame time with the engine running each frame:
      `melos run bench:playground` (`?bench=N`, or
      `--dart-define=HGF_BENCH=N` on desktop: ω₂ dragged for 300 frames).
      Wasm release, headless Chromium (software raster), binary 3-level,
      at `-O4` (Flutter's default `-O2` in brackets):

      | trials | filter (median) | frame interval (median / p95) |
      |---|---|---|
      | 300 | 0.35 (0.38) ms | 16.6 / 20.0 ms (60 fps) |
      | 1 000 | 1.12 (1.22) ms | 16.6 / 19.6 ms (60 fps) |
      | 10 000 | 10.6 (11.3) ms | 23.0 / 27.8 ms (~43 fps) |

      Recording 3 fields instead of 7 took the 10k filter from 13.7 to
      11.3 ms. On the web, `FrameTiming` reports only ~20 of 300 frames
      with implausible durations, so the app shows the frame interval there.
- [x] Views for the vector node kinds (2026-11-06). `HgfTrajectoryView`
      plans its panels from the graph and folds implied nodes into the
      panel they serve:
  - **categorical:** each category's predicted probability (its binary
    parents' `μ̂`) with the observed category as a row of dots per
    category above it; the binary parents get no panels, their value
    parents (the logits) share one;
  - **dp-state:** observations coloured by the cluster they joined (where
    `VectorField.n` grew), and each open cluster's predicted mean ± sd
    (`expectedMeans`/`expectedSigmas`, from the trial after it opened);
    the clusters get no panels;
  - **ef-state:** observations and, before each, the mean ± sd implied by
    the previous trial's `ξ` (one line per dimension for d > 1);
  - categories and clusters take the 8-slot categorical palette in fixed
    order (`HgfColors.categories`, light and dark steps), past 8 a grey
    overflow; no surprise panel when no node defines one (dp/ef only);
    `BandLayer.bounds` reads out its half-width (it read the lower bound);
    `PlotLayer.readoutGaps: false` keeps sparse layers out of the readout.
- [x] Playground presets for them: *Categorical HGF (3 outcomes)*
      (simulated: one likely outcome that switches), *Dirichlet process*
      (4 cluster slots, α = 0.1, ν = 3; simulated: Gaussian sources visited
      in turn, which it recovers as 3 clusters of 50 on the default 150
      trials), *Exponential family* (ν = 10 on the random walk, to contrast
      with the HGF's adaptive learning rate). Sliders for α and π_s (dp)
      and ν (ef); edits now live in a per-node map on top of the preset,
      so implied nodes are editable too. Playback (`predict`/`step`)
      records the vector fields as well, tested equal to `inputData`.
      CSV loading takes category indices for categorical inputs.
      `?preset=<id>&trials=N` links to a preset on the web.
  - dp-state is slow for live re-filtering: ~375 ms for 150 trials on Wasm
    (pyhgf's 20 000 proposals per trial), so the preset caps trials at 1000
    and starts at 150. A web worker (below) would keep the UI responsive.
  - The categorical preset's shared volatility parent uses ω = −8: at
    pyhgf's −4 the unbounded update runs away by trial ~300, at −6 by
    ~2400 (the P17 structure: binary HGFs under a volatility parent).
- [x] Fitting view (2026-11-07): see Phase 6.
- [x] Zoom and pan on the time axis (2026-11-19, see "Zoom and pan on the
      time axis" under Phase 9). Editable structure (add/remove nodes) is
      the model builder's (Phase 9).
- [ ] Next: export as PNG (CSV of the trajectories, fit results and
      recoveries: done 2026-11-10); a guided "lessons" mode for teaching;
      measure desktop (GPU)
      frame times (`flutter run --profile --dart-define=HGF_BENCH=10000`);
      if 10k-trial drags must hold 60 fps on Wasm, filter in a web worker
      or the engine needs to get faster there.
- Found with it: [P17](upstream/README.md#p17), the default unbounded
  update runs away on binary 3-level HGFs (pyhgf too), and on the
  categorical node's implied network, which has the same structure.

### Phase 6: fitting probe (`packages/hgf_fit`)

First part done 2026-11-06: MAP estimation.

- [x] Objective: `HgfModel` (network + `ResponseModel` + free `Parameter`s)
      and the negative log posterior `−log p(responses | x) − Σ log p(xᵢ)`,
      evaluated for many (subject, point) pairs in one `BatchNetwork` pass
      (`negLogPosterior`), with an optional Jacobian term for samplers.
  - Parameters target node fields (`tonicVolatility`, initial `mean`,
    input `precision`, …), value/volatility coupling strengths, or response
    parameters; one parameter may set several targets.
  - Priors: `Normal`, `TruncatedNormal` (normalised with an accurate
    `log(Φ(b) − Φ(a))`), `Uniform`, `HalfNormal`, `LogNormal`, `GammaPrior`,
    `Flat`; transforms (identity, log, logit) follow the support.
  - Response models read their parameters per element (the built-ins in
    `package:hgf` hold one fixed value): `GaussianReadout` (the user's first
    priority; noise precision fittable), `BinarySoftmaxReadout` (β
    fittable), `ObservationSurprise` (perceptual fit without responses),
    `ResponseModel.fn` for custom ones. Each simulates responses too
    (`HgfModel.simulate`, via `BatchNetwork.step`).
  - Subjects may have their own series, missing observations, lengths and
    time steps; elements are grouped into one batch per (length, time
    steps).
- [x] Gradients: central finite differences in the same pass
      (`BatchedObjective`, `2k + 1` elements per gradient, one-sided where
      the stencil hits `+∞`). Checked against a Richardson estimate to 1e-5.
- [x] Optimisers: `Lbfgs` (Armijo backtracking with cubic interpolation,
      gradient at every trial point so an accepted step costs no extra
      pass) and `NelderMead` (adaptive coefficients; the reflection,
      expansion and both contractions requested together, so one pass per
      iteration). Both are `sync*` generators yielding evaluation requests:
      `fitMap` advances every subject's optimiser in lock step and answers
      all pending requests with one batched pass. `restarts:` adds starts
      drawn from the priors.
- [x] Parameter recovery on simulated data
      (`example/parameter_recovery.dart`, tests): the notebook's 20 agents
      give r = 0.95 for ω₂ and r = 0.92 for β (MAP; the notebook uses NUTS);
      L-BFGS and Nelder–Mead agree. A continuous 2-level HGF with a Gaussian
      readout recovers ω and the response precision, provided the inputs
      are noisy enough: with input precision 1e2 the learning rate stays
      near 1 whatever ω is, and ω isn't identifiable.
- [x] Compared with pyhgf + JAX (`melos run bench:fit`): single thread,
      AOT, binary 2-level, 320 trials.

      | agents | hgf_fit L-BFGS | JAX f64 grad + SciPy L-BFGS-B | hgf_fit Nelder–Mead |
      |---|---|---|---|
      | 20 | 29 ms, 15 passes | 94 ms, 51 calls (+0.8 s compile) | 113 ms |
      | 200 | 292 ms, 17 passes | 1566 ms, 126 calls | 1115 ms |

      JAX's objective at hgf_fit's estimates equals hgf_fit's to 3e-13;
      hgf_fit's optimum is equal or lower for every agent. Finite
      differences cost `2k + 1` filters per gradient, so the lead narrows as
      `k` grows; exact gradients (below) would remove that factor.
  - Found on the way: `sigmoidInverseTemperature`'s two non-integer `pow`s
    cost 46 ns per trial, more than the binary 2-level filter itself
    (43 ns). Now `σ(β · logit x)` (in `package:hgf`, agrees to 1e-13).
- [x] Laplace approximation (2026-11-06): `laplace(model, mapFit)`.
  - Hessian by central second differences of function values on the
    unconstrained scale, `2k² + 1` elements per subject, every subject in
    one pass (`BatchedObjective.hessians`; cheaper and `O(h²)`, unlike
    forward differences of gradient stencils at `(k+1)(2k+1)`).
  - Covariance `H_y⁻¹`, natural-scale standard errors by the delta method,
    intervals `y ± z·sd` mapped through the transforms (they respect the
    support), correlations, and the log evidence. The MAP is a mode on the
    natural scale, so the evidence is the natural-scale Laplace
    `−f + (k/2) log 2π − ½ log det H_x`, computed from `H_y = J H_x J`.
    A Hessian that isn't positive definite gives NaN, not garbage.
  - Checked against grid quadrature of the exact evidence (density on the
    unconstrained scale with the Jacobian): within 0.002–0.008 nats on
    well-identified binary 2-level fits, 0.08 on a weakly identified one;
    standard errors within 2% (13%). 95% intervals cover 92–98% of true
    values over 40 simulated agents (4 seeds). Model comparison: fixing ω
    at the truth beats fitting it by ~2.4 nats per subject (Occam), and a
    wrong fixed ω loses by ~80 nats per subject.
  - Cost: ~0.4 ms per subject for the Hessian pass at k = 2.
- [x] NUTS (2026-11-06): `sampleNuts(model, subjects)`.
  - Stan's algorithm, ported from `base_nuts.hpp`: multinomial sampling
    (biased progressive at the top level), the generalised no-U-turn
    criterion with the extra checks across merged subtrees, divergence at
    an energy error > 1000, dual averaging (δ = 0.8, γ = 0.05, t₀ = 10,
    κ = 0.75), the step-size doubling/halving heuristic after each metric
    update, and the 75 / 25·2ⁿ / 50 warmup windows with Stan's shrinkage.
    Unit, diagonal (default) or dense metric.
  - Each chain is a `sync*` generator yielding one leapfrog step (point +
    gradient) at a time, the recursive tree builder via `yield*`; the
    driver answers every running chain of every subject with one
    `BatchNetwork` pass. Draws of a subject are bit-identical whether it is
    sampled alone or with others (tested).
  - Forward differences by default then (`Gradients.forward` now; exact
    gradients replaced them as the default, see below; `k + 1`
    filters per step instead of `2k + 1`): leapfrog with any deterministic
    force is reversible and volume preserving, and the multinomial weights
    use the exact density, so the chain stays exact; only efficiency could
    suffer, and it doesn't measurably (same leapfrog steps per draw as
    central differences, 1.6× less time).
  - Diagnostics are ArviZ's estimators (rank-normalised split R̂, bulk and
    tail ESS, MCSE, plus E-BFMI), checked against arviz-stats 1.3 to 1e-9,
    with ties and odd chain lengths. Export: `NutsFit.toJson()` for ArviZ
    `from_dict` (a `subject` dimension), `PosteriorDraws.toCsv()` in Stan's
    column layout.
  - Checked: posterior means within 4 MCSE of grid quadrature and sds
    within a few %, second moments of Gaussians unbiased over long runs
    (z-scores ~ N(0, 1) for all three metrics), and the 20-agent posterior
    agrees with PyMC's and NumPyro's (rms z of the 40 means ≈ 1.1).
  - Found with it: on this input sequence the binary 2-level HGF's
    likelihood jumps by ~500 nats between ω₂ = 0.35 and 0.36 (a
    bifurcation of the μ₂ trajectory, not a NaN). With the notebook's prior
    (upper bound 2), weakly identified agents' trajectories reach it and
    NUTS reports divergences there; they carry no posterior mass, but a
    tighter upper bound avoids them.
  - Performance (`melos run bench:nuts`, one core, 20
    agents × 4 chains × (1000 + 1000)): hgf_fit 64 s; NumPyro (joint
    40-d model, exact gradients, jitted) 147 s + 7.5 s compile; PyMC (the
    notebook's `wrap_jax` route) 214 s. But per draw the joint samplers
    get 3× the bulk ESS (median 5806 / 5515 vs 1922: long joint
    trajectories, 15 leapfrog steps per draw vs 4.5 per agent, make draws
    antithetic), so in ESS/s (median) NumPyro 39.5 > hgf_fit 30.0 > PyMC
    25.8. Posterior means agree with both (rms z 0.94 / 1.10).
    Central differences took 101 s for the same draws per step count.
- [x] Exact gradients (2026-11-06): hand-written forward-mode tangents of
      every batched update step (`BatchNetwork(tangents: k)`,
      `batch/batch_tangents.dart`).
  - Fused with the primal: each `_t*` kernel computes exactly what its
    `_b*` kernel computes (bit-identical, tested) plus the derivatives,
    stage-wise: per-element partials into coefficient arrays, then a tight
    element loop per direction. Tangents are `[node][direction][element]`.
  - Derivatives of the function as computed: branches pass the side taken,
    active clamps pass nothing, Lambert W contributes `W/(z(1+W))`.
    Variances can reach 1e300, so tangents are formed as `π̂ (π̂ dV)` and
    `(dx − (x/V) dV)/V`, never through `1/V²` (which underflowed and gave
    wrong tangents on `constant_bias_eHGF` and the overflow fixture before).
    Non-linear value coupling needs g''': `Coupling.d3f`.
  - Response functions report partial derivatives, not tangents
    (`batchSurprisePartials`, `SurprisePartials.add(node, field, ∂s/∂x)`);
    the engine contracts them. Calling `getTangent` per direction made
    `TotalGaussianSurprise` cost more than the filter.
  - Directions no seed moves are skipped (`_scanSeeds` at reset), as are
    zero coupling / autoconnection seeds: a response parameter (β) costs
    nothing in the filter.
  - Checked: every tangent field of every node and the total surprise
    against Richardson central differences on the 37 batchable fixtures, 6
    directions each (ω, drift, μ₀, π₀, α, κ), on the VM, dart2js and
    dart2wasm; the gradient of every built-in response; `hgf_fit`'s
    objective gradients (all priors and transforms, Jacobian on/off, three
    update modes with 5 parameters, missing data, time steps, response
    parameters, overwritten targets, `ResponseModel.fn`). Two fixtures
    need care: `continuous_2level_eHGF` turns chaotic after ~150 trials
    (finite differences disagree with each other at every step; checked on
    its first 120 trials), and the binary 3-level ones sit in P17's runaway
    regime (tangents ~1e8; differences converge onto them only below
    h = 1e-5).
  - Cost per element-trial, AOT (`benchmark/bin/tangent_cost.dart`): one
    direction ≈ the primal's arithmetic again (the exps are shared), each
    more about half to two-thirds of that. Two directions: 155 ns vs 195 ns
    for forward differences on the binary 2-level model, about level on
    continuous 3-level standard/eHGF, 764 vs 942 ns with unbounded updates.
    Wasm keeps the same ratios. Per direction this is about 330
    instructions on the binary model; a fused per-element direction loop
    and the element-innermost layout cost the same, so the arithmetic is
    the floor. Reverse mode would only pay for many parameters.
  - End to end: MAP 29 → 13.7 ms (20 agents), 292 → 120 ms (200 agents);
    NUTS 64 → 43.7 s, ESS/s 30.0 → 43.0 (median), 12.9 → 23.0 (min);
    NumPyro, same session: 145 s, 39.9 / 18.7.
  - Not done: the Laplace Hessian still uses second differences of values
    (`2k² + 1` plain elements); central differences of exact gradients
    would be more accurate but not cheaper for small k.
- [x] Hierarchical models (2026-11-06): `HierarchicalModel` over a
      subject-level `HgfModel` (`lib/src/hierarchical.dart`,
      `empirical_bayes.dart`).
  - Parameters are pooled (each subject's value, on the parameter's
    unconstrained scale `y = T(x)`, from a `Population` `N(μ, σ²)` with
    hyperpriors on μ and σ: normal, log-normal or logit-normal populations
    by the parameter's transform), shared (one value, its own prior) or
    independent (as before). pyhgf's multilevel notebook is two pooled
    parameters: ω₂ normal, β log-normal.
  - `sampleHierarchical`: NUTS on the joint posterior (`2·pooled + shared +
    n·local` dimensions), non-centred by default (`z = (y − μ)/σ`) or
    centred. Each leapfrog step of every chain is one batched pass of
    `chains × subjects` elements; the per-subject gradients (exact) are
    chained into μ, σ and z by hand. `includePrior` keeps the pooled and
    shared parameters' own priors out of the subject objective.
  - `fitEmpiricalBayes`: type-II ML of the populations by Laplace-EM
    (subject modes in lock step, warm-started; one Hessian pass; closed-form
    `μ = mean ŷ`, `σ² = mean((ŷ − μ)² + Σᵢᵢ)`), via `HgfModel.withPriors`
    (shares the compiled batches). Recovers the sample moments of 60
    simulated agents to ~0.03.
  - Checked: the joint objective against a hand-written density, gradients
    against finite differences (centred and not, pooled/shared/independent
    mixes), prior recovery with a flat likelihood, centred = non-centred
    posteriors, and agreement with NumPyro and PyMC (`melos run
    bench:hier`).
  - Performance on the notebook's problem (10 agents × 320 trials, 4 chains
    × (1000 + 1000), one core, centred):

    | | wall time | leapfrog steps after warmup | bulk ESS min / median | ESS/s min / median | means vs hgf_fit (rms z) |
    |---|---|---|---|---|---|
    | hgf_fit `sampleHierarchical` | 52.3 s | 46400 | 2685 / 4047 | 51.4 / 77.4 | |
    | NumPyro | 62.0 s (+8.1 s compile) | 43840 | 2591 / 3468 | 41.8 / 55.9 | 1.11 |
    | PyMC (notebook route) | 102.8 s | 37612 | 2854 / 3936 | 27.8 / 38.3 | 0.83 |
    | hgf_fit `fitEmpiricalBayes` | 45 ms (7 iterations) | | | | |

    The per-step lead over NumPyro is smaller than in the per-agent
    benchmark (~1.3× vs 3.3×): JAX `vmap`s the 10 agents of each step
    together, and a 40-element pass costs hgf_fit 170 ns per element-trial
    (163 at 320 elements; the hierarchical layer itself adds nothing).
    With 320 trials per agent the agents are well identified, and centred
    beats non-centred (139 s, 2.5× the leapfrog steps); non-centred is
    the default for the usual case of little data per subject. NumPyro
    non-centred (seed 0) did not converge: 404 s, R̂ 1.61, min ESS 7
    (one chain stuck, likely started from its uniform(−2, 2) init with
    σ_ω up to e² near the ω₂ ≈ 0.355 cliff); not investigated further.
  - Not done: empirical Bayes with shared parameters (needs a gradient
    M-step); hyperpriors in EB (MAP-II); group-level covariates
    (regressions on μ).
- [x] Isolate-parallel passes (2026-11-06): `FitWorkers`
      (`lib/src/workers_io.dart`, `pass.dart`).
  - The drivers became `Program`s: `sync*` generators yielding `Pass`es
    (one `negLogPosterior` call each) and `Concurrent` streams. `runInline`
    answers them on the calling isolate (the synchronous functions, as
    before); a `FitWorkers` pool answers them on worker isolates
    (`workers.fitMap`, `.laplace`, `.sampleNuts`, `.sampleHierarchical`,
    `.fitEmpiricalBayes`, `.evaluate`). One copy of each driver serves both.
    Batch elements are independent, so the results are bit-identical
    (tested on every driver, mixed lengths, time steps, shared series,
    `ResponseModel.fn` closures, errors raised in a worker).
  - Two kinds of parallelism: each pass splits into contiguous slices of
    about equal cost (`minSliceTrials`, default 2048), and drivers with
    independent tasks (per-subject optimisers and NUTS chains,
    hierarchical chains) deal them, strided, into one stream per worker,
    each in lock step. All slices go into one queue; idle workers take one
    at a time.
  - The main isolate only routes. Letting it filter slices too stalled
    every stream: the drivers resume there, and a stream resumed after a
    local slice found every worker busy (their replies were still unread
    behind the microtask) and ran entirely on the main isolate. Even with
    the steal moved to the event loop, a busy main isolate holds the
    workers' streams back, so the default is one worker per processor.
  - Persistent pool, spawned once (the VM limits running isolates per
    group; the user hit this in liblsl.dart). Models (by `withPriors`
    family, sharing compiled batches) and subjects (in one message, so
    shared series stay shared) are copied to each worker once and dropped
    via a `Finalizer` when collected on the main isolate.
  - Measured costs (AOT, i7-7700, 4 cores / 8 threads): a slice-sized
    message round trip takes ~5 µs against ~350 µs of filtering per 2048
    trials; the drivers' serial share is ~3%. Typed data is always copied
    (`asUnmodifiableView` too; 80 MB in 7 ms).
    `@pragma('vm:deeply-immutable')` objects are shared, not copied:
    100k of them send in 1.3 ms against 33 ms for plain lists. That
    doesn't pay here, because only small typed lists cross per slice, and
    `Prior`/`ResponseModel` are user-extensible, which the pragma doesn't
    allow. Small batches cost more per element (b = 5: 229 ns,
    b = 40: 167 ns per element-trial), so more streams than workers lose.
  - `melos run bench:parallel` (150 + 150 draws for the NUTS rows):

    | job | 1 isolate | 2 workers | 4 workers | 8 workers |
    |---|---|---|---|---|
    | MAP, 20 agents | 12.8 ms | 1.56× | 1.55× | 1.80× |
    | Laplace, 20 agents | 4.6 ms | 1.83× | 2.16× | 2.64× |
    | NUTS, 20 agents | 7.44 s | 1.87× | 3.07× | 2.90× |
    | MAP, 200 agents | 115 ms | 1.82× | 3.60× | 3.66× |
    | Laplace, 200 agents | 48.9 ms | 2.02× | 3.84× | 4.57× |
    | NUTS, 200 agents | 72.0 s | 1.97× | 3.53× | 3.97× |
    | hierarchical NUTS, 10 agents | 11.7 s | 1.86× | 2.72× | 2.80× |
    | empirical Bayes, 10 agents | 35.4 ms | 1.51× | 2.04× | 1.80× |

    Four physical cores bound it at about 4× (8 workers add the usual
    hyper-threading gain on the large jobs). Small problems are limited by
    lock-step barriers and small batches. Full-length runs (4 chains ×
    (1000 + 1000), as in the PyMC/NumPyro comparisons): per-agent NUTS on
    20 agents 42.0 s → 13.8 s on 4 workers (3.0×), 13.3 s on 8;
    hierarchical NUTS 57.7 s → 21.8 s (2.6×), 21.6 s on 8. (Those
    comparisons ran NumPyro and PyMC on one core; NumPyro can run chains
    in parallel too, `chain_method="parallel"` with several host devices,
    not measured.)
- [x] Web Workers (2026-11-06): `FitWorkers` on the web.
  - One `FitWorkers` class over a `WorkerTransport` (`workers.dart`):
    isolates where `dart.library.io` exists, Web Workers where
    `dart.library.js_interop` does, none otherwise; the worker side is one
    `WorkerHost` for both. Without a script (or in Node) the pool runs
    inline, as before.
  - Workers can't run the page's code, so the worker is a program of its
    own: `package:hgf_fit/fit_worker.dart`, `runFitWorker()`, compiled with
    `dart compile js` or `wasm`; `FitWorkers.spawn(script:
    FitWorkerScript.wasm('fit_worker.wasm'))`. A Wasm worker starts from a
    blob-URL module that imports the `.mjs` loader, so nothing else ships.
  - Models cross as JSON: `Network.toJson`/`fromJson` in `package:hgf` (an
    exact copy: nodes after expansion, edges with both sides' strengths,
    settings, every field's initial value; bit-identical filtering on all
    61 fixtures, also with parameters changed after build) and `FitCodec`
    in `hgf_fit` (`toJson()` on the built-in priors, transforms and
    response models, decoders for custom ones; custom couplings and
    response functions by name; `ResponseModel.fn` can't cross). Subjects
    and slices go as typed arrays, each distinct series once.
  - Checked (`melos run test:web-workers`, in CI): every driver from a
    dart2js and a dart2wasm page with JS and Wasm workers, bit-identical
    when the worker is compiled like the page (MAP within 1e-5 across
    compilers); missing scripts, unserialisable models, undecodable custom
    types and errors thrown in a worker all reach the caller.
  - Found: dart2wasm loses `Expando<int>` values when that is the program's
    only Expando ([D7](upstream/README.md#d7)); the pool's ids are boxed.
  - `melos run bench:web-parallel` (headless Chromium, i7-7700, page and
    worker compiled alike, 150 + 150 draws):

    | job | Wasm main thread | 2 | 4 | 8 Wasm workers | JS main thread | 2 | 4 | 8 JS workers |
    |---|---|---|---|---|---|---|---|---|
    | MAP, 20 agents | 22.9 ms | 1.37× | 2.33× | 2.14× | 30.6 ms | 1.29× | 0.85× | 0.69× |
    | Laplace, 20 agents | 31.7 ms | 1.82× | 2.75× | 2.43× | 42.0 ms | 1.56× | 1.45× | 0.90× |
    | MAP, 200 agents | 209.5 ms | 2.28× | 4.04× | 4.42× | 251.4 ms | 1.85× | 2.83× | 2.77× |
    | Laplace, 200 agents | 302.6 ms | 2.33× | 4.17× | 4.84× | 358.6 ms | 1.92× | 3.02× | 3.40× |
    | NUTS, 20 agents | 12.90 s | 2.20× | 3.54× | 3.67× | 16.70 s | 1.70× | 2.37× | 2.30× |
    | hierarchical NUTS, 10 agents | 77.21 s | 2.13× | 3.29× | 3.28× | 95.90 s | 1.69× | 2.13× | 2.18× |
    | empirical Bayes, 10 agents | 89.8 ms | 1.76× | 2.47× | 2.03× | 125.2 ms | 1.41× | 1.88× | 1.30× |

    One Wasm worker is 1.15× the Wasm main thread (messaging included; why
    the main thread filters slower wasn't investigated), one JS worker
    0.97× its main thread: hence Wasm's gains at or above the core count,
    and the JS build's weaker scaling (a message costs more than between
    isolates). The Wasm main thread is 1.3× the JS one. `dart test`
    compiles its pages without the release flags, so speed-ups measured
    there are inflated; use the standalone page.
- [x] Fitting view in the playground (2026-11-07): a *Fit parameters*
      card.
  - Targets: the observations (`ObservationSurprise`, so the summed
    surprise panel plus the prior), or responses: simulated from an agent
    with the current sliders and a response parameter (β for binary,
    response noise for continuous; `GaussianReadout` /
    `BinarySoftmaxReadout` on x₀), which become the truth to recover, or
    loaded from a CSV.
  - Free parameters as chips: every non-input ω (on by default), μ₀, κ,
    the input π_u, the response parameter. Priors are centred on the
    preset's values, not the sliders' (so not on a simulated truth), and
    shown on hover.
  - MAP (L-BFGS, 3 restarts) + Laplace, or NUTS (4 chains × 500 + 500,
    started at the mode) with a progress bar and cancel. Each parameter
    gets its estimate, 95 % interval, R̂/ESS (NUTS) and a small plot of
    prior vs posterior (Laplace density or NUTS histogram) with the
    estimate and the truth; *Apply* moves the sliders to the estimates.
    Simulated responses are drawn on the input panel.
  - Fits run on a `FitWorkers` pool of 4: Web Workers from
    `fit_worker.wasm`/`.js` (built into `web/` by
    `apps/hgf_playground/tool/build_worker.sh`, in `build:playground`
    and the Pages workflow; 166 KB Wasm, 236 KB JS), isolates on desktop.
    If the worker doesn't load, on the main thread with `yieldInterval`.
  - Vector node presets (categorical, dp, ef) say why they can't be fitted
    (no batched kernels yet). Since 2026-11-10 the categorical preset can
    be (Phase 8); dp and ef still say why not.
  - For it, `hgf_fit` gained `FitWorkers.cancel()` / `FitCancelled`,
    `FitWorkers.yieldInterval` and `SamplingProgress`.
  - Found: a coalescing `Playground` swaps in new data at once but
    notifies at the next frame, so `Fitting` re-checks it at each entry
    point (regression test pumps that frame).
  - `melos run bench:playground-fit` (Wasm release, headless Chromium,
    i7-7700, 400 trials, simulated agent, same estimates in both modes):

    | fit | 4 Wasm workers | main thread | frame interval during the fit (workers / main) |
    |---|---|---|---|
    | binary 3-level, MAP + Laplace (3 params) | 52 ms | 146 ms | — |
    | binary 3-level, NUTS | 18.4 s | 49.0 s | median 16.7 / 17.7 ms |
    | continuous 3-level, MAP + Laplace | 81 ms | 96 ms | — |
    | continuous 3-level, NUTS | 11.1 s | 34.5 s | median 16.7 / 17.9 ms |

    Every true value fell inside its 95 % interval. The UI keeps 60 fps
    either way (max frame 80–120 ms, once).
- [ ] Next:
  - [x] batched kernels and tangents for ef-state and categorical nodes
    (2026-11-10, see Phase 8); dp-state still has none;
  - NUTS in the playground takes 11–18 s: fewer iterations by default,
    or more chains than workers;
  - [x] responses in the same CSV as the observations (a second column;
    2026-11-10, the column-mapping dialog, see Phase 8);
  - hierarchical fits in the playground (several simulated agents).

### Phase 7: GPU probe (go/no-go): **go** (2026-11-07)

`packages/hgf_gpu`. Commands: `melos run test:gpu`, `melos run
bench:gpu-web`, `melos run bench:gpu-native`, and
`tool/parity/gpu_f32_reference.py` for JAX f32 against f64.

**Design: codegen, not an interpreter.** `HgfKernel(network)` turns the
compiled network into WGSL, a little like XLA does for JAX:
- the update schedule and every edge are unrolled;
- each GPU thread is one batch element and keeps that element's whole
  state in registers while it loops over trials;
- the arithmetic is `BatchNetwork`'s, step for step, in f32.

Every per-element quantity sits in one `[slot][element]` storage buffer:
node fields, ω, drift, λ, coupling strengths, and the running response
total (a Kahan sum). Any of them can vary per element without
recompiling.

A dispatch loads only the slots that carry over between trials, which a
liveness pass at codegen time finds. It stores those slots plus the
beliefs a caller reads back. A series can therefore be split across
dispatches, which keeps each one under the browser's GPU watchdog.

`GpuBatch` keeps the initial state on the GPU and resets it with a
GPU-to-GPU copy on each call. Between calls, only the slots changed with
`setInitial` and friends cross the bus. One `GpuBackend` interface has two
implementations:
- `WebGpuBackend`: hand-written `dart:js_interop` bindings, because
  package:web 1.1's `webgpu.dart` only has the flag constants;
- `WgpuBackend`: ffigen bindings of `webgpu.h` and `wgpu.h`, wgpu-native
  v29.0.1.1, vendored under `third_party/webgpu`.

Supported now:
- continuous, binary and constant nodes;
- standard, eHGF (with the MGF option) and unbounded updates, relaxed or
  mean-field;
- every named coupling function;
- missing observations, per-trial time steps, shared or per-element data;
- `TotalGaussianSurprise` and `FirstLevelBinarySurprise`.

Not yet: ef-state, categorical, dp-state, custom couplings (Dart closures),
and tangents.

**Results (RX 7600 XT, RADV / Mesa 26.2.6, Chromium 156, i7-7700).**
These are end-to-end times, including the upload of new ω values, the
dispatch and the readback. The CPU comparisons are from
`docs/benchmark_results.md`: `BatchNetwork` on 8 AOT isolates 62 ms, JAX
f64 `vmap` 133 ms, JAX f32 `vmap` 37.6 ms.

| 1000 trials | B = 1 | B = 1000 | B = 64k | B = 10⁶ | ns / element-trial at 10⁶ |
|---|--:|--:|--:|--:|--:|
| 2-level unbounded, native | 1.8 ms | **2.2 ms** | 9.1 ms | 70 ms | 0.07 |
| 2-level unbounded, browser (Wasm) | 2.9–3.9 ms | **2.7–4.0 ms** | 11 ms | 100 ms | 0.10 |
| 3-level unbounded, native | 3.4 ms | 3.8 ms | 15 ms | 115 ms | 0.12 |
| 2-level standard, native | 0.9 ms | 1.0 ms | 3.6 ms | 42 ms | 0.04 |
| binary 3-level eHGF, native | 0.3 ms | 0.4 ms | 2.5 ms | 42 ms | 0.04 |

Browser times vary between runs by about one fence-polling interval
(2.7–4.0 ms at small B). Since 2026-11-10 `WebGpuBackend` polls the queue
while it waits (see Phase 8, Firefox): 2-level standard at B ≤ 1000 went
from 2.7 to 1.0 ms in Chromium.

- **Latency, not throughput, is the GPU's limit on small jobs.** One GPU
  thread runs one series at ~1.6 µs per trial (2-level unbounded). That is
  slower than one CPU core, so a single filter belongs on the CPU. The GPU
  catches up with one AOT core at about 6 parameter sets, and with 8 AOT
  isolates at about 30.
- **Browser fixed cost: ~2.5 ms per call.** It is one round trip to the GPU
  process, and it looks quantised by Chromium's fence polling. Waiting
  with `onSubmittedWorkDone` and then mapping cost two round trips, so now
  only the map is awaited. Native has no such floor (0.3 ms). *Update
  2026-11-10:* the floor was the browser's device polling, not the round
  trip; submitting an empty command list polls, and with that the round
  trip is 0.25–0.35 ms (Firefox: 100 ms → 0.25 ms; see Phase 8).
- **dart2wasm pitfall:** `toJS` on Dart typed data copies element by
  element (~80 ns per byte here, so 228 ms for 2.8 MB). Host arrays that
  get uploaded are JS-backed (`JSFloat32Array.withLength(n).toDart`), which
  makes the upload free. Readback copies with a JS `slice()` before
  `unmap`.
- **WGSL pitfalls:**
  - Tint rejects any infinite or out-of-range `f32` constant, even
    `bitcast<f32>(0x7f800000u)` and `3.40282347e38f`; naga accepts them.
    Non-finite results are flagged per element and reported through a
    3.4e38 sentinel.
  - WGSL doesn't guarantee NaN/∞ semantics, so finiteness is tested on
    the bits.
  - `log(1)` isn't exactly 0, so `logT` is selected.

**Accuracy (f32).** Totals for 1000 ω × 1000 trials against the f64
engine. pyhgf's own float32 mode (JAX's default) on the same problems is
the yardstick:

| scenario | GPU f32 vs f64: median / max rel | JAX f32 vs f64: median / max rel |
|---|--:|--:|
| 2-level standard | 3.3e-7 / 1.1e-6 | 8.9e-8 / 4.0e-7 |
| 2-level eHGF | 1.1e-6 / 5.3e-6 | 1.8e-6 / 1.0e-5 |
| 2-level unbounded | 9.6e-8 / 3.3e-7 | 6.9e-8 / 1.6e-7 |
| 3-level unbounded | 6.9e-7 / 2.0e-6 | 6.0e-7 / 8.0e-7 |
| binary 3-level standard | same 509 ∞, same 3 flips, max 0.012 | same |

Results by fixture:
- **All 31 parity fixtures with a GPU kernel are checked** on the GPU
  (wgpu-native) and on SwiftShader, 5 perturbed parameter sets each.
- **25 of them** stay within 1e-6 (tolerance 1e-5, because 1e-6 fails
  intermittently).
- **`continuous_3level_eHGF`** is non-finite in both f64 and f32, which is
  the known divergence (P1).
- **The other 5 can't be tracked in f32 by pyhgf either:**
  - `constant_bias_eHGF` and `unbounded_overflow` reach variances of
    1e250 / 1e-307 in f64, where JAX f32 returns ∞;
  - `continuous_2level_eHGF` is chaotic;
  - three binary fixtures run close to a runaway, and JAX f32 is 5e-4 to
    9e-3 off on them. **Fixed on the GPU (2026-11-09):** the error came
    from computing `1 − μ̂` by subtraction, which cancels near 1 in f32.
    Binary nodes now carry it as `π̂ / μ̂` (`π̂ = μ̂ · σ(−s)`), and the
    three fixtures match f64 to ~3e-6, better than JAX f32. Only
    `continuous_2level_eHGF` keeps a looser tolerance.

The argmin over the ω grid is the same, or within 1–4 grid steps where
the optimum is flat. That is the same behaviour as JAX f32.

**Routes:**
- WebGPU in the browser works (Chromium on Linux needs
  `--enable-unsafe-webgpu` and Vulkan; Firefox/Zen works too).
- wgpu-native works on desktop (Vulkan; Metal and D3D12 are the same
  code).
- Flutter GPU (3.47.9) has render pipelines only, no compute, so it is no
  route yet. The other routes can serve Flutter: WebGPU in Flutter web,
  wgpu-native through FFI on desktop and mobile.

**What this changes in the design:**
- **f32 is the GPU's precision.** WebGPU has no f64. Vulkan has f64, but
  mobile and Metal don't, and pyhgf's float32 default and rshgf's f32
  vectorised backend set the same bar. The f64 CPU engine stays the
  reference and the parity target. GPU results are "pyhgf-f32 accurate".
- **The kernel boundary is the batched pass.** hgf_fit's drivers already
  yield `Pass`es, so a GPU transport that evaluates passes on `GpuBatch`
  slots in next to the isolate and Web Worker pools.
  - To make that useful for gradient-based fitting, the codegen needs
    forward-mode tangents. That is mechanical given the unrolled code: an
    expression IR with JVP rules, mirroring `batch_tangents.dart`.
  - Until then, central differences cost only 2k+1 elements per subject,
    which the GPU absorbs. In f32, though, finite differences are only
    good to ~1e-3.
- **Grids and populations become cheap.** Exhaustive grid posteriors,
  large hierarchical models, and simulation-based calibration or
  parameter recovery over 10⁵–10⁶ simulated agents now take
  milliseconds.

#### Phase 7b: GPU fitting (2026-11-09): done

`GpuFitter` (hgf_gpu) answers hgf_fit's passes on the GPU, so every
driver runs there: `gpu.fitMap`, `gpu.sampleNuts`,
`gpu.sampleHierarchical`, `gpu.laplace`, `gpu.fitEmpiricalBayes`.
Commands: `melos run test:gpu` (now with `native_fit_test.dart`), `melos
run bench:gpu-fit`.

**Design:**
- **An expression IR with forward-mode AD** (`ir.dart`). The codegen
  builds `Ex` trees, and each `let`/assignment also emits its tangent: a
  `vecN<f32>` per chunk of up to 4 directions, so k = 5 uses one `vec4`
  and one `f32`. The derivative rules are those of `batch_tangents.dart`:
  - an active clamp passes no derivative;
  - Lambert W contributes `W / (z (1 + W))`;
  - quotients use `(da − (a/b) db) / b`.

  A fixed point decides which slot variables carry tangents. It starts
  from the parameter targets and adds every slot an active value is
  assigned to, then recompiles until nothing changes.
  - The unbounded update's `if (observed)` blocks became `select`s, so
    the accumulations are plain sums.
  - Those selects cost nothing measurable: the probe times match HEAD's
    to the run-to-run noise (2.2–3.5 ms at B = 1000; 11.4 ms at 64k).
  - `TrialCompiler` is shared by `HgfKernel` (unchanged API) and
    `FitKernel`.
- **`FitKernel(model, gradients:)`** compiles an `HgfModel`'s likelihood.
  Parameters are set inside the kernel from a per-pass `job` buffer, which
  holds each element's subject, the initial slots, `x [i][e]` and
  `dx/dy [i][e]`. Their tangents are seeded with `dx/dy`, so the kernel
  returns the gradient with respect to the unconstrained parameters
  directly.
  - Subjects' series are uploaded once per subject list (`u32` words, a
    5-entry subject table with absent-array sentinels), and each element
    loops to its own subject's trial count.
  - So a pass of mixed lengths, masks, time steps and missed responses
    (NaN, tested on the bits) is one dispatch.
- **Responses:**
  - observation surprises: `TotalGaussianSurprise`,
    `FirstLevelGaussianSurprise`, `FirstLevelBinarySurprise`;
  - readouts with per-element parameters in slots: `GaussianReadout`,
    `BinarySoftmaxReadout`.

  `HgfKernel`/`GpuBatch` take them too (`responses:`,
  `setResponseParameter`).
- **f64 where it matters.** `Pass.precise` (new in hgf_fit) marks
  finite-difference and Hessian passes, and the values `fitMap` reports.
  `GpuFitter` runs those on the CPU (on `cpu:`, a `FitWorkers`, if given),
  as well as any model without a kernel. So `laplace` is bit-identical to
  the CPU's at the GPU's optimum. The priors and Jacobians are added in
  f64 on the host (`HgfModel.completeNegLogPosterior`).
- hgf_fit's driver extensions are now on a `PassRunner` interface;
  `FitWorkers` implements it.

**Accuracy** (`test/src/fit_check.dart`, RX 7600 XT and SwiftShader,
dart2wasm and dart2js). Six models, each element checked with and without
gradients and Jacobian:
- values within 3.6e-7 relative of f64;
- gradients within 1.1e-5 of the gradient's scale (most 1e-6);
- `fitMap` estimates within 2e-3 of the CPU's (unconstrained);
- NUTS posterior means within 0.25 sd.

**Speed** (`bench:gpu-fit`, binary 2-level recovery problem, 320 trials;
the CPU is the 8-isolate `FitWorkers` pool on the i7-7700):

| job | agents | pool (8 isolates) | GPU |
|---|--:|--:|--:|
| MAP | 20 | 7.3 ms | 13.8 ms |
| MAP | 200 | 34 ms | 25 ms |
| MAP | 2000 | 332 ms | 89 ms |
| NUTS 4×(300+300) | 20 | 4.2 s | 2.1–3.0 s |
| NUTS 4×(300+300) | 200 | 34 s | 5.0–5.4 s |
| NUTS 4×(300+300) | 2000 | 319 s | 30–31 s |

NUTS rows as of 2026-11-09 with `NutsEnsemble` (below); before it, GPU
2.4 s / 9.4 s / 139 s and pool 4.5 s / 34.7 s / 395 s. The 20-agent GPU
time is mostly round-trip latency, which varies by ±0.5 s between runs.

**Finding: at thousands of chains, the NUTS driver is the bottleneck.**
At 2000 agents (8000 chains), the GPU passes take 7 s of a 55 s run. The
rest is the sampler's own host work per chain and leapfrog step.
- `benchmark/bin/nuts_overhead.dart` measures it with no filter:
  1.9 µs per chain-step at 400 chains, 3.1 at 1600, 6.1 at 8000.
- It is not GC (scavenges are under 1 s, old gen 3.4 MB). It grows with
  the number of suspended generator stacks (recursive `sync*`
  `_buildTree`), which looks like cache footprint.
- A structure-of-arrays NUTS that advances all chains with flat arrays
  instead of one generator per chain would remove most of it. That is
  the lever for GPU NUTS at scale: about 7× at 2000 agents.

**Done (2026-11-09): `NutsEnsemble`** (`sample/nuts_ensemble.dart`).
- Every NUTS driver now advances its chains as a state machine.
- Each chain's states, vectors and per-level tree locals live in one
  `Float64List` at fixed offsets.
- Stan's `build_tree` recursion is an explicit stack of frames: 7 buffer
  offsets and a state per tree level.
- The order of operations and random draws is unchanged, so every chain's
  draws are **bit-identical** to `Nuts.chain`. That generator stays as the
  readable reference.
  - `test/nuts_ensemble_test.dart` checks this for all three metrics,
    divergences, max-depth hits, depth 0, short or no warmup, and failed
    starts, on the VM, dart2js and dart2wasm.
  - Fingerprints of `sampleNuts` (exact and forward differences) and
    `sampleHierarchical` matched before and after.
- `BatchedObjective.evaluateGradientPasses` hands the ensemble's flat
  points to a single pass, with no per-point lists.
- Driver cost per chain-step (`nuts_overhead`, AOT): 0.73 / 0.68 / 0.87 µs
  at 400 / 1600 / 8000 chains (before: 1.7 / 2.7 / 5.8). It no longer
  grows with the number of chains.
- GPU NUTS: 4.6× faster at 2000 agents (139 → 30 s) and 1.8× at 200. The
  pool gains 1.24× at 2000 agents, because its sampler also runs on the
  main isolate.

**What is left at 2000 agents (30 s):**
- GPU wait: 3.4 s.
- Host work per pass: 7 s (prepare 1.8 + finish 5.2), about 210 ns per
  element. That is the transforms, the `f32` job packing, and the priors
  and Jacobians in `completeNegLogPosterior`.
- The sampler itself: about 20 s, around 0.6 µs per chain-step. A perf
  profile is flat: copies, tree bookkeeping, the RNG and `exp`/`log` in
  the weights. Swapping `setRange` for loops changed nothing.
- Overlapping host and GPU work would save at most the 3.4 s wait.
- The next lever is to run the ensembles on worker isolates and gather
  their points into one GPU pass per round: about 3.5× on the sampler's
  share on 4 cores. The per-element host cost could also move into the
  kernel (transforms) or be vectorised.

**Next steps (Phase 7 follow-up):**
- [ ] HGF neural networks: port rshgf's vectorised backend
  (`src/vectorised/`, about 3.4k lines, f32 by default). It is per-layer
  matrix–vector products (GEMM over samples), elementwise volatile-node
  updates and rank-1 weight updates, which is GPU-shaped by construction.
  - [x] CPU baseline (2026-11-09): `packages/hgf_deep`, see "HGF neural
    networks (hgf_deep)" below.
  - [x] WGSL (tiled GEMM plus elementwise kernels), f32, checked against
    the f64 CPU engine like hgf_gpu (2026-11-10): `GpuDeepNetwork`, see
    "hgf_deep on the GPU" below.
  - [x] The sequential `fit` on the GPU: one persistent workgroup per
    network looping over samples (barriers instead of dispatches), which
    also runs ensembles of networks, one per workgroup (2026-11-10:
    `GpuDeepEnsemble`).
  - [x] pyhgf's remaining learning features on the CPU (2026-11-12): the
    weight-belief rule (`synaptic_uncertainty`), `sample_weight`,
    `update_input_layer`, `check_gradient_health`. See "hgf_deep: the
    rest of pyhgf's learning" below.
  - [x] Continuous layers (`kind="continuous"`, `input_data`): a
    vectorised notation for a nodal continuous `Network` in pyhgf (its
    tests check them against `Network`), so hgf_deep can build the
    equivalent hgf `Network`. pyhgf #477 (noise parents of continuous
    input nodes), which the observation layer's volatility parent follows,
    is in hgf since 2026-11-12 (see "Noise parents of input nodes" below).
  - [x] The new learning features on the GPU (2026-11-18): the
    weight-belief rule, `updateInputLayer` and sample weights in
    `GpuDeepNetwork` and `GpuDeepEnsemble`. See "hgf_deep's learning
    options on the GPU" below.
- [x] Tangents in the codegen (exact gradients on the GPU), then a GPU
  `Pass` transport in hgf_fit (MAP, NUTS with many chains, hierarchical):
  Phase 7b.
- [x] Response models with response data (`BinarySoftmax`,
  `GaussianResponse`): Phase 7b. Per-trial surprise output is still open.
- [x] Structure-of-arrays NUTS across chains (`NutsEnsemble`,
  2026-11-09): GPU NUTS on 8000 chains 139 → 30 s.
- [ ] Sampler ensembles on worker isolates feeding one GPU pass per round,
  and less host work per element (see the Phase 7b note): the remaining
  ~27 s of host time at 2000 agents.
- [x] `GpuFitter` with a custom response: `ExprReadout` (2026-11-16,
  Phase 9's expressions) is that way, compiled into the kernels with exact
  gradients. `ResponseModel.fn`'s closures stay on the CPU (`GpuFitter`
  falls back to it), as do the vector kinds' responses
  (`CategoricalSoftmaxReadout`, categorical and dp surprises), which come
  with the vector node kinds below.
- [x] Vector node kinds on the GPU (done 2026-11-19).
  - [x] ef-state (2026-11-18): fixed and HGF learning, any dimension,
    beside scalar inputs. See "ef-state on the GPU" below.
  - [x] categorical-state (with `CategoricalSoftmaxReadout` and the
    categorical surprise; 2026-11-18). See "categorical-state on the GPU"
    below.
  - [x] dp-state (2026-11-19): one cooperative workgroup per element.
    See "dp-state on the GPU" below.
- [ ] Platform coverage still to measure:
  - Intel GPUs, and Android (Vulkan) and iOS (Metal) devices through
    wgpu-native (Apple M3 Pro through Metal: measured 2026-11-12, see
    "macOS / Apple silicon");
  - Firefox and Safari WebGPU.
- [x] CI: run `test/gpu_parity_test.dart` on SwiftShader (2026-11-18:
  the `gpu-web` job; `CHROME_EXECUTABLE` overrides `chrome-gpu`'s
  `chromium`, since package:test keeps the parent platform's environment
  override). It fails if Chrome offers no adapter (the tests would skip).
  Both GPU jobs (`gpu-web` on SwiftShader, `gpu-native` on lavapipe) pass
  on the runners and block CI since 2026-11-23 (no `continue-on-error`).
- [ ] Tuning not tried yet: the workgroup size (64 is used), the memory
  layout at very large B, and a kernel variant whose state is in
  registers only, without a store between dispatches.
- [x] The GPU and the newer fitting features in the playground
  (2026-11-09): see Phase 8.

#### HGF neural networks (hgf_deep, 2026-11-09): CPU baseline done

`packages/hgf_deep` ports pyhgf's vectorised `DeepNetwork`: layers of
volatile, binary and categorical nodes, dense or one-to-one weights, every
volatility update, relaxed or mean-field, feedforward uncertainty, carried
or reset precisions, tonic volatility; `fit` (sequential), `batchUpdate`
(returns the input-layer errors), `predict`; SGD and Adam with optax's
arithmetic; four weight initialisers. Not ported: `LayerStack` (a
`jax.lax.scan` compile-time device with nothing to port), and rshgf's two-phase batch step (`batch_forward` /
`batch_update_from_error`, a Rust-binding convenience pyhgf doesn't
have). `synaptic_uncertainty` learning, `update_input_layer`, sample
weights and `check_gradient_health` followed on 2026-11-12, and
continuous layers (`input_data`) the same day.

- **Reference:** pyhgf's JAX backend in float64, not rshgf. It is a
  superset of rshgf's features, and rshgf's batched kernel is wrong (R4).
  **f64 on the CPU** (the roadmap said `Float32List`): Dart has no scalar
  f32 arithmetic, f64 keeps the 1e-9 parity standard, and f32 is the GPU's
  job, as in hgf_gpu.
- **Parity:** 26 fixtures (`gen_deep_fixtures.py`, `melos run
  fixtures:deep`) match to 1e-9 on predictions, recorded trajectories,
  input errors, weights and every belief field after every operation, NaN
  onsets included. 23 behavioural tests besides.
- **One kernel set** over `[node][sample]` buffers serves `fit` (width 1)
  and `batchUpdate` (width B), mirroring JAX's `vmap` of the per-sample
  sweeps.
- **Performance** (`melos run bench:deep`, one core, 2026-11-10): sequential
  `fit` beats JAX f64 and rshgf on a 2-8-8-4 network (17.1 vs 30.2 / 23.1 ms
  per 2000 samples) and is ~2× behind JAX f64 on 10-64-64-16 and
  16-256-256-32 (still ahead of rshgf on the former). `batchUpdate` and
  `predict` trail JAX f64 by 3–5× (medium 17.0 / 9.3 ms vs 6.0 / 2.6; wide
  90 / 17 ms vs 24 / 3.4; they were 22.5 / 14.6 and 143 / 29 before the
  2026-11-10 changes below). The wins that mattered: a register-tiled GEMM,
  width-1 kernels written as dot products or AXPYs, a fused posterior
  contraction, and hoisting Adam's fields into locals (Adam was 27 ns per
  weight because of field loads in the loop; 5 ns after).
  - **SIMD GEMM (2026-11-10):** on native targets the batched GEMM runs on
    `Float64x2` lanes over samples, a 4-row × 4-sample tile (8
    accumulators). Each lane still sums `k` in ascending order, so it is
    **bit-identical** to the scalar 2×4 tile (`test/matmul_test.dart` checks
    every remainder shape against a misaligned view, which forces the
    scalar path). Kernel: 9 GF/s vs 3.2 (2.8×); 4×6, 6×4, 3×8 tiles measured
    no better. Gated by the const `useSimd` (off on dart2wasm and dart2js,
    where `Float64x2` is emulated).
  - **tanh:** hgf's `CouplingFn.tanh` now uses Cephes' scheme (rational
    below 0.625, `1 − 2/(e^{2|x|}+1)` above): 15 ns vs 28, and 1.3 ulp vs
    4.5 against mpmath (`hgf/test/coupling_test.dart`).
  - **Weight gradient:** `_addOuter` (Σ_s u·h / b) was one latency-bound
    dot product per weight. It now transposes `h` to `[s][j]` (padded to
    an even width) and runs as a `matMul` with the samples as depth: same
    summation order, so the same bits (checked by hashing `batchUpdate`
    outputs before and after), 40 MFLOP per step on the wide net through
    the tiles instead of one accumulator. Scratch whose size changes per
    layer uses `Workspace.atLeast` (grow-only): reallocating it per call
    cost 50% on the small net.
  - Together: `predict` 1.6–1.75× faster, `batchUpdate` 1.3–1.6×, `fit`
    ~8%.
  - **Where the batched time goes now** (`phase_profile 16,256,256,32
    256`): `updateSweep` 57 of ~80 ms, and in it the unbounded volatility
    update at ~300 ns per element (exp/log/Lambert W, 19.5 ms per
    256-node layer). JAX vectorises those transcendentals. On the CPU the
    fix would be stage-wise kernels as in W4's `BatchNetwork`; the GPU port
    removes it.
  - **Bug fixed:** `weightInitialisation(seed:)` seeded each layer with
    `Object.hash(seed, l)`, which Dart randomises per process, so a seed
    did not reproduce across runs. Now a fixed arithmetic mix.
  - **What is left is hardware:** JAX's GEMM reaches ~23 GF/s on one core
    (AVX2 + FMA); Dart's `Float64x2` is 128-bit SSE without FMA. The
    batched path's real lever is the GPU port.
  - **Packages evaluated (2026-11-10):** `ml_linalg` 13.12.9 (maintained,
    150 points) is slower than hgf_deep's *scalar* kernel even in f32
    (matrix product = one row `Vector` × matrix per output row, allocating;
    1.2–1.9 GF/s f64), and 20× slower on Wasm; its API is immutable and
    allocating, unlike the in-place strided kernels here. `simd` 0.0.1 is
    an empty placeholder (needs Dart 3.14 beta; it points at the SDK
    tracking issue above). Neither is worth a dependency; the useful
    finding was that hand-written `Float64x2` over the sample lanes keeps
    bit-parity.
- **Found upstream** (with repros and, where it is a code bug, a verified
  fix in `docs/upstream/`):
  - P18: `DeepNetwork`'s volatility levels run away under all three
    updates, frozen weights included, then NaN (JAX and rshgf).
  - R3: rshgf's GELU uses Abramowitz–Stegun `erfc` (1.5e-7). hgf had copied
    it; hgf now has a full-precision `erfc`.
  - R4: rshgf's batched kernel weights the g″ term by `eff` instead of the
    relaxed gain (stale since #456) and ignores `predict_precision`; 0.26
    off JAX on the first batch. Patched and rebuilt with `--features f64`,
    rshgf matches JAX to 1e-15.
  - R5: rshgf panics with `predict_precision=False`.
  - Also: rshgf's `f64::max/min` drop NaN, so rshgf keeps going silently
    where JAX has already gone NaN. That explained all the remaining
    per-sample `fit` gaps.
- **Method that worked:** build rshgf with `--features f64` (maturin
  directly; `uv sync` reuses the cached f32 wheel and ignores
  `MATURIN_PEP517_ARGS`) and compare per op. f32 noise hid which gaps were
  bugs. JAX in float32 also helps as a noise yardstick.

#### hgf_deep on the GPU (2026-11-10): done

`GpuDeepNetwork` (hgf_gpu, `lib/src/deep/`) runs `DeepNetwork`'s batched
operations on the GPU in f32: `batchUpdate`, `trainEpoch` (a whole epoch
of minibatches queued with one upload and no readback), `predict`, and
`upload`/`download` to and from a CPU `DeepNetwork`. The weights, Adam's
moments and the carried beliefs stay on the GPU. The sequential `fit`
stays on the CPU.

- **Kernels** (`DeepKernels`, generated per network shape and batch
  capacity). One step is about 3·layers + 2 dispatches:
  - one kernel per layer for the top-down prediction: a tiled GEMM
    (64×64 tiles, 4×4 outputs per thread) whose epilogue does the layer's
    elementwise work (volatility-level prediction, precisions, `g(μ̂)` for
    the layer below), and a second accumulator, `W²·g′²/π̂`, with
    feedforward uncertainty;
  - one per interior layer for the bottom-up pass: a transposed GEMM with
    two accumulators (`Wᵀ·gain·δ`, `(W²)ᵀ·π_eff`) whose epilogue is the
    value posterior, the prediction error, the volatility update (standard,
    eHGF or unbounded) and the child-side factors for the next layer up;
  - per layer, the weight gradient (a GEMM over samples) fused with the
    SGD or Adam step. When a layer's output tiles are too few to fill the
    GPU it splits the samples into chunks (split-K) and adds a small
    reduce-and-step kernel; only when each chunk gets ≥ 256 samples,
    because at 128 the extra dispatch cost more than it saved;
  - one reduction kernel for `carry_precisions` and the batch-mean
    increments of the carried beliefs.
  The batch width is a uniform (any width up to the capacity); shapes,
  kinds, couplings and settings are compiled in.
- **Backend change:** `GpuBackend` now records dispatches and copies into
  one command buffer (consecutive dispatches in one compute pass) and
  submits at the next queue write, read or `flush`; bind groups are
  cached. Before, every dispatch was its own submission with a new bind
  group. An empty dispatch costs 1.8 µs in a long chain (3.8 µs at 12 per
  submission). The existing hgf_gpu tests are unchanged.
- **Accuracy** (`test/native_deep_test.dart` on wgpu-native, the same
  check on Chromium's WebGPU/SwiftShader in `gpu_parity_test.dart`). Every
  `batch_update` and `predict` of the 26 hgf_deep fixtures runs on the GPU
  from the CPU's state just before it, with fresh optimisers on both sides.
  Input errors, weights, predictions and carried beliefs match f64 to
  ≤ 1e-6 relative to max(1, |x|). After 10 Adam steps on random 5-37-70-6
  networks the gap is 2.6e-6, and the split-K path matches too. Tolerance
  2e-4.
  - Skipped as outside f32 (all P18 runaway states): 4 batch updates whose
    starting state holds values f32 can't represent (means of 1e94 and
    1e129) or a predicted variance above √(f32 max) (5.8e33, 9e49), where
    the posterior's mean shift squares to infinity.
  - One allowed NaN: in `mean_field_eHGF`, two samples send a volatility
    mean from 4.5 to 130 and 137 in one step, so eHGF's `exp(ω + μ_vol)`
    overflows f32. JAX's float32 mode fails the same way.
  - NaN propagation: WGSL's `min`/`max`/`clamp` may drop NaN, and a NaN
    belief then turned into finite gradients (weights off by ±lr). The
    clamps use NaN-propagating `minN`/`maxN` (bit tests), so NaN states
    zero their gradients as on the CPU.
- **Lambert W in f32:** the unbounded update's `W₀(exp(L))` runs as
  Newton on `w + ln w = L` for `L ≥ 1`, so it never forms `exp(L)`
  (which overflows f32 above 88).
- **Speed** (`melos run bench:gpu-deep`, RX 7600 XT via RADV, best of 20;
  CPU f64 on one core of an i7-7700, JAX f32 on one core). Per learning
  step, with Adam:

  | network | samples/step | GPU, epoch (per step) | GPU, one call with readback | CPU f64 | JAX f32 |
  |---|--:|--:|--:|--:|--:|
  | small 2-8-8-4 | 256 | 0.58 ms | 1.1 ms | 2.1 ms | 0.98 ms |
  | | 4096 | 0.89 ms | 1.3 ms | 36 ms | |
  | medium 10-64-64-16 | 256 | 0.55 ms | 0.82 ms | 17.6 ms | 3.1 ms |
  | | 4096 | 1.0–1.1 ms | 2.1 ms | 301 ms | |
  | wide 16-256-256-32 | 256 | 0.71–0.74 ms | 1.2 ms | 89 ms | 11.4 ms |
  | | 4096 | 3.2–3.3 ms | 5.6 ms | 1540 ms | |

  `predict` on 32768 rows: 2.0 / 7.5–7.9 / 14 ms (CPU 15 / 174 / 3350 ms).
  JAX f32 predicts 2000 rows of the medium network in 1.4 ms and 500 of the
  wide one in 2.1 ms.
- **What bounds it now:** at 256 samples every network costs about the
  same ~0.55–0.75 ms per step, and dispatch overhead is only ~50 µs of
  that. The grids are small (a 256×256 GEMM is 16 workgroups of 64×64 on
  32 compute units), so smaller tiles for small batches are the next
  lever. A single call also pays one GPU round trip (~0.3–0.5 ms
  native); `trainEpoch` avoids it.
- **Pitfalls:** `precision` is a reserved word in WGSL. Each kernel
  declares only the buffers it uses, because the bind-group layout is
  `auto`, and `dispatch` now takes `null` for a binding a kernel leaves
  out. The GPU clocks down between light calls, so time with a few
  warm-up runs and best-of-many.

#### Sequential fit on the GPU: `GpuDeepEnsemble` (2026-11-10): done

`GpuDeepEnsemble` (hgf_gpu, `lib/src/deep/gpu_deep_ensemble.dart`) runs
`DeepNetwork.fit` (one sample at a time) for many networks of one shape at
once, in f32. Members share the layer shapes, kinds, couplings and settings,
and may differ in weights, beliefs, tonic volatilities, prior precisions and
data (`fit([x], [y])` shares one matrix, `fit(xs, ys)` gives each member
its own). Uses: ensembles over seeds, sweeps over initial beliefs, one
network per participant.

- **Kernel** (`SequentialFitKernel.sequentialFit`, `deep_fit_kernel.dart`,
  a part of `deep_kernels.dart`): one workgroup per member runs the sample
  loop. Per row: clamp x, predict each layer (threads over nodes, a GEMV
  each), clamp y, the posteriors (transposed GEMVs), the predictions into
  `OUT`, the gradient and SGD/Adam step (threads over weights), the carried
  beliefs; `storageBarrier()` between phases. Its belief arithmetic is the
  batch kernels' own epilogues, now factored out of `DeepKernels`
  (`DeepKernels.sequential` gives the width-1 layout addressed from each
  member's base offset); the batch kernels' WGSL is byte-identical after
  the refactor (checked by diffing every variant against HEAD). Adam's bias
  corrections come from a per-row host table (f32's `1 − 0.999ᵗ` loses
  digits). Rows are split across dispatches sized to ~5e8 weight visits
  (~50 ms): a 256-row dispatch of 1024 wide members ran for seconds and the
  driver reset the GPU.
- **Accuracy** (`native_deep_test.dart`, and on SwiftShader in
  `gpu_parity_test.dart`): every `fit` op of the 25 hgf_deep fixtures runs
  on a two-member ensemble from the CPU's state; random ensembles (6
  members, own data, every update, 120 rows in two calls; SGD with frozen
  precisions; no weight update; layers wider than the workgroup; 400 rows
  without carried precision) against per-member CPU fits. Max error
  ≤ 4.1e-5 relative to max(1, |x|), mostly 1e-6–1e-5.
  - The comparison stops at the first row where the f64 run leaves f32's
    range, gets a prediction error beyond √(f32 max) (its square overflows
    in Adam's v and the volatility update), or turns NaN: all P18. Seven
    fixture fits do (rows 6–39), and 4 of 6 random 4-layer members within
    120 rows (now in [P18](upstream/README.md#p18)). These were the only
    failures, and each was traced to one row: e.g. a mean of −1.8e105 with
    precision 3.9e-106, whose product the gradient needs, is −inf·0 in f32,
    and the guard zeroes that row's gradient. The f64 fits are well
    conditioned (a 1e-6 relative nudge to the weights moves the predictions
    1–3e-6), so a jump is a threshold, not drift. NaN onsets count too:
    SwiftShader reached one a row later than f64 and native wgpu, and the
    guards then moved a weight by a whole Adam step.
- **Speed** (`melos run bench:gpu-ensemble`, RX 7600 XT, 500 rows, Adam;
  CPU f64 `fit` on one core of the i7-7700, times the member count):

  | network | CPU, one network | 1 member | 16 | 256 | 1024 | 4096 |
  |---|--:|--:|--:|--:|--:|--:|
  | small 2-8-8-4 | 10 µs/sample | 0.4× | 9× | 49× | 71× | 84× |
  | medium 10-64-64-16 | 132 µs/sample | 2.9× | 45× | 172× | 206× | 214× |
  | wide 16-256-256-32 | 1280 µs/sample | 6.5× | 73× | 90× | 89× | |

  At saturation: 0.12 / 0.62 / 14 µs per member-sample. Wide is
  memory-bound (~2.5 MB of weights and Adam moments per member-sample;
  1024 members hold 1 GB). Workgroup size: 32 was best for small, 128 for
  medium, 256 for wide; the default is twice the largest layer, clamped to
  32–256.
- **What bounds one network:** a small network's row takes ~26 µs (13
  barrier-separated phases, each a chain of dependent global loads).
- **Workgroup memory (2026-11-10):** `DeepKernels.sequential(workgroupState:
  true)` keeps a member's working state in `var<workgroup> WS` (loaded
  once per call, stored back at the end; phases within a row then need
  only `workgroupBarrier`, and one `storageBarrier` per row orders the
  weights and carried beliefs in `P`). `workgroupParams` moves `P` there
  too. Fits in the 16 KB every device offers: small 1.7 KB of state
  (+2.9 KB parameters), medium 12 KB (parameters 80 KB: no), wide 44 KB
  (no). `deep_ensemble --state`, RX 7600 XT, 500 rows, Adam, µs per
  member-sample (storage / state / state + parameters):

  | network | 1 member | 16 | 256 | 1024 | 4096 |
  |---|--:|--:|--:|--:|--:|
  | small | 19.8 / 12.2 / 15.7 | 1.51 / 1.03 / 0.86 | 0.218 / 0.160 / 0.148 | 0.148 / 0.118 / 0.134 | 0.117 / 0.106 / 0.111 |
  | medium | 44.4 / 37.4 / — | 2.83 / 2.49 / — | 0.629 / 0.703 / — | 0.619 / 0.723 / — | 0.591 / 0.655 / — |

  Default (`GpuDeepEnsemble._workgroupPlan`): the state in workgroup
  memory when it is ≤ 4 KB, or below 128 members (12 KB per workgroup
  costs occupancy at scale); the parameters only on request (no
  consistent gain). One small network is now ~CPU speed (12 vs 10.6 µs per
  sample on one core); the rest is barrier latency, 13 phases per row.
  Tested in all three placements on wgpu-native and SwiftShader.

#### Reverse-mode spike (2026-11-11): done, not yet wired in

Question: when does reverse-mode AD beat the forward tangents on the GPU?
Full write-up, including how all the gradients are computed (for readers
used to JAX/Julia AD): [DIFFERENTIATION.md](DIFFERENTIATION.md) §7.

- `TrialCompiler.compileSsa` emits the trial as flat SSA (fresh `let`
  per local and per slot write) and keeps the statements as trees.
  `Adjoints` (`ir.dart`) emits their VJP in reverse order from the same
  partials table as `Tangents`. Across trials: a full tape of the carried
  state, or √T checkpoints with each segment recomputed. Each reverse step
  recomputes its trial's primal from the stored state.
  The existing kernels' WGSL is byte-identical (all three update modes).
- `GradKernel`/`GradJob` (`fit/grad_kernel.dart`, not exported): one
  harness for primal, forward (k directions) and reverse kernels.
  `test/native_reverse_test.dart` checks reverse against forward (4
  models, 2e-4). `benchmark/bin/reverse_gpu.dart` measures cost and
  `reverse_f64.dart` compares both against f64: typical elements are about
  1e-6 off for both; the worst-disagreeing elements (|∂| ~ 1e4) are
  1e-4 to 3e-2 off for both, with no consistent winner.
- Result (RX 7600 XT, 320 trials): for the models fitted today (k ≤ 10,
  ≤ 17 carried slots) checkpointed reverse costs 2.7–6× the primal, the
  same as forward at k ≈ 5–10, so **forward stays the default**. On an
  8-input binary network (33 parameters, 61 carried slots), forward mode
  falls off a cliff: 56–105× the primal at k = 10 and 690–970× at
  k = 33. That jump fits register spilling. Reverse costs 4.7–9.6×, about
  200× faster at B = 16,384. Checkpointing beats the full tape at large B
  and fits browser buffer limits.
- Pitfall: one dispatch of forward k = 33 at B = 65,536 ran long enough
  that amdgpu reset the GPU (ring timeout). The bench now stops adding
  directions once one run takes over 300 ms.
- Next, if a model needs many parameters: SSA for the unbounded update
  (its `if` blocks and accumulators as `select`s), dispatch splitting,
  `FitKernel(reverse:)` chosen by k × carried slots, and maybe
  forward-over-reverse for an exact Laplace Hessian. All done on
  2026-11-12, see below.

#### Reverse mode wired in, on the GPU and the CPU; exact Hessians (2026-11-12): done

Details and numbers: [DIFFERENTIATION.md](DIFFERENTIATION.md) §7 "Done
since the spike".

- **SSA for the unbounded update**, with NaN-safe adjoints: conditions are
  applied where an adjoint is added (`x_b += select(0, g, …)`), since a
  zero adjoint times an infinite partial in a branch not taken is NaN.
  Forward and existing fit kernels: WGSL byte-identical to before.
- **`FitKernel(reverse: true)`**: the primal with √T checkpoints, then a
  backward kernel over segments with the carried adjoints kept between
  dispatches, so `trialsPerDispatch` splits both directions (browsers).
  `GpuFitter(gradientMode: auto)` switches at parameters × carried slots
  > 150. Matches f64 like forward mode (≤ 5.7e-6 of the gradient's
  scale) on wgpu-native and Chromium's WebGPU, split or not.
- **CPU reverse mode**: the IR moved to `package:hgf_fit/ir.dart` with
  structured conditions and constants; `IrReverse` compiles the SSA trial
  and its adjoints to register code and interprets it in f64 over chunks
  of elements (VM, dart2js, dart2wasm). Agrees with `BatchNetwork`'s
  tangents to 1e-15. A flat 8–12 likelihoods per gradient, so
  `HgfModel(gradientMode: auto)` uses it above 16 parameters; 1.8× faster
  than forward mode at 33.
- **Exact Hessians**: forward-over-reverse (the adjoint program in dual
  numbers), `HgfModel.exactHessians`, `laplace(exactHessian: true)`, with
  second derivatives of the transforms and priors.
- Tests: hgf_fit `test/reverse_gradient_test.dart` (the eight shared fit
  cases, now in `hgf_fit/test/src/fit_cases.dart`, against forward mode,
  central differences and the finite-difference Laplace); hgf_gpu
  `native_reverse_test.dart` (three unbounded models added), the reverse
  fit passes in `native_fit_test.dart` and `gpu_parity_test.dart`.
- Benchmarks: `hgf_fit/benchmark/bin/reverse_cpu.dart`,
  `hgf_gpu/benchmark/bin/fit_reverse_gpu.dart`.

#### hgf_deep: the rest of pyhgf's learning (2026-11-12): done

- `LearningKind.synapticUncertainty` with `SynapticUncertainty(window:,
  priorVariance:, priorMean:, learningRate:, incrementScale:)`: each
  weight carries a Gaussian belief (`Layer.weightsPrecisionDelta`,
  `installWeightBelief`, saved by `toJson` and `snapshot`). The evidence
  precision is carried up from the clamped layer (`evidence_pullback`,
  curvature backpropagation: a Gauss–Newton diagonal) and charged with
  each child's process noise; the gradient divides by the weight's
  precision. Works in `fit`, `batchUpdate` and `trace`.
- `batchUpdate(sampleWeight:)`: weighted batch means of gradients,
  curvatures and carried-precision increments (masks for padded rows).
- `DeepNetwork(updateInputLayer: true)`: the top layer's precision is
  predicted (`vectorised_root_prediction`) and updated from the layer
  below, its mean stays on the predictors.
- `checkGradientHealth` (`GradientHealth`: magnitudes, dead and
  quantised matrices). Not run automatically after `fit` (pyhgf warns;
  Dart has no warnings channel).
- Parity: 16 new pyhgf JAX f64 fixtures (`gen_deep_fixtures.py`: three
  volatility updates, one-to-one and sigmoid layers, binary and
  categorical leaves, every `learning_kwargs`, weighted, masked and
  all-zero batches, binary top layers, frozen precisions, the health
  probe) match to 1e-9, 46 fixtures in all; the new paths were checked by
  mutation (each of four perturbations fails the suite). The 4-layer tanh
  fixtures use smaller initial weights (0.25) to stay clear of P18's
  runaway; the eHGF ones still reach it late and are compared up to it.
- The GPU classes rejected the new options at first; since 2026-11-18 they
  run them (see "hgf_deep's learning options on the GPU").

#### hgf_deep: continuous layers (2026-11-12): done

pyhgf's continuous `DeepNetwork` (`kind="continuous"`, `input_data`,
`run_continuous_scan`): layers of regular continuous nodes joined by fixed
value couplings W (the child's drift) and volatility couplings κ, filtered
one observation at a time. `LayerKind.continuous`,
`addLayer(valueChildren:, volatilityChildren:, valueCoupling:,
volatilityCoupling:, volatilityFullyConnected:, tonicDrift:,
autoconnectionStrength:)`, `DeepNetwork.inputData(y, timeSteps:, record:)`.
The kernels are in `lib/src/continuous.dart` (width 1: there is no
batched entry point): rHGF prediction with the MGF and Taylor terms, the
observation layer's noise precision from a noise parent (#477), the
relaxed value messages, the standard / eHGF / one-to-one unbounded
posteriors, the noise prediction error, and pyhgf's update order (a noise
parent after the observation layer's value parent; cycles rejected when
the layer is added).

- **Parity:** 28 pyhgf JAX f64 fixtures (`continuous_*`, through
  `gen_deep_fixtures.py`'s new `input_data` op and `volatility_weights`)
  match to 1e-9; random signed couplings under the standard update go NaN
  at step 17 in pyhgf, and here at the same step. Mutations (MGF term, the
  eHGF increment, the noise error's t², Lambert W, κ² in the standard
  increment) each fail 2–20 fixtures. `continuous_test.dart` builds
  pyhgf's own parity topologies both as continuous layers and as an hgf
  `Network` (30 cases, 1e-9), plus the builder's validation, JSON round
  trip and state carried across calls.
- Continuous networks reject `fit`, `predict`, `batchUpdate`, `trace`,
  weight initialisation and the GPU classes (`DeepKernels`), as pyhgf's
  `_require_deep_backend` does; the GPU fixture checks skip them.
- No upstream bugs found here; P21 does not arise (continuous layers have
  no bias nodes, `tonic_drift` plays that role).

#### macOS / Apple silicon (2026-11-12): measured

Apple M3 Pro (6P + 6E cores, its GPU through Metal via wgpu-native):
[benchmark_results_macos.md](benchmark_results_macos.md), against the
Linux i7-7700 + RX 7600 XT.

- Every native GPU test passes on Metal (95), and the WebGPU suite in
  Chrome (Dawn on Metal).
- CPU: Dart AOT 1.5–1.7× faster than on the i7, the same lead over JAX
  and rshgf; `BatchNetwork` on 12 isolates beats JAX's float32 `vmap`
  2.5× (on Linux JAX was ahead).
- GPU: the same time for the probe batch; HGF neural networks within
  ±30% of the RX 7600 XT (faster on small, slower on memory-bound wide
  ones). A pass waits ~1.4 ms for its readback (Linux 0.3–0.5 ms), so
  small NUTS jobs run better on the CPU pool there; at 2000 agents the GPU
  is 3.9× ahead.
- Forward-mode tangents spill sooner on the M3's GPU, which set
  `GpuFitter.defaultReverseAbove`.
- The melos bench scripts pin to a core with `taskset` only where it
  exists, and `tool/bench_compare.dart` takes `--out` and reads the CPU
  name on macOS.

#### Noise parents of input nodes, pyhgf #477 (2026-11-12): done

A volatility parent of a continuous input is now a noise parent (Weber et
al., 2026, Eqs. 64–78): it sets the precision of the observation noise,
π̂_u = exp(−(ε_u + Σ κ μ̂_q)) with γ_u = 1, and learns from the noise
prediction error ε = π̂_u (Σ_b (t α_b g_b'(μ_b))² / π_b + (u − m_u)²) − 1,
computed from the value parents' posteriors (a new step,
`UpdateStep.noisePredictionErrorContinuous`, after their updates and
before the noise parents'). Noise children take the standard increment
½κ²(1 + ε) under every scheme: the eHGF uses it for them, the unbounded
update moves them into its effective prior, and a parent whose only
volatility children are noise children gets the standard update. Inputs
carry λ²/π (no more 1/π special case). In `Network`, `BatchNetwork`
(values bit for bit, tangents against finite differences), and the trial
IR (GPU kernels, CPU reverse mode, exact Hessians).

- **Fixtures regenerated at pyhgf `1e6e98d7`** (all 61, and 21 new
  `noise_parent_*` ones: the three schemes, mean-field, non-unit couplings,
  a noise parent that is also a state volatility parent and a value
  parent, two noise parents with a tanh value parent, missing
  observations, time steps, bias parents). #475's changes (Lambert W from
  the log argument, `gammaln` KL) stay within tolerance. 358 parity
  tests; `codegen_python_test` passes again.
- **P21** (new upstream bug, both backends): the noise prediction error
  reads a bias parent's placeholder `precision` 1 as variance, a floor of
  (t α)² under the learnt noise. Fixed by `NetworkFixes.constantNoiseVariance`,
  on by default; `NetworkFixes.none` / `Network.defaultFixes` /
  `-DHGF_UPSTREAM=true` give pyhgf (the parity tests use it). Carried by
  `Network.toJson`, `NetworkSpec` (`"fixes"`), the export plan and the Dart
  export; the Python export warns where it applies.
- **P2** (fixed upstream by #475): `lambertW0` divides the Halley terms by
  eʷ, finite for every z (CPU, batch block, WGSL).
- GPU: 95/95 on Metal with the noise-parent fit cases (forward and
  reverse); `noise_parent_time_steps` is f32-sensitive (a total that
  cancels to ~−1, where pyhgf's own float32 is 3.6e-5 off).

#### pyhgf #481–#486: P18 upstream, no MGF, per-edge relaxed factors (2026-11-29): done

Fixtures regenerated at `cd7e176d` (hgf 84, hgf_deep 74). Ported to
`Network`, `BatchNetwork` and its tangents, the trial IR (GPU and CPU
fitting), hgf_deep and hgf_gpu's deep kernels:

- **#481 (P18):** deep volatile layers drop the `−g″·msg` term of the value
  posterior, whatever its sign. `DeepFixes.curvatureFloor` and the
  `_CurvatureFloor` JAX patch are gone, and the `floor_*` fixtures are now
  plain `p18_*` ones. A `curvature_floor` key is ignored on read (networks,
  documents). `fixes_test` now expects `DeepFixes.none` to stay finite.
- **#484:** volatility parents enter at their predicted means under relaxed
  updates too. This removes the MGF terms that #480 added to the
  prediction and the eHGF re-prediction (nodal, volatile layers,
  continuous layers). The P1 repro stays NaN-free.
- **#483:** the relaxed factors condition each value-coupling edge on its
  own parent: 1/π̄_{a|b} = 1/π̄_a + Σ_{m≠b} (t α_m g'(μ̂_m))²/π̂_m.
  - Nodal: `_edgeConditional`, with tangents chained through it
    (`_tEdgeConditionalChain`). New `shared_child_*` fixtures cover an
    interior child with a tanh and a linear value parent; before them,
    every multi-parent fixture had a leaf child.
  - Vectorised: `leave_one_out_sum`, for volatile children with feedforward
    uncertainty and predicted precisions, and for every continuous layer.
  - GPU deep: those cases leave the GEMM for a direct kernel per
    (parent node, sample), which sums the other parents' `perParent`
    explicitly rather than subtracting from the row total.
- **#486:** the default `coupling_moments="taylor"` matches to rounding
  (analytic tanh/sigmoid derivatives in place of autodiff). **Open:** the
  opt-in `"exact"` moments (statistical linearisation: closed form for
  identity/ReLU/leaky ReLU, 20-point Gauss–Hermite otherwise) in
  `Network`, `DeepNetwork`, learning and `predict(time_step)`.
- GPU parity: `binary_3level_missing`, `binary_3level_unbounded` and
  `binary_bias` run closer to P17's runaway without the MGF terms. The GPU
  is 3.5e-5 to 7.5e-5 off, JAX f32 4e-4 to 2e-2, so they join
  `sensitive` at 2e-4.

#### pyhgf #480 (P1 fixed upstream), and hgf_deep's learning options on the GPU (2026-11-18): done

- **P1 upstream (#480, `4db3b093`):** the relaxed eHGF re-predicts with the
  MGF terms in JAX and rshgf, nodal and vectorised. hgf.dart follows:
  `ehgfMgfCorrection` is gone (the terms are always on under relaxed
  updates: `Network`, `BatchNetwork` and tangents, the trial IR, the
  codegen and documents, the playground's switch), and hgf_deep's
  continuous layers add them in their eHGF posterior
  (`_volatilityParentsMgf`). Fixtures regenerated at `4db3b093` (hgf 81,
  hgf_deep 74); dropping the term fails 8 deep fixtures. The repro now
  prints no NaN.
- **hgf_deep's learning options on the GPU**, in `GpuDeepNetwork` and
  `GpuDeepEnsemble`:
  - the weight-belief rule (`synapticUncertainty`): per child layer an
    elementwise kernel for the softened evidence and the gradient factors,
    the evidence pullback as a GEMM (before that layer's step moves its
    weights), and the gradient GEMM with the curvature as a second
    accumulator (`_gemm(a1:)`, its own A operand) and the belief step as
    its epilogue (split-K: two partial buffers). The sequential kernel runs
    the same phases per row. Weight beliefs (Δ) upload and download with
    the network; an ensemble lays them out only with
    `create(weightBeliefs: true)` (or when a member has one), so
    workgroup-memory members don't grow;
  - `updateInputLayer`: the root prediction in the top kernel (it shares
    `_volatilityLevelPrediction` with the layer epilogue), a precision-only
    posterior of the top layer, and its precision carried like the
    interior layers';
  - `batchUpdate(sampleWeight:)`: normalised weights in the state buffer,
    applied to the gradient factors, the curvature and the carry; the
    uniform's `div` and `wsum` replace the batch width.
  - Learning calls are checked by hgf_deep's `checkLearningRequest`, the
    same function `DeepNetwork` uses.
- **Tests:** the 16 fixtures with these options now run on the GPU too
  (`gpuDeepSupported` leaves out only continuous layers and the health
  probe): 123 native tests on Metal, the batch updates within ~1e-7 of
  f64 and the sequential fits ~1e-5. `input_layer_eHGF` loses one value to
  f32 like `mean_field_eHGF` (P18: two samples drive a volatility mean to
  232 and 98, and `exp` overflows). Mutations of each option (no Δ
  increment, no root prediction, unweighted factors) fail 14, 6 and 2
  tests.
- **GEMM tiles** now halve their depth until they fit WebGPU's default
  16 KiB of workgroup storage (two-accumulator tiles over wide batches
  could exceed it; native devices allow 32 KiB).
- **Speed unchanged:** `deep_gpu` (M3 Pro, small/medium/wide at B = 256
  and 4096) gives the same epoch and predict times as before, within
  run-to-run noise.
- **macOS dev loop:** Dart 3.14's `dart test` rewrites bundled dylibs'
  install names like `flutter test` does; the build hook now makes room in
  wgpu-native's header (see Phase 9's notes), so both work without
  `bundle: false`.

#### ef-state on the GPU (2026-11-18): done

- **The trial IR** (`hgf_fit/lib/src/ir/trial.dart`, so `HgfKernel`,
  `FitKernel`, `GradKernel` and the CPU's `IrReverse`) runs ef-state
  nodes: `predictionErrorEfFixed` (ξ ← ξ + (t(x) − ξ)/(1 + ν) where
  observed), `predictionErrorEfDynamic` (t(x) and the observed flag to the
  parents tracking each statistic) and `posteriorEfDynamic` (ν, then ξ).
  Each ef node has slots for its ξ (`d + d(d+1)/2`) and ν, after the
  volatility edges. `TrialCompiler(efState: false)` leaves ξ and ν out:
  no response reads them, so the likelihood kernels (`FitKernel`,
  `IrReverse`) skip them; with HGF learning the statistics still reach
  their parents.
- **Multi-column inputs:** a trial's row is `nInputColumns` wide and
  observed flags are one per input node, as `Network` and `HgfModel` had
  them: `TrialSource.input(column)` and `observed(inputNode)`; `GpuFitter`
  uploads subjects that way, `HgfKernel.nColumns` and `nInputs` give the
  two widths, and `GpuBatch` checks its mask against `nInputs`. An ef
  input's first column is also its scalar mean, as on the CPU.
- **ν in f32:** pyhgf's ν is the mean of δ/Δ, the statistic node's
  prediction error over its value parent's change of mean. In f32 an
  observation often rounds to its prediction (δ = 0, then Δ = 0) where
  f64 still resolves both (`ef_mvn2_hgf2`, element 3, trial 238: 1.027
  against 1.02699997…), and 0/0 made ξ NaN for good. That parent's only
  child is the statistic's node (the IR checks it, else
  `UnsupportedError`), so its update is linear in δ, Δ = K δ, and its
  posterior (standard, eHGF or unbounded with one expansion) also writes K
  (`valueMeanGain`, shared with `valueMeanWpe`): the kernel takes δ/Δ as
  1/K, the same value wherever δ ≠ 0. A first try, Δ from the update's
  increment instead of `μ − μ̂`, removed the cancellation but not the
  0/0. Unobserved, the CPU stores ν = 0/0 (NaN) and nothing reads it
  before it is set again; the kernel keeps the last ν (ξ is the same).
- **Tests:** `gpu_check` now also compares every ef node's final ξ and ν
  (ν per element perturbed) with `BatchNetwork`, and lone ef nodes run
  without a total. All 11 ef fixtures pass on Metal: totals and ξ within
  3.2e-6 relative (`ef_two_nodes_hgf1`), ν within 2.2e-6 (SwiftShader in
  Chrome: 1.1e-6 and 1.9e-6). Two ef models in the shared fit cases (a
  bivariate HGF-1 with missing observations and time steps; a continuous
  input beside a univariate HGF-1 ef input, each missing on its own
  trials): IR reverse = forward in f64, exact Hessians = central
  differences, and on the GPU (forward and reverse mode) values within
  4e-7 and gradients within 1.4e-6 of f64. naga validates ef kernels under
  every update mode and kernel option.
- **SwiftShader compile times** (Chrome's software WebGPU, which the
  browser suite and the `gpu-web` CI job use): a bivariate HGF-2 case
  (16 nodes, unbounded updates) made the suite lose Chrome's GPU process,
  since its 47 KiB likelihood kernel took 74 s to compile and its 112 KiB
  forward kernel ~150 s. Size isn't the driver: the HGF-1 case's 96 KiB
  reverse sweep compiles in 0.9 s, the mixed case's 91 KiB one in 83 s;
  both slow kernels have unbounded posteriors (Lambert W's loop, which
  SwiftShader may unroll). Open: find what SwiftShader chokes on, and
  whether hardware WebGPU in Chrome and Firefox is affected. The shared
  bivariate case is HGF-1 for now and the mixed case runs eHGF updates
  (which also covers ν's gain under eHGF in fits); with them the browser
  suite's reverse-mode fit test took 7:55 of its 8 minutes on an M3 Pro,
  so both fit tests now get twice the time. On Metal the native fit
  suites ran in 15 s with the HGF-2 case in them.
- **Speed** (`benchmark/bin/fit_ef_gpu.dart`, M3 Pro, 320 trials, CPU on
  one isolate in f64): a 1-d HGF-2 ef node (7 nodes) at 2000 elements
  220 → 1.6 ms per likelihood pass (135×), 16384: 2.0 s → 6.4 ms; a 2-d
  one (16 nodes) at 16384: 5.0 s → 7.2 ms, with gradients 12.2 s →
  214 ms (57×).

#### categorical-state on the GPU (2026-11-18): done

- **First, P12 in hgf.dart** (`NetworkFixes.categoricalMissing`, on by
  default; `docs/upstream/README.md#p12`): pyhgf's categorical posterior
  checks no `observed` flag, so a missing trial made α ±∞ (KL NaN then and
  on the next trial), and the node's surprise scored the binary surprise
  of whatever the empty cells held (the playground writes a row of
  zeros), which a `CategoricalSurprise` fit counted. With the fix an
  unobserved node keeps α and records a KL divergence and a surprise of 0;
  `Network`, `BatchNetwork` (bit for bit) and `CategoricalSurprise`'s
  gradients. Parity runs with `NetworkFixes.none` as before.
- **The trial IR** (`TrialCompiler`, so `HgfKernel`, `FitKernel`,
  `GradKernel` and the CPU's `IrReverse`): `predictionErrorCategorical`
  (each indicator and the observed flag to its binary node) and
  `posteriorCategorical` (the node's mean σ(μ_p) of the first category;
  with `vectorState`, renamed from `efState`, α, the probabilities, the KL
  divergence and the surprise). The KL needs `lgamma` and `digamma` (f32,
  recurrence to x ≥ 8 then Stirling / the asymptotic series) in the WGSL
  prelude; the likelihood kernels never compute it. Responses:
  `GpuResponse.categoricalSurprise`, `GpuCategoricalSoftmax`.
- **Δ from the gain, as for ef-state's ν:** α = (δ/Δ − 1) μ̂_b + 1 with
  Δ = σ(μ_p) − μ̂_b. The binary node's parent p has it as its only child,
  so p's update is linear in δ and writes its gain K (`gainNodes`, was
  `efScaleNodes`): Δ = σ(μ_p)(1 − μ̂_b)(1 − e^{−ι}), ι = K δ/π̂_b, with a
  Taylor `expm1` (the difference where μ̂_b was clipped). Measured against
  plain subtraction on the seven fixtures: α's error 1.5–2× lower under
  standard, eHGF and mean-field updates, equal under the unbounded one,
  where f32 drift in the binary HGFs' states dominates (6.7e-6). It costs
  a few operations and holds where p barely moves late in long series.
- **Unobserved:** the kernel always keeps α and writes a KL of 0 (WGSL
  has no infinities; `gpu_check` compares α and the KL where the CPU's are
  finite); the surprise follows the fix, since the likelihood reads it.
- **Tests:** `gpu_check` scores categorical fixtures with
  `CategoricalSurprise` (they were skipped) and compares the final α,
  probabilities, KL divergence and surprise with `BatchNetwork`. All seven
  pass on Metal: totals, probabilities and surprise within 3e-6, α within
  6.7e-6, the KL within 1.9e-6 of `1 + ln Γ(Σα)` (it is a sum of
  cancelling log-gammas, so its f32 error is absolute). naga validates
  categorical kernels under every update mode, mean-field or not, with
  both responses. Two categorical fit cases (a softmax over three
  categories with missed responses, unbounded updates; the surprise over
  four with missing observations and time steps, mean-field eHGF): IR
  reverse = forward in f64, exact
  Hessians = central differences, on the GPU values within 4.7e-7 and
  gradients within 5e-6 of f64 (forward and reverse mode). Categorical
  models also get the CPU's reverse mode and exact Hessians now
  (`HgfModel.reverseUnsupported` follows the IR).
- **SwiftShader again:** the browser suite on SwiftShader (Chrome's
  software WebGPU, which `dart test` and CI's `gpu-web` job use) lost the
  GPU process ("Instance dropped", every later test failing) on the
  categorical fit kernels. The four-category case under the unbounded
  update (five Lambert W expansions in the shared volatility parent) did
  it already in the forward kernels, so that case runs mean-field eHGF
  now. Both categorical cases' reverse sweeps do it under any update, on
  their own, in ~1:45 (the three-category unbounded one is 174 KiB, the
  four-category eHGF one 82 KiB, smaller than the ef case's 98 KiB that
  compiles). **Hardware WebGPU is fine:** Chrome on the M3 Pro's GPU
  (Dawn on Metal; package:test's `--disable-gpu` and the Vulkan flags
  dropped by a `CHROME_EXECUTABLE` wrapper) passes the whole suite, both
  categorical cases in both modes included, in 18 s; Metal through
  wgpu-native too. So the browser's reverse-mode fit test skips the
  categorical cases only when the adapter is SwiftShader. Still open, as
  under "ef-state on the GPU": what SwiftShader chokes on. Firefox wasn't
  installed to check.
- **SwiftShader on CI (2026-11-23):** the `gpu-web` job never passed: the
  GPU process died in the first test, at `dp_default`, and every later
  test failed with "Instance dropped". Two causes, probed one kernel at a
  time on Chromium 157 (2 cores, like a runner):
  - The batch dp kernel's compile grows exponentially with the cluster
    count (3: 1.6 s, 6: 5.8 s, 8: 59 s, 10 = pyhgf's default: past 5 GB,
    never done). It's the cooperative part's workgroup barriers: without
    `dpMax`/`dpFinish` ten clusters compile in 1.9 s. Not the fix: runtime
    loop bounds, a select-free argmax, a loop over clusters, spilling
    main's state to storage around the call. The browser parity test skips
    dp fixtures over 6 clusters on SwiftShader.
  - The binary 3-level fit case's reverse sweep (51 KiB, forward 170 ms)
    behaves the same way; every other reverse sweep compiles in under 1 s
    except ExprReadout gaussian's (68 s). Skipped on SwiftShader with the
    categorical ones. Not an rlimit (all unlimited); not a codegen change
    (the kernel is identical before eb255c3).
  - Also fixed: `WebGpuBackend` kept every pipeline that ever had a bind
    group in a set, so none was ever collected; buffers now track their
    pipelines instead. The fit tests dispose their `GpuFitter`s.
  - Native pipelines (2026-11-23): `GpuBackend.releasePipeline` frees a
    pipeline and its bind groups (wgpu-native: the bind groups, the layout
    reference and `wgpuComputePipelineRelease`; WebGPU, which has no
    destroy() for pipelines: drops the bind groups). `GpuBatch`,
    `GpuFitter`, `GradJob`, `GpuDeepNetwork` and `GpuDeepEnsemble` release
    theirs on dispose, and the native backend tracks pipelines per buffer
    like the web one. `test/native_lifecycle_test.dart` (and the browser
    parity test) compiles, runs and releases in both orders.
  - Bundled wgpu-native under `dart test` / `dart run` (2026-11-23): the
    hook's library was never loaded there (`DynamicLibrary.open` by name
    doesn't search the hooks' output; machines with a system wgpu-native
    used that instead, CI had none). `bundledLibraryPath` resolves one
    `@Native` symbol of the asset and asks the OS for its file (`dladdr`,
    `GetModuleFileNameW`); it is tried after `$WGPU_LIB`. CI's
    `gpu-native` job runs the native suites on Mesa's lavapipe.
  - Native categorical parity (2026-11-23): `native_parity_test` failed on
    the RX 7600 XT (not on SwiftShader) for `categorical_3`,
    `categorical_3_missing`, `categorical_mixed`: final α 1.2e-5 to 2.6e-5
    relative, over the 1e-5 tolerance. f32, not the kernel: the error grows
    with the series (5e-7 at 10 trials, 3e-6 at 200), and pyhgf's float32
    mode is as far off (1.1e-5 to 1.4e-5; `gpu_f32_reference.py
    --fixtures` now reports categorical α). The categorical α,
    probabilities and surprise get their own tolerance (1e-4).
  Open: a dp kernel that keeps the barrier part out of the per-trial loop
  (its own dispatch), if SwiftShader matters beyond CI.
- **Speed** (`benchmark/bin/fit_ef_gpu.dart`, now with categorical
  cases; M3 Pro, 320 trials, two ω parameters, the CPU on one isolate in
  f64): three categories (8 nodes) at 2000 elements 437 → 2.5 ms per
  likelihood pass (178×), with gradients 769 → 3.9 ms; at 16384 4.1 s →
  4.1 ms, with gradients 7.5 s → 10.7 ms (707×). Eight categories (18
  nodes) at 16384: 14.0 s → 16.8 ms, with gradients 25.8 s → 240 ms
  (108×).

#### dp-state on the GPU (2026-11-19): done

- **One cooperative workgroup per element.** A trial that runs the dp
  steps (`TrialCompiler.dpRuns`: with `vectorState`, or when the response
  reads the dp subnetwork, i.e. `DpSurprise`) compiles to a kernel with
  `@workgroup_size(256)` and one workgroup per element (`kernelEntry`;
  `HgfKernel`/`FitKernel.cooperative`, `workgroups(n)` along x then y).
  All 256 invocations run the whole trial (the same arithmetic, so the
  same state) and share pyhgf's candidate search (`dpPrelude`): each
  holds ~79 of the 20 000 proposals' terms in registers, the min-max
  scalings and the likelihoods' sum are workgroup reductions, and the
  1000 largest weights come from a radix select (8-bit digits) on their
  f32 bits, then the index, so ties go to the larger index as in JAX's
  stable `argsort`. Barriers need uniform control flow: the search runs
  on every trial, observed or not, and the step selects its results.
  Tint (Chrome) and naga accept it. The proposals (μ, σ, 1/σ², log 2πσ²,
  the self density, the spread) are a 480 KB table uploaded once per
  backend (`dpProposals`). A likelihood that reads only other nodes skips
  the dp steps and stays one invocation per element.
- **The step** (`_predictionErrorDp`): the best open cluster against the
  candidate in log space (an f32 density underflows 13σ out), and the
  surprise under the predictive mixture with the base measure's term
  (`logBaseDensity`, the search's third output); the likelihoods are
  scaled by the largest before they are summed, so the base density stays
  finite far from every proposal. No tangents or SSA form: `IrReverse`
  and `FitKernel(gradients: true)` refuse dp steps.
- **A cluster carries (m, v), not ξ = [E x, E x²]:** the CPU's
  `σ = √(E x² − m²)` cancels in f32 (a cluster at 5 with σ 0.3 lost 9e-6
  relative, close to the parity tolerance); the kernel updates
  `m ← m + r δ`, `v ← (1 − r)(v + r δ²)` (the same algebra), and the
  errors fell 20×. So `xisLength` is 1 for a cluster on the GPU.
- **Faster select for few elements:** one element is latency-bound (each
  barrier waits for all 256 invocations). Timing variants on the M3 Pro
  (one element, 3 clusters, 200 trials; 30.5 ms at first): the select's
  six rounds were half of it (15.3 ms without them), but not by their
  atomics (31.7 ms without) or their 16-barrier scans (30.5 ms without);
  4-bit digits and two-level reductions (fewer barriers, more rounds)
  were slower (47 ms), and a sample cutoff alone too (37 ms). What worked
  is the CPU's cutoff plus compaction: the 25th largest of the first 256
  proposals (a random sample) is below the 1000th largest weight with
  near certainty, so each invocation keeps only its ~7 weights above it
  (key and index) and the rounds and the final sums loop over those:
  22.8 ms (409 ms at 256 elements, was 449). Fewer than 1000 above the
  cutoff (about 1 in 1500 trials) falls back to every weight; forced on
  every trial, the fixtures give the same results.
- **Tests:** `gpu_check` scores dp fixtures with `DpSurprise`, α per
  element, and compares the clusters' final counts, means and sigmas:
  all six within 4.1e-7 on Metal and 3.1e-7 on SwiftShader. `GpuFitter`'s
  dp passes (six clusters, α and π_s, missing observations and time
  steps, whole and split dispatches) are within 2.9e-7 of f64; a
  Nelder–Mead MAP of two subjects × 100 trials runs 87 of its 88 passes on
  the GPU in 1.25 s (the CPU on the JIT VM: ~90 s). The playground's dp
  fits run on the GPU unchanged (a test checks it against the CPU's).
- **Speed** (`benchmark/bin/fit_dp_gpu.dart`, M3 Pro, 200 trials, one
  likelihood pass; the CPU on one AOT isolate in f64, timed on 16
  elements and scaled): 3 clusters, 1 element 162 → 22.6 ms (7×),
  16 elements 2.6 s → 24 ms (107×), 2048 elements 330 s → 3.2 s (104×);
  10 clusters, 2048 elements 391 s → 3.6 s (109×). So ~110× from 16
  elements up (~7.7 µs per element-trial), and a lone subject's
  Nelder–Mead fit 7× faster per pass. The CPU's "order of magnitude
  needs fewer proposals" (dp fitting, 2026-11-10) is met on the GPU
  without diverging from pyhgf.

### Phase 8: App -> HGF GUI modelling

- [ ] Since the performance is excellent so far, the playground can be
  extended to be a fully-fledged fitting app, where the user can load
  and map data, fit a model and view and save the results.
- [x] All six update schemes in the playground (2026-11-16): the
  Network card had standard / eHGF / unbounded but always ran relaxed
  value updates. It now has a relaxed / mean-field toggle (disabled when
  no continuous node has a value parent, where the two agree) and, under
  relaxed eHGF, the `ehgfMgfCorrection` switch. Both reset with the
  preset, survive a preset switch like the volatility update, drop a fit
  result, and reach fitting and export through `Network.toJson`.
- [x] Make sure the app runs with GPU if available, and allow user to
  toggle GPU, precision, other settings/preferences (2026-11-09, quick
  wins; see below).
- [x] An ef-state preset with HGF learning, fittable (2026-11-18):
  *Exponential family, HGF learning* (`ef_hgf`, `addEfState(learning:
  EfLearning.hgf2)`, seven nodes). ν falls from ~2.9 in calm phases to
  ~1.4 in volatile ones on the playground's random walk (HGF-1 settles to
  a constant ν, so the preset is HGF-2). The fit view refuses only
  fixed-rate ef inputs now: the ω of the six nodes above the statistics
  are free, the observations are scored by the statistics' nodes, and a
  Gaussian response reports E[x]'s prediction (the first statistic's
  node). Its node card explains the learning rate and shows no ν slider
  (ν follows the parents). Categorical and ef HGF fits run on the GPU
  when it is chosen (`fitting_test`: on Metal, the same optimum as the
  CPU's f64 to 1e-3).
- [ ] Consider allowing real-time sources and define a model for them
  (e.g. sensor data, think about including LSL streams with liblsl.dart).
- [ ] Allow custom agents / models and parameters, to be able to e.g.
  fit something like the Iowa Gambling Task, or abitrary experimental
  data. **Library side done (2026-11-10, see "Choice tasks" below):**
  `SoftmaxReadout`, `HgfModel.simulateChoices`, `IowaGamblingTask`, on the
  CPU and the GPU. **Playground done (2026-11-10):**
  - [x] A choice-task preset kind (`Preset.task`, a `ChoiceTask`: options,
    softmax weights, `reveals`, the value nodes, what a recorded choice
    reveals): *Iowa Gambling Task* (four 2-level HGFs, payoffs in $100)
    and *Two-armed bandit* (pyhgf's: win/loss binary HGFs per arm, an arm
    worth P(win) − P(loss), the good arm swapping every block).
  - [x] The playground holds the full outcome table, the choices and an
    observed mask per trial and input (`observed` is `nTrials × nInputs`;
    `Player` steps with a flag per input). The agent's β is a playground
    parameter (Data card); every edit replays `simulateChoices` with a
    fixed seed, and keeps the old arrays (so a fit result survives) when
    the choices didn't change. Tested: the plotted choice probabilities
    (Network) give the fit model's likelihood (BatchNetwork) to 1e-9.
  - [x] Plots (`ChoiceTaskView`): choice probabilities with the choices as
    rows, option values with each choice's payoff (and the true expected
    payoffs), cumulative payoff, then the hidden nodes.
  - [x] Fitting: choices only; ω shared across options (default) or one
    per option (mutually exclusive chips), a shared π_u for continuous
    outcomes, β. `FreeParam.alsoTargets` for shared parameters (on the
    wire too). Apply is off for simulated choices (they would replay);
    on recorded ones it sets ω and the agent's β. Recovery plays the task
    per agent (`RecoveryJob.reveals`, on the wire); for recorded choices
    on a simulated outcome table as long.
  - [x] Import: Load CSV on a task preset asks for the choice column and
    what it revealed (`payoff` in dollars for the IGT; `win`, `loss` for
    the bandit). Export writes the payoffs and the choices.
  - Later: a perseveration / stickiness term and a lapse rate (common in IGT
    models: an extra option-value term for the previous choice), and a
    model builder (pick a network per option, how options are valued, the
    reveals). The choice rows overlap the panel title's box (as in the
    categorical panel).
- [x] **Export a network / model to code** (requested 2026-11-10; Dart
  and Python done 2026-11-11, see "Export to code" below). Someone
  designs a network or a whole fitting setup in the playground (structure,
  node parameters, couplings, update scheme, the response model, the free
  parameters with their priors and transforms) and exports it as a
  runnable script to keep working on. Targets, in order:
  1. **Dart** using `package:hgf` (+ `hgf_fit`): `Network()..addNodes(…)`
     calls with the non-default parameters only, `inputData` on a CSV
     loader, and, for a fit, the `HgfModel`/`Parameter`/`fitMap` (or
     `sampleNuts`) call with the playground's settings. Must analyse clean
     and reproduce the playground's trajectories (a round-trip test:
     preset → code → run → same `Trajectories` bit for bit).
  2. **Python using pyhgf** (`Network().add_nodes(…)`, `input_data`, and a
     PyMC/NumPyro model for fitting), so the lab can continue in its usual
     stack; test it against the parity fixtures' generator in
     `tool/gen_fixtures.py`. Flag what pyhgf can't express (hgf.dart
     extensions: `DpSurprise`, `ehgfMgfCorrection`, NaN-safe fixes) as
     comments in the output.
  3. Maybe **hgf_deep** networks (layer sizes, config, trained weights by
     reference to the saved JSON) and Julia (HierarchicalGaussianFiltering.jl).
  Build it as one generator per target over the existing JSON
  (`Network.toJson`, `FitCodec.encodeModel`), in a Flutter-free package or
  `hgf_fit/lib/codegen`, so a CLI (`dart run hgf:export model.json
  --to python`) and the playground ("Export → Dart / Python", copy or save)
  share it. Custom couplings and `ResponseModel.fn` closures can't be
  generated: emit a stub with a TODO.
- [x] **dp-state surprise, to fit dp networks** (agreed 2026-11-10; done
  the same day, see "dp fitting" below: the new-cluster term became the
  base measure's predictive, not the candidate).
  **Diverges from pyhgf**, which defines no surprise for a dp-state node
  (its node surprise is NaN). Use the predictive mixture of the
  Chinese-restaurant process, `−log(Σᵢ nᵢ/(α+N) N(x; μᵢ, σᵢ) + α/(α+N)
  N(x; μ*, σ*))`, over the open clusters plus the new-cluster candidate:
  the two terms the dp step already compares. Compute it before the
  assignment, from the same `jaxNormPdf` values.
  - Expose it as the node's `NodeField.surprise` and a `DpSurprise`
    response in `Network` and `BatchNetwork` (batched). Keep
    pyhgf-parity tests on NaN through a switch, as `DeepFixes` does.
  - Document the divergence in the dp docs and `docs/upstream/README.md`
    (next to P14), and suggest it upstream.
  - Fitting: α and the sensory precision change the assignments in
    jumps, so the likelihood is only piecewise smooth. Use Nelder–Mead
    for MAP and finite differences for NUTS, never exact tangents.
    hgf_fit would need a per-parameter gradient choice, or a model-level
    "no exact gradients" flag.
  - Playground: drop the dp `unsupported` message in `fitting.dart`;
    free parameters α (log-normal prior) and the sensory precision.

#### Phase 8 quick wins (2026-11-09): done

- **GPU in the playground.** `Fitting` runs passes on a `GpuDevice`:
  WebGPU through `GpuFitter` on the web (its calls are asynchronous, so the
  page keeps drawing), and on desktop wgpu-native through the new
  `WgpuIsolateFitter` (hgf_gpu): a `GpuFitter` in a background isolate,
  since wgpu-native's calls block. Precise passes (Laplace's Hessian, the
  reported values) still run on the CPU pool. A model without a kernel
  falls back to the CPU, and the result says so.
- **Settings drawer** (`SettingsPanel`, saved with `easy_shared_preferences`):
  theme; device (Auto / CPU f64 / GPU f32) with the adapter found or why
  there is none; workers (default now one per logical processor, was 4;
  `FitWorkers.defaultCount`); MAP restarts; NUTS chains, warm-up, draws,
  target acceptance, max tree depth. The fit card shows what the next fit
  runs and links to it.
- **Reset button** (app bar): the preset back as it ships (parameters,
  couplings, update scheme, data settings).
- `GpuFitter.cancel()` and `yieldInterval`.

**When the GPU pays off for one series.** Each NUTS leapfrog round is a
GPU round trip, so a few chains lose to CPU workers; many chains win.
Auto switches to the GPU at 32 chains (`FitConfig.autoGpuChains`).
NUTS 500 + 500 iterations, RX 7600 XT, i7-7700:

| where | chains | CPU (4 workers) | GPU |
|---|--:|--:|--:|
| VM, binary 2-level, 320 trials (`fit_gpu --agents 1`) | 4 | 1.3 s | 2.5 s |
| | 16 | 2.5 s | 2.7 s |
| | 64 | 6.5 s | 4.5 s |
| | 256 | 21 s | 13 s |
| Wasm page, binary 3-level, 400 trials (`?fitbench`) | 4 | 12 s | 30 s |
| | 64 | 89 s | 37 s |
| Flutter test VM, binary 3-level, 400 trials | 64 | 63 s | 19 s |
| Linux desktop app, same (UI idle / a frame every vsync) | 64 | — / 93 s | 37 / 55 s |

MAP on one series: 4 ms CPU vs 14 ms GPU (VM); 50–90 ms vs 90–160 ms in
the apps.

**Found:**
- In the desktop app, wgpu-native on the UI isolate (with yields) held
  frames at 33–110 ms; `WgpuIsolateFitter` gives 60 fps (median 16.7 ms)
  at ~3% cost in the VM bench.
- The Flutter desktop UI isolate still costs 1.5–2× on fits whose driver
  runs there (GPU 19 s in the VM vs 37 s in the app, idle; CPU pool 63 vs
  93 s with frames). Every pass's reply waits for the UI isolate's event
  loop. Next lever: run the whole job (driver + pool + GPU) in a host
  isolate and send only progress and results.
- A 64 × 500 NUTS summary takes ~0.4 s (rank normalisation sorts 32k
  draws several times per parameter), visible as a 0.5–1 s frame at the
  end of a fit. The app no longer calls `converged()` (a second summary);
  `diagnostics.dart` could share the z-scaled draws between R̂ and bulk
  ESS, or the summary could move off the UI thread.

#### Recovery view, fit host isolate, categorical fitting (2026-11-10): done

- **Parameter recovery** (`RecoveryCard`, `RecoveryJob`): simulates 50–2000
  agents on the playground's observations, each with its free parameters
  drawn from their priors (the others at the sliders' values), fits every
  agent by MAP in one batched job, and plots truth against estimate per
  parameter (log axes for positive parameters) with r and RMSE. Agents
  whose beliefs diverge at their drawn values (a P17 runaway) are redrawn
  up to three times; the count is shown. Auto puts it on the GPU from 256
  L-BFGS runs (agents × starts, `FitConfig.autoGpuMapRuns`); measured MAP,
  one start per agent (`fit_gpu --only map`, 8 isolates vs RX 7600 XT):
  100 agents 22 vs 25 ms, 200 37 vs 31, 1000 180 vs 51.
  In the app's test VM, 2000 agents × 4 starts, 400 trials: binary 3-level
  28 s on 8 isolates vs 2.1 s on the GPU; continuous 2-level 3.3 vs 0.83 s.
  Recovery of the binary 3-level preset at 2000 agents: r 0.92 (ω₁),
  0.70 (ω₂), 0.95 (β).
- **Fit host isolate** (`fit_engine.dart`, `fit_jobs.dart`,
  `fit_host_io.dart`): fits and recoveries are sendable job objects
  (`ParameterFitJob`, `RecoveryJob`) run by a `FitEngine`: a
  `LocalFitEngine` (pool + GPU on the calling isolate: the web, tests) or,
  on desktop, a host isolate that owns its own `LocalFitEngine` (pool,
  `WgpuIsolateFitter`) and sends back only stages, progress and the
  outcome (closures included: same isolate group). `HGF_FIT_HOST=false`
  keeps the old path. Linux desktop app, a frame every vsync, 64 NUTS
  chains (`HGF_FITBENCH`):

  | fit | UI isolate | host isolate |
  |---|--:|--:|
  | NUTS, GPU, binary 3-level | 52.8 s | 14.5 s (3.6×) |
  | NUTS, GPU, continuous 3-level | 35.2 s | 10.4 s (3.4×) |
  | NUTS, 4 CPU workers, binary 3-level | 99.3 s | 67.1 s (1.5×) |
  | NUTS, 4 CPU workers, continuous 3-level | 64.1 s | 44.1 s (1.45×) |
  | MAP, GPU / CPU, binary 3-level | 133 / 80 ms | 71 / 26 ms |

  The worst frame during a fit fell from 0.5–0.76 s (the NUTS summary on
  the UI thread) to 36–67 ms; median 16.7 ms in all. GPU NUTS in the app
  (14.5 s) now beats the plain VM run (19 s).
- **Categorical fitting**: `BatchNetwork` runs ef-state and categorical
  nodes (bit-identical to `Network` on their 18 fixtures, exact tangents
  checked on 14), `CategoricalSurprise` (hgf) and `CategoricalSoftmaxReadout`
  (hgf_fit: choose `k` with probability `∝ μ̂ₖ^β`). The categorical preset
  fits to the observations or to an agent's choices, and recovers. ef is
  not offered: pyhgf defines no surprise for a fixed-rate ef-state node,
  so there is nothing to fit its ν to. dp-state needs batched kernels
  (done since; see below) and a surprise.
- **Found:** hgf_fit's L-BFGS / Nelder–Mead were 30× slower on the JIT
  VM (see "Measured runtime facts"); fixed by making them state machines.

#### Web fit host worker, WebGPU in Firefox (2026-11-10): done

- **Fit host worker** (`fit_host_web.dart`, `fit_host_worker.dart`,
  `fit_wire.dart`, `worker/fit_host.dart`): on the web, fit jobs run in a
  Web Worker that owns the drivers, the pool (nested `fit_worker` Web
  Workers) and WebGPU, the counterpart of the desktop host isolate. Jobs,
  events and outcomes cross as JSON plus the `Float64List`s pulled out of
  it (typed arrays; non-finite numbers as markers); models are `FitCodec`
  JSON; a Laplace marginal is now data (`LaplaceMarginal`), not a closure.
  `tool/build_worker.sh` builds `fit_host.wasm`/`.js` (437 / 493 KB) next
  to `fit_worker`. If the host doesn't start, jobs run from the page as
  before; `&fithost=0` forces that. `test/fit_wire_test.dart` runs MAP,
  NUTS and recovery on three presets through the wire format: bit-identical
  to local runs. The fit model (`fit_config`, `fit_engine`, `fit_jobs`) is
  Flutter-free now (plain `dart compile`).
- **Firefox's WebGPU** (reported: GPU fits "incredibly slow", adapter with
  an empty name). Firefox 159 has WebGPU on the page and in workers, but:
  - it resolves `mapAsync` / `onSubmittedWorkDone` only when it polls the
    device, on a 100 ms timer (`POLL_TIME_MS`, `WebGPUParent.cpp`; bug
    1870699) or at a submit. Every readback took exactly 100 ms (200 with
    `onSubmittedWorkDone` first), so a NUTS fit's thousands of round trips
    took minutes. `WebGpuBackend` now submits an empty command list every
    8th event-loop task (`MessageChannel`, unclamped) while it waits, then
    once per timer tick after 20 ms. Round trip, 4 KB write + dispatch +
    readback: Firefox 100 → 0.25 ms, Chromium 1.8–2.5 → 0.25–0.35 ms
    (page and worker alike). Submitting at every task floods the GPU
    process (3–9 ms, 106 ms once in a Firefox worker); every 2nd–16th task
    is flat.
  - `GPUAdapterInfo` is all empty strings (fingerprinting protection); the
    description now says "a hardware adapter (Firefox doesn't name it)".
    WebGL's renderer string is sanitised too ("Radeon R9 200 Series, or
    similar" for an RX 7600 XT), so it isn't used.
  - `melos run test:gpu-firefox` (`tool/firefox_webgpu.sh` adds the WebGPU
    prefs to package:test's profile): every GPU parity suite passes on
    Firefox's WebGPU on the RX 7600 XT.
  - Flutter's Wasm build falls back to its JS build in Firefox, so there
    the page, host and pool are JS.
- Measured with `melos run bench:playground-fit` (Chromium 156, Wasm) and
  the same page in headless Firefox 159 (JS); i7-7700, RX 7600 XT, 400
  trials, 4 workers; wall time including messages, worst frame during the
  fit (host worker / drivers on the page):

  | fit | Chromium | worst frame | Firefox | worst frame |
  |---|--:|--:|--:|--:|
  | binary 3-level, MAP + Laplace | 78 / 95 ms | 37 / 29 ms | 220 / 342 ms | 41 / 37 ms |
  | binary 3-level, NUTS 4 chains | 11.9 / 12.7 s | 24 / 80 ms | 63 / 111 s | 68 / 122 ms |
  | continuous 3-level, MAP + Laplace | 34 / 73 ms | 28 / 21 ms | 342 / 392 ms | 136 / 111 ms |
  | continuous 3-level, NUTS 4 chains | 7.9 / 7.9 s | 24 / 43 ms | 49 / 79 s | 29 / 102 ms |
  | binary 3-level, NUTS 64 chains, GPU | 23.7 / 26.1 s | 44 / 674 ms | 33.5 / 36.1 s | 48 / 1886 ms |
  | continuous 3-level, NUTS 64 chains, GPU | 12.7 / 13.6 s | 21 / 556 ms | 19.4 / 18.0 s | 24 / 1793 ms |

  The host takes the end-of-fit NUTS summary off the page (the 0.5–1.9 s
  frames) and in Firefox keeps the median frame at 16–17 ms during GPU
  fits (41–83 ms from the page). With queue polling, GPU NUTS at 64 chains
  in Chromium went from 37 s (Phase 8 quick wins) to 24–26 s; in Firefox
  it now beats its CPU workers (33 vs 63 s).

**Next (Phase 8):** the remaining items above; a categorical readout on
the GPU; re-measure `FitConfig.autoGpuChains` / `autoGpuMapRuns` in
browsers now that a round trip is ~0.3 ms.


#### Deep network examples and playground page (2026-11-10): done

- **hgf_deep synced to pyhgf `1e6e98d7`** (#475–#477): the unbounded update's
  Lambert W from the log argument (`lambertW0Log` in hgf), one-to-one layers
  keep diagonal weights (masked gradients, initialisers skip them). Fixtures
  regenerated; 30 scenarios.
- **Fixes to pyhgf** (`DeepFixes`, on by default; `DeepFixes.none`,
  `DeepNetwork.defaultFixes` or `-DHGF_DEEP_UPSTREAM=true` give pyhgf, which
  the parity tests use): `curvatureFloor` (the cause of P18: the value
  posterior's precision floored at π̂ + evidence, not π̂; checked against a
  patched JAX reference, the `floor_*` fixtures) and `logSpaceVolatility`
  (P19: overflow-safe volatility terms, equal to pyhgf wherever it is
  finite). Mirrored in hgf_gpu's kernels.
- **Trace API:** `DeepNetwork.trace` records the network after every phase
  of one `fit` row (bit-identical to `fit`), `snapshot`/`restore`,
  `Optimiser.copy`.
- **Examples** (`packages/hgf_deep/example`, `melos run examples:deep`): toy
  classification (XOR 1.000, moons 0.987, circles 1.000, spirals 1.000),
  sine regression (R² 0.963), UCI digits (0.969), the effect of hidden
  volatility levels, and digits on the GPU (minibatches against the CPU; 64
  seeds fitted sequentially at once). `package:hgf_deep/datasets.dart` holds
  the generators and scores.
- **Playground "Deep network" page** (rail / bottom bar): build hidden layers
  (size, activation, volatility level), scheme, ω, fixes, optimiser; train
  at a chosen speed; decision map (tap to trace a point); follow one sample
  through every phase with per-phase messages on the edges, volatility
  levels as diamonds, a node inspector and explanations; layer strips above
  160 nodes.
- **hgf_gpu:** `GpuDeepEnsemble.fit(readPredictions: false)` crashed (the
  kernel's OUT binding was left unbound); fixed, with a test. The build hook
  takes `hooks: user_defines: hgf_gpu: bundle: false` to skip bundling
  wgpu-native: `flutter test` on macOS needs it, since Flutter's test runner
  cannot rewrite the prebuilt dylib's install name.
- **Open:** hidden volatility levels still destabilise learning on some
  tasks (the model's own feedback, P18 "still open"); the improper 0/0
  posterior of a dead node (P19) is for upstream to decide; the `hgf`
  package is not yet synced to pyhgf HEAD.

#### dp-state on `BatchNetwork` (2026-11-10): done

- **Batched dp kernels** (`_bPredictionDp`, `_bPredictionErrorDp` in
  `batch_vectors.dart`): the dp vectors (`n`, expected means and sigmas,
  `activated`) live in the `[offset][element]` side store, and α, the
  sensory precision and the counts are per-element fields, so each element
  clusters with its own α. Bit-identical to `Network` on the 6 dp
  fixtures, trial by trial and per element (VM, dart2js, dart2wasm,
  `-O4`). `BatchNetwork` now refuses no node kind.
- **Proposal caches:** `DpScratch` keeps a slot of cached proposal rows
  per element of a block (the working buffers are shared), so the batch
  keeps the scalar engine's per-cluster row cache. A slot is 320 KB per
  cluster, so dp networks cap `blockSize` at the slots that fit in 64 MB
  (52 with 4 clusters, 69 with 3). AOT, 4 clusters, 32 elements, 200
  trials: 1.18 ms per element-trial vs 1.25–1.29 ms for a `Network` per
  element.
- **Tangents:** dp steps carry none (their outputs are counts and data);
  the clusters' means get zero tangents. `dp_mixed` (dp next to a
  continuous HGF) is now tangent-checked, over 40 trials (its dp node
  makes the full check take ~50 s on the JIT VM).
- **Web parity test:** its three checks now yield between fixtures, with a
  10-minute timeout. Run synchronously, the longer batch check kept Chrome
  from loading the other dart2js suites ("Timed out waiting for browser
  to load test suite").
- **Not yet:** fitting dp networks (unchecked item under Phase 8). pyhgf
  defines no surprise for a dp-state node. The natural one is the predictive mixture
  `−log(Σᵢ nᵢ/(α+N) N(x; μᵢ, σᵢ) + α/(α+N) N(x; μ*, σ*))`, the two terms
  the step already compares. α changes the cluster assignments
  discretely, so its likelihood is piecewise smooth: exact tangents
  would ignore the jumps, which suggests Nelder–Mead or NUTS on finite
  differences.

#### dp fitting, data import/export, deep-learning quick start (2026-11-10): done

- **dp-state surprise** (`dpSurprise` in `dirichlet_process.dart`, the
  node's `NodeField.surprise`, `DpSurprise`): the observation's surprise
  under the Chinese-restaurant-process predictive, computed before the
  assignment, in log space; 0 on a missing observation; bit-identical in
  `BatchNetwork`. **Changed from the agreed formula:** the new-cluster term
  is the base measure's predictive `p₀(x)` (the mean density of the 20 000
  proposals, which the step computes anyway), not the candidate
  `N(x; μ*, σ*)`. The candidate is fitted to `x`, so with it α = 10⁴ scored
  better than α = 0.1 on three clean clusters; with `p₀` the NLL over α has
  its minimum where the node finds the three clusters (α ≈ 0.01–0.3, 300
  draws). Written up as [P20](upstream/README.md#p20).
  `Trajectories.nodeSurprise` stays NaN (pyhgf), so the parity tests need
  no switch.
- **Fitting dp networks:** hgf_fit already falls back to finite
  differences without exact gradients; `ObservationSurprise(DpSurprise())`
  serialises. The playground offers α and π_s per dp node, to the
  observations only (no response model reads clusters), MAP only, by
  Nelder–Mead; NUTS is disabled with the reason. **Cost:** a dp
  element-trial is ~1 ms on AOT and the JIT VM alike (`dp_cost.dart`):
  pyhgf's candidate search evaluates ~60 000 exps per trial (590 µs with
  every cluster row cached, +410 µs for the row of the cluster that
  learned). A Nelder–Mead MAP of one subject × 100 trials took 42 passes,
  ~20 s on the JIT VM; NUTS on finite differences would take hours. A 2×
  is possible with loop fusion; an order of magnitude would need fewer
  proposals (a deliberate divergence from pyhgf).
- **Playground data import/export:** `parseTable` (comma, semicolon with
  decimal commas, tab or whitespace; quoted cells; header detection; empty,
  `NA`, `NaN` … as missing; text columns set aside) replaces the old
  splitter, which collapsed empty cells (`1,,2` read as two values). A file
  with several numeric columns opens a column-mapping dialog (observations,
  and optionally responses for fitting, guessed from the names, with a
  preview). Exports (`export.dart`, `FilePicker.saveFile`, a download on
  the web): the trajectories in wide format with pyhgf's `to_pandas()`
  names, a fit's estimates (and NUTS draws), a recovery's truth and
  estimates per agent.
- **hgf_deep quick start:** `DeepNetwork.toJson` / `fromJson` (bit-identical
  predictions and continued learning), `Dataset.fromCsv` / `CsvData`,
  `minibatches`, `Standardiser` JSON, and `example/workflow.dart` on the UCI
  wine data (load, split train/validation/test, standardise, train with
  early stopping by `fit` or minibatches, evaluate, save, reload, predict):
  test accuracy 0.972 either way. README section "Getting started with your
  own data".

#### Export to code (2026-11-11): Dart and Python done

- **`package:hgf_fit/codegen.dart`.** `ExportSpec` (a network or a
  `FitCodec` model, the data, the fit settings) → `DartExport.script()` or
  `PythonExport.script()`; `dart run hgf_fit:export model.json --to
  dart|python [--fit map|nuts|none] [--data file.csv]`. The playground's
  Data card has a code button (Dart / Python): the current network with
  every slider value, the data, and, when parameters are chosen, the model
  and the fit as set up (method, restarts, chains, warm-up, draws, target
  acceptance, tree depth).
- **`NetworkPlan`** recovers the builder calls from a `Network.toJson()`
  snapshot: `addNodes` per node with its edges to earlier nodes (each list
  keeps its order), consecutive identical declarations merged
  (`nNodes`), implied nodes folded back into `addEfState` (learning
  chains; a run's fixed-rate prefix split off) and `addCategoricalState`,
  then `setInitial` / `setInitialVector` / `set*Coupling` for what the
  calls don't set. Parameters equal to the defaults are left out. The plan
  is replayed on a fresh `Network` and must give the same snapshot (bit
  for bit, edge order included) or it throws.
- **Dart script**: `buildNetwork()`, `buildModel()`, the data embedded and
  a CSV reader (one column per input column, `observed` flags when the data
  has a mask, responses), and a `main` that filters and fits as the
  playground does. The CSV keeps the values at unobserved trials: pyhgf
  (and hgf.dart) record them in the input node's mean, so "empty = missing"
  alone would change the trajectories.
- **Python script** (pyhgf + PyMC): the same calls on pyhgf's `Network`
  (`binary_parameters` and ef-state `xis`, which pyhgf ignores, become
  attribute writes), `set_attribute` / `set_coupling` helpers, hgf_fit's
  readouts written in JAX (`gaussian_readout_surprise`,
  `binary_softmax_surprise`, `categorical_softmax_surprise`,
  `softmax_surprise`; pyhgf's own functions for the observation
  surprises), and a PyMC model: the priors, the log-likelihood through
  `pytensor.wrap_jax` as a `pm.Potential` (pyhgf's `distribution` module is
  deprecated), `pm.find_MAP` or `pm.sample`. Flagged in the docstring:
  `ehgfMgfCorrection`, `DpSurprise`, `maxPosteriorPrecision`, and an input
  node's tonic volatility or autoconnection set after building (**found
  here**: pyhgf resets both to 0 for input nodes in `input_data`, hgf.dart
  only when it builds, so a value set afterwards is honoured by hgf.dart
  and dropped by pyhgf; it matters for inputs with a volatility parent).
- **Tests.** `test/codegen_test.dart`: 123 scripts (61 fixtures plain and
  with values changed after building, plus an IGT model) analyse clean
  with `--fatal-infos`, filter bit for bit like the original from the
  embedded data and from the CSV, and their models encode like the
  original; a generated MAP script prints hgf_fit's Laplace result.
  `test/codegen_python_test.dart` (`melos run test:export-python`, needs
  `tool/parity/.venv`): 114 exported networks run by pyhgf JAX (float64)
  match hgf.dart at the parity suite's tolerance (scalar nodes; the
  `*_mgf_correction` and `dp_missing` fixtures, which need a patched
  pyhgf, are left out), and a PyMC MAP is within 1e-3 of hgf_fit's.
  `apps/hgf_playground/test/export_code_test.dart`: every preset exports,
  with and without a model, and the exported plan filters like the
  playground.
- Left: hgf_deep networks and Julia (item 3 above); the Python export's
  transforms are PyMC's defaults (the MAP is the same, NUTS geometry may
  differ); `Population` priors (empirical Bayes) export as stubs.

#### Choice tasks: softmax choices, closed-loop simulation, the IGT (2026-11-10): done (library)

- **`SoftmaxReadout`** (hgf_fit): choices among options, option `k` with
  probability `exp(β vₖ) / Σ exp(β vⱼ)`, where `vₖ` is a weighted sum of node
  beliefs (`options: [{node: weight}, …]`, `field` default `expectedMean`).
  `SoftmaxReadout.nodes([...])` for one node per option (IGT decks);
  `{0: 1, 1: -1}` gives pyhgf's two-armed bandit (`W − L`). Exact gradients
  (checked against Richardson differences on both tasks), sampling, JSON
  (`FitCodec`, so workers and the fit host take it), and a GPU kernel
  (`GpuSoftmax`: a `logAddExp` chain, tangents from the IR): f32 matches f64
  to 2e-7 (values) and 7e-7 (gradients) on the IGT and bandit cases of
  `fit_check.dart`.
- **`BatchNetwork.predict()`**: the prediction sweep alone, reused by the
  next `step` (as `Network.predict`), with or without tangents; bit-identical
  to a plain `step`.
- **`HgfModel.simulateChoices(subjects, x, rng, reveals:)`**: the closed loop
  where the choice decides what is seen. Per trial: predict, draw the
  choice from the response model, observe only the inputs in
  `reveals[choice]` (and the subject's own observed flags), update. Returns
  fit-ready `Subject`s (observed mask + choices).
- **`IowaGamblingTask`**: the decks' payoff schedule (Bechara et al. 1994
  probabilities, drawn at random; units of $100), a network of four
  two-level continuous HGFs, its readout and reveals, and `data(choices,
  payoffs)` for recorded data. `example/iowa_gambling_task.dart`: 200
  agents × 100 trials, MAP of all of them in 0.46 s (JIT, one core);
  recovery r = 0.80 (ω shared across decks), 0.96 (log β).

### Phase 9: model builder (agreed 2026-11-16)

**Goal:** make hgf.dart useful to colleagues on their own data. That
means full functionality, and a node-based **model builder** in the
playground: drag and drop nodes, typed and *named* inputs and outputs,
a live preview (the engine re-filters at 60 fps on every edit, which
desktop node editors can't offer), simulated data and decisions, and
export to Dart and pyhgf. Julia comes after the upstream changes settle.
LSL / real-time sources are shelved until after this (Phase 8 item).

**Order (agreed):** the model *document* first, with no UI, then the
canvas in slices. The UI edits the document; everything else (engine,
fitting, export) reads it.

1. [x] **The model document** (`hgf.document/1`, `package:hgf_fit/document.dart`;
   done 2026-11-16, see "Model document" below).
   One JSON format for what the builder shows, which today lives in three
   places (`Network.toJson`, the `FitCodec` model, the playground's
   `ChoiceTask`):
   - the network by **ids**, not indices: nodes (a categorical, ef-state
     or dp block is one node; its implied nodes are addressed as
     `id.k`), a flat ordered edge list (value / volatility, strength),
     coupling functions, update scheme and settings, and overrides for
     what the builder calls don't set. Compiles through `NetworkPlan`'s
     calls, so a snapshot round-trips bit for bit (edge order included);
   - **named inputs**: input node, CSV column(s), what an empty cell means;
   - **named outputs**: a response (readout) with named options (CSV
     codes like `left`/`right`/`none`), what each option reveals (closed
     loop), and **trajectory outputs** (a node's field, e.g. a precision-
     weighted prediction error, written per time stamp: regressors for
     EEG);
   - free parameters with priors and transforms (targets by id);
   - the data layout: a participant column (one `Subject` each), a time
     column (time steps from differences) or a time-step column;
   - fit settings, and the canvas layout (ignored by the compiler).
   Test: every fixture and preset round-trips document ↔ `Network` /
   `HgfModel` bit for bit; the exports read named columns.
2. [x] **Expressions** (done 2026-11-16, see "Expressions" below) for
   transform nodes and option values: a small
   expression tree (arithmetic, exp/log/tanh/abs/clip, lags, a column
   of another participant) evaluated in Dart and printed as numpy/JAX
   and WGSL. Data transforms run once before filtering (not
   differentiated); model-side expressions lower to the fitting IR
   (`hgf_fit/ir.dart`), which gives the GPU kernel and exact gradients.
   Custom couplings and `ResponseModel.fn` closures stop being stubs
   in the exports.
3. [x] **Choice follow-ups** (done 2026-11-17, see "Choice follow-ups"
   below): a stickiness (perseveration) term, a
   lapse rate and a per-option bias (intercept: "nothing" needs a value
   of its own; today an option must name a node) on `SoftmaxReadout`,
   CPU, GPU and export.
4. [x] **Builder, slice 1** (done 2026-11-17, see "Builder, slice 1"
   below): a canvas for the HGF graph only. Typed ports
   (value and volatility edges drawn differently), inline checks (e.g. a
   binary node needs a continuous value parent; no cycles), automatic
   layered layout (HGF hierarchies are vertical), undo/redo; every preset
   opens in it; the preview pane reuses the playground's views. Check
   the Flutter node-editor packages first, but expect our own
   `CustomPainter` canvas.
5. [x] **Slice 2** (done 2026-11-17, see "Builder, slice 2" below):
   inputs and outputs: data-source nodes (CSV columns),
   transform nodes, readout nodes, named outputs; generate data and
   decisions from the preview (`Network.sample`, `simulateChoices`).
   Nested: the HGF network is one node of the data pipeline that
   opens into its own canvas (parent edges and data flows mean different
   things; one canvas for both gets confusing).
6. [x] **Slice 3:** participants (one network template per participant,
   bindings per participant, a group level via `HierarchicalModel`),
   wired to the fit view and the exports. First part done 2026-11-17
   (see "Builder, slice 3" below): free parameters, the group level in
   the document, fitting every participant from the builder; the exports
   of every participant and of the group level, Dart and pyhgf/PyMC
   (2026-11-17, see "Exports of every participant" below); relative
   bindings, team-mates' presses as inputs, simulated together
   (2026-11-17, see "Relative bindings" below).
7. [x] **Events onto a shared clock** (done 2026-11-17, see "Events onto
   a shared clock" below): event tables (a row per event on the session's
   shared clock) become one row per step on a grid shared by everyone in
   a session, each state held until its next event (zero-order hold), so
   `mate`/`mates_*` line up team-mates by the grid's time.
8. [ ] hgf_deep layers and a data-loading pipeline as nodes of the same
   kind; Julia export. Deep networks first (agreed 2026-11-17: building
   the structure and exporting it is useful without the data nodes):
   done 2026-11-17, see "Deep networks in the builder" below. The
   data-pipeline nodes (decimate, segment by events, filter rows,
   standardise, split): done 2026-11-17, see "Data-pipeline steps" below.
   Training deep networks in the builder (on the split's rows) and wiring
   models together (a deep network's predictions as columns the HGF
   inputs read; the exports reading the clock, steps and transforms):
   done 2026-11-17, see "Deep training and wiring" below. Continuous
   layers' wiring and couplings in the inspector: done 2026-11-19, see
   "Continuous levels in the builder" below. Left: Julia export.

9. [x] **Builder: performance and usability** (reported 2026-11-18, done
   2026-11-18, see "Builder: performance and usability" below): dragging
   no longer rebuilds the page, right-click menus on the web and with a
   moving mouse, searchable pickers for long lists, the inspector as a
   sheet on phones, cross-origin isolation for the deployed build
   (skwasm's render thread, through a service worker), a readable
   pipeline on phones, and one viewport mixin for the canvases.

In parallel (not blocking): dp-state on the GPU (ef-state and
categorical run there since 2026-11-18), a faster dp candidate search.

#### Choice kernel (2026-11-23): done

- **`SoftmaxReadout.choiceKernel` / `choiceKernelRate`** (φ, α; set both
  or neither): a decaying trace of past choices (Wilson & Collins 2019),
  `uₖ += φ cₖ`, `cₖ` from 0 and `cₖ ← cₖ + α ([k = r] − cₖ)` after each
  response (held after a miss). `α = 1` is one-back stickiness (same
  likelihood, tested). Parameters in the order `inverseTemperature`,
  `stickiness`, `choiceKernel`, `choiceKernelRate`, `lapse`, `bias_k`.
- **Carried response state.** `ResponseModel.stateSize` /
  `advanceState`, and `state`/`stateAt` on the `…After` methods: the
  callers (the bound response of every fit pass, `simulate`,
  `simulateChoices`, coupled simulation) keep it per element. Softmax
  carries `c` and `∂c/∂α`, so the forward-mode gradient stays exact
  without the generic tangent machinery (c depends on α and the data
  alone).
- **IR / GPU:** the trace lives in response slots `ckₖ` (before the
  response parameters, initial 0), written at the end of the response
  block, so forward tangents, reverse mode, exact Hessians, the CPU IR
  evaluator and every GPU kernel (also split over dispatches) get it
  without special cases. GPU vs f64: value 3e-7, gradient 4e-7.
- `FitCodec`, the Dart export, the pyhgf export (`softmax_surprise(…,
  choice_kernel=, choice_kernel_rate=)`, a `lax.scan`), default priors in
  the document (`N(φ, 2²)`, rate truncated to [0, 1]), and the builder's
  readout inspector (the rate appears once φ is set).
- Tests: a fit case (IGT, φ and α free, a missed choice) through the CPU
  gradients, reverse mode, Hessians, GPU fit tests and both exports;
  `α = 1` gives stickiness's likelihood; φ > 0 raises the repeat rate,
  φ < 0 lowers it.

#### Python export: empirical Bayes and MAP restarts (2026-11-23): done

- **Grouped MAP** (pooled parameters only) no longer falls back to NUTS:
  the script runs hgf_fit's `fitEmpiricalBayes` in Python. Each
  participant's MAP under the parameters' own priors (`build_model(…,
  pool=False)`) gives the starting populations; then, per iteration, each
  participant's mode under fixed populations (`build_model(…,
  populations=…)`, the population mean and sd as PyTensor shared
  variables, so nothing recompiles), with the Laplace covariance from
  central differences of the gradient (Jacobian included, as hgf.dart),
  and the M-step and summed Laplace evidence as in Dart (tolerance 1e-4,
  sd ≥ 1e-3). Group rows are `_typical` / `_spread` without intervals,
  as `ParticipantEstimates.fromEmpiricalBayes`. With shared parameters it
  still samples (hgf.dart's EB has none either). Test: 3 participants ×
  400 steps match hgf_fit's EB (estimates 1e-3, intervals 1e-2,
  population mean and sd 1e-3). On 80 steps both drift along a flat
  ridge in ω for ~190 iterations (log evidence agrees to 1e-3).
- **MAP restarts:** the document script's MAP (`optimise`: scipy
  L-BFGS-B on PyMC's compiled log density, compiled once per model)
  starts from the starting values and `RESTARTS` draws from the priors
  (`SEED`), keeping the best, as `fitMap(restarts:)`. The single-model
  script does the same around `pm.find_MAP`. Not the same draws as
  Dart's `Random`, so only the optimum is comparable.
- Found: calling `compile_logp` per optimisation made an EM iteration take
  seconds (minutes over a fit); cached, an iteration takes ~20 ms on 3
  participants.
- Left: transforms printed as pandas (the script's own `Transforms` class
  works and matches hgf.dart; pandas would only be cosmetic).

#### Builder: performance and usability (2026-11-18): done

Four reports from use: dragging a node feels slow in a browser; the
dropdowns get unwieldy with many nodes or parameters; right-click does
nothing on desktop (long-press works), though the help says right-click;
on phones, tapping a node shows its properties below the plots with no
sign that anything opened.

- **Dragging.** `moveNode`/`movePart` notified the whole `BuilderModel`,
  so every pointer move rebuilt the page: app bar, inspector and preview.
  Positions now notify `BuilderModel.layoutChanges`, which only the
  canvases hear (with the model, through `Listenable.merge`). The
  canvases also lay out each label once (`canvasText`, a cache cleared
  when fonts load, as `hgf_widgets`' plots do), draw the dotted grid in
  one `drawRawPoints` call instead of a circle per dot, keep each dashed
  volatility edge's path (`EdgeGeometry.dashedPath`), sit in their own
  `RepaintBoundary`, and the pipeline canvas computes its cards and wires
  once per change instead of on every hit test.
  Measured (`flutter build web --wasm -O4`, Chrome on an M-series Mac
  under 4× CPU throttling, 120 pointer moves dragging the network card):
  main-thread script time 2.74 s → 2.13 s. A drag now costs what a pan
  of the empty background costs (2.0–2.4 s): what is left is Flutter's
  per-frame rendering, not the builder. Served **cross-origin isolated**
  (COOP/COEP), skwasm renders on a worker and the same drag takes
  0.55 s of main-thread time, with pointer events handled twice as fast.
  GitHub Pages cannot send those headers (see the follow-ups).
- **Right-click** failed for two reasons. On the web the page let the
  browser's `contextmenu` through: Chrome on macOS opens its menu on the
  press and keeps the release, so Flutter never saw a secondary tap.
  `NoBrowserContextMenu` turns the browser's menu off while the pointer
  is over a canvas (text fields elsewhere keep it). And everywhere, a
  mouse or trackpad that moved 2 px between press and release handed the
  gesture arena to the canvas's pan (`ScaleGestureRecognizer` takes every
  button), dropping the secondary tap. The canvases now open their menus
  from raw pointer events (`RightClicks`) and ignore pans started with
  the secondary button. The help texts say "right-click (or
  long-press)" on both canvases.
- **Long lists.** `Pick` (the inspectors' labelled dropdown) opens a
  search dialog (`showSearchPicker`) past 8 items: words match anywhere,
  `x12` matches `x₁₂`, Enter takes a single match, headings group the
  items where given. So do "free a parameter" (+, grouped by node, the
  couplings and the response), the preview's participant picker, and
  the choice of implied nodes when wiring to a block, which used to cut
  the menu at 40 (later nodes could not be wired by dragging).
- **Phones** (narrower than 900 px): the inspector is a bottom sheet over
  the canvas and the preview. It always shows its top (the selected
  part's title), opens to just below the canvas when something new is
  selected, can be dragged, and its handle opens or closes it. The
  breadcrumbs and the preview's header overflowed below 434 px wide
  (most phones); fixed, and the page test now renders every preset at
  360 px too.
- Shared by the canvases (`builder/ui/canvas_support.dart`): the text
  cache, the grid, hit-test distances, menus at the pointer, snack
  messages, the zoom buttons, the keyboard shortcuts, right clicks.
- Tests (`test/builder_ui_test.dart`): moves notify the layout only; a
  node drag rebuilds the page twice (the undo step and the selection),
  not per move; right-click with a jittering mouse on both canvases;
  search matching and a long `Pick`; the phone sheet opens below the
  canvas and closes from its handle. 143 playground tests pass.

Follow-ups:

- [x] **Cross-origin isolation on GitHub Pages** (2026-11-18), for
  skwasm's render thread (4× less main-thread time while dragging,
  above). Pages cannot set headers, so `web/coi_sw.js` (our own, about
  40 lines) adds COOP `same-origin`, COEP `require-corp` and CORP to every
  same-origin response in its scope. It caches nothing, so new
  deployments arrive as before. Cross-origin requests (the engine and
  fonts from gstatic) are left alone; they send CORS headers and load
  under `require-corp`. A custom `web/flutter_bootstrap.js` registers it,
  waits for it to activate and reloads once *before* the engine loads, so
  nothing downloads twice. It also drops Flutter's `serviceWorkerSettings`:
  Flutter's deprecated `flutter_service_worker.js` only unregisters itself,
  and registering it would replace ours at the same scope. If a reload
  still leaves the page unisolated, it gives up for the session
  (a `sessionStorage` flag, so no reload loop). `?coi=0` opts out.
  Checked (`melos run check:playground-coi`, headless Chrome, plain static
  server; also by hand under a `/hgf.dart/` base path like Pages): the
  first visit reloads once and is isolated with skwasm's render worker,
  the second does not reload, MAP and NUTS fits run on 4 Wasm workers
  (through the fit host and from the page), and `?coi=0` in a fresh
  profile loads unisolated with skwasm single-threaded. Not checked:
  Safari and Firefox (both honour COOP/COEP from a service worker as far
  as we know; if not, the guard leaves the page as it was before).
- [x] **The pipeline canvas on phones** (2026-11-18): "fit to view" stopped
  at 0.3×, so on a 360 px screen the cards were unreadable and the data
  and fit cards were cut off. Chosen (over a top-to-bottom layout on
  phones, which would give saved positions a second meaning, and over an
  even smaller zoom): on canvases narrower than 600 px the pipeline's fit
  stops at 0.65×, where the cards can be read, and where the content
  overflows it shows the *start* (the data card, left) instead of the
  centre. Pan or pinch to follow the rest. Wide canvases fit as before.
  The automatic layout also lost its gaps: a column per stage the
  document *has* (data; transforms and deep networks; the network; the
  response and outputs; the fit), so the binary preset is data 0, network
  280, fit 560 instead of 0, 560, 1120 (on desktop it now fits at full
  size). When an edit adds or removes a column, cards on automatic
  positions are pinned where they were drawn, so nothing jumps.
  *Auto layout* packs them again.
- [x] **One viewport for the canvases** (2026-11-18): `CanvasViewport`
  (`builder/ui/canvas_viewport.dart`), a mixin on the canvases' `State`,
  holds pan and zoom, fit to view (`ViewFit`: margin, zoom range, the
  narrow-canvas minimum, show the start), fit again on a new document,
  the scroll wheel, pinch, right clicks and long presses, the zoom
  buttons, double taps, and the scale gesture's dispatch between a pan and
  the canvas's own drag (`startDrag`/`updateDrag`/`endDrag`). The
  network and pipeline canvases keep only their hit tests, drags, menus
  and painters (227 lines fewer between them). The move fixed two latent
  bugs. A fit on an empty first layout was marked as done and never ran.
  And the painter must be built *after* the fit, so `viewport` takes
  builders for the painter and overlays (the first frame painted the
  unfitted view until something else rebuilt; a widget test's
  `pumpAndSettle` hid this, a browser did not).
  Tests (`test/canvas_viewport_test.dart`, a probe canvas): the fits
  (centred, the phone minimum with the start shown, wide, no `showStart`,
  again on a new document, the fitted view on the first frame), drags on a
  thing vs the background, taps and double taps, scroll zoom about the
  pointer, a jittering right click; the compact layout and pinning,
  through auto layout and undo. 152 playground tests pass.
- [x] ~~`flutter test` on macOS needs the `hgf_gpu` user-define
  `bundle: false`~~ (2026-11-18: no longer). Since Dart 3.14, `dart test`
  hit it too: the SDK rewrites a bundled dylib's install name to its
  absolute path, and wgpu-native's release has 72 bytes of header room.
  The build hook now drops two empty load commands (`LC_SOURCE_VERSION`
  0.0, an empty `LC_DATA_IN_CODE`; `hook/macho_headroom.dart`, tested) and
  re-signs ad hoc, which leaves room for a 135-character path. 95/95
  native GPU tests and 152 playground tests pass on macOS with the
  bundled library.

#### Deep training and wiring (2026-11-17): done

The pipeline is now data → clock → steps → transforms → **deep
networks** → HGF network. A deep network trains on the table after the
transforms and appends its predictions as columns, which the HGF
network's inputs (and later deep networks) read like any other column.

- **Training** (`hgf_fit/document/deep_training.dart`): `DeepData` reads
  a network's rows (every column it reads present, labels one-hot), which
  of them it trains on (`DocDeepTraining.trainOn`, an expression with the
  transforms' data functions, e.g. `split == 'train'`; `null`: every
  row) and each row's participant. `DeepTraining` builds the network,
  initialises the weights (seeded), standardises the features on the
  training rows, and trains for the passes (fit or minibatches, shuffled
  by the pass number), then predicts every row it read; a continuous
  network filters each participant afresh, in order. `advance(rows)` does
  it a piece at a time (bit-identical to all at once; synaptic learning a
  whole pass per call, as it keeps its importance within a `fit`).
  `DeepResult`: the network, the standardiser, the predictions, the score
  per pass, training and held-out scores (accuracy, or R²), and
  `appendTo(table)`.
- **Wiring:** `DataLayout.deep` (the compiled layout takes
  `ModelDocument.deepFor(...)`: the networks whose columns the inputs,
  observed flags or response read, and those they read in turn) runs
  after the transforms. Without a cache it trains at once; a
  `TransformCache` keeps results by `DeepTraining.keyOf` (the network's
  JSON and a hash of the cells it reads, so unrelated edits don't
  retrain) and, with `trainDeep = false` (the builder), leaves missing
  predictions empty (unobserved inputs) and lists them in `pendingDeep`.
  `checkModel`: a transform reading a prediction is an error (transforms
  run first); a prediction column clashing with a data column is an
  error; a deep network reading a later one's column is an error.
  `simulateTogether` refuses inputs that read predictions.
- **Exports:** a deep network's Dart and pyhgf scripts read the CSV
  through `ModelDocument.deepPipeline(d)` (clock, steps, transforms and
  the earlier deep networks it reads), train on the `trainOn` rows, print
  training and held-out scores and write `<data>_<id>.csv` (the table
  read, plus the predictions). The Dart script uses hgf_fit's
  `DataLayout` and `DeepData` with an explicit training loop (equal to
  `DeepTraining` to the last digit); the Python one gets
  `pyDataPipeline` (the document export's `LAYOUT`, helpers and
  `transform(table)`, now shared) and `train_deep_<id>(table)`. An HGF
  document export trains the deep networks it reads inside
  `transform(table)` (Python) or through `DataLayout(deep: [...])`
  (Dart, `DocDeep.fromJson` literals). Tested on `deepDocument()` (events
  on the clock, a split, transforms, a continuous filter feeding a
  categorical classifier trained on the train rows, whose `p(left)` is
  the HGF input): Dart scripts equal hgf_fit, pyhgf agrees to 1e-9 (deep
  scripts and the HGF export's reader).
- **Builder:** deep networks train on the loaded data as you edit: up to
  `deepBudgetMs` (15 ms) per edit (small networks finish at once), the
  rest in slices between frames, with the progress on the card and the
  panel; a finished network refreshes the preview. Networks that read
  another's predictions wait for it. A deep card shows its status (pass,
  progress, training and held-out scores, or why it cannot train) and a
  row per prediction column, to drag onto an HGF input (dropping one on
  the background explains that transforms run first). The panel's
  Training section has "Train on the rows where" (offering the split's
  training part); continuous networks get a Filtering section. The
  preview (`deep_preview.dart`) shows the network on the canvas, the
  selected deep card, or a deep-only model's first: per target or
  category, the participant's targets (training and held-out rows in two
  colours) and the prediction, and the training score by pass. The HGF
  preview says which predictions it still waits for. Exports from the
  panel and the File menu read through the pipeline.

#### Data-pipeline steps (2026-11-17): done

An ordered list of row steps in the data layout, after the clock and
before the transforms (`DocData.steps`, `"steps"` in `hgf.document/1`;
`package:hgf_fit/document/steps.dart`). Expressions in steps see the
table at that step, with the transforms' data functions (lag, diff,
mate, …); each step works per participant.

- **`DecimateStep`**: blocks of `factor` rows (a block also ends where a
  `within` column changes), one row each; numbers aggregate by `how`
  (first, last, mean, sum, min, max, any, mode) or per column; labels and
  the participant, group and time columns keep the block's first row, so
  a 120 Hz grid decimated by 12 is a 10 Hz grid on the same clock, and
  `any` keeps a press between kept rows.
- **`SegmentStep`**: each row where `at` is nonzero starts a segment from
  `before` rows before to `after` rows after (none: up to the next); the
  later event takes overlapping rows; rows in no segment are dropped; a
  segment-number column and an optional rows-from-event column.
- **`FilterStep`**: keep the rows where an expression is nonzero.
- **`StandardiseStep`**: z-scores in place (population sd, as hgf_deep's
  `Standardiser`), per participant or overall, fitted on the rows an
  expression picks (`split == 'train'`).
- **`SplitStep`**: a label column (train / test, any parts and shares),
  each participant's rows in time order, or whole participants shuffled
  by a seeded mulberry32 (the same in Dart, on the web and in Python).
- `DataLayout.prepared` (clock, then steps) is what the transforms read;
  it tags its output, so readers given a prepared table don't step it
  again (found: the builder and `simulateTogether` passed prepared tables
  to `subjects`). `TransformCache.stepped` keeps the stepped table and
  each step's row count. `checkModel` follows the columns step by step
  (`DocPart.step(i)`): a step reading a column it doesn't have yet is an
  error; overwriting a column, a no-op decimation or standardising
  nothing a warning.
- **Exports:** the Dart scripts build the steps as constructor calls; the
  pyhgf scripts get `STEPS` and `run_steps(table)` (a port of every step).
  `steppedDocument()` (every kind, on the clocked fixture) gives the same
  table, subjects and outputs in Dart, in the exported Dart script and in
  the exported Python script.
- **Builder:** step cards chain into the Data card from the left (rows
  after each step on the card; the Data card shows raw → prepared rows).
  Right-click the canvas or the Data card ("Add a data step…"), or the
  Data panel's "Data steps" list; a step's card menu moves it earlier or
  later, adds one after it, deletes it. The step panel
  (`step_inspector.dart`) edits each kind (aggregates per column, columns
  as chips, the split's parts as `train 0.8; test 0.2`); with a clock,
  decimation shows the new step size. New steps get defaults that keep
  the preview running (segments at `diff(trial) != 0` when there is a
  trial / round / block column).
- Left: the deep exports read the raw CSV (no clock, steps or
  transforms), and deep training doesn't use the split yet: both done
  with training in the builder (see "Deep training and wiring").

#### Deep networks in the builder (2026-11-17): done

A model document holds an HGF network, deep networks (pyhgf's
`DeepNetwork`, hgf_deep), or both; the UI keeps each simple on its own.

- **Document** (`hgf_fit/document/deep_document.dart`, `"deep"` in
  `hgf.document/1`): `DocDeep` (id, name, `DocDeepSettings`, `DocLayer`s
  in pyhgf's order, target layer first, feature and target columns,
  `categories` for a label column read one-hot, `DocDeepTraining`:
  optimiser, learning kind, init, seed, passes, minibatch, standardise,
  shuffle). Structure only (no weights); `build()` gives a fresh
  `DeepNetwork`. All 74 hgf_deep fixtures round-trip (structure JSON
  identical). The HGF network is now optional: an empty one is left out of
  the JSON, `hasNetwork` says which, `compile()` throws without one;
  `checkModel` checks each deep network (hgf_deep's own build checks with
  the layer named, column counts against layer sizes, columns against the
  data) under `DocPart.deep(id)`. hgf_fit now depends on hgf_deep.
- **Exports** (`hgf_fit/codegen/deep.dart`): `DeepDartExport` and
  `DeepPythonExport`, one self-contained script per deep network (a
  mixed document exports one file per model): `buildNetwork()`, a
  replaceable `readData()` (rows with a gap skipped, labels one-hot),
  standardise, train (`fit` or minibatches) or filter (continuous), print
  accuracy / R², write `<data>_<id>.csv` (the data plus a prediction
  column per target node) and, in Dart, the trained network's JSON.
  `deep_export_test.dart`: four networks (binary with tonic volatility,
  three labels with `none` among them, regression with an expression
  coupling in minibatches, a continuous filter) analyse clean and run;
  with `tool/parity/.venv`, pyhgf's predictions agree to 1e-9 (no shuffle,
  no seeded init, `DeepFixes.none`; flagged in the Python header
  otherwise). Found on the way: a diverging network (SGD on weights of 1)
  over several passes amplifies the two engines' last-digit differences
  without bound (every single pass agrees to 1e-14); not a bug, the test
  avoids it.
- **hgf_deep:** `DeepNetwork.toJson` / `fromJson` now save expression
  couplings (`couplingText` / `parseCoupling`).
- **Builder:** right-click the pipeline (or the overview's chips) to add
  an HGF network or a deep network; the HGF card, response, outputs and
  fit only appear with an HGF network. A deep card lists its features and
  targets; drop data columns on them (the feature and target layers
  follow the number of columns; a text column becomes a categorical
  target over its labels). Double-click opens its layer canvas
  (`deep_canvas.dart`): features on top, targets at the bottom, dense or
  one-to-one connections, up to 24 nodes drawn per layer, "+" between
  layers inserts a hidden layer, Delete removes one. The inspector
  (`deep_inspector.dart`): templates (classifier, regression, continuous
  filter), columns (typed when there is no data), network settings,
  training, Export Dart / pyhgf; per layer: name, size, target kind,
  activation (a name or an expression in `x`), volatility level, ω, bias,
  one-to-one. File menu: an export pair per deep network.
- Left: training and a live preview in the builder, and wiring a deep
  network's predictions into the HGF network (both done, see "Deep
  training and wiring"); continuous layers' couplings and per-layer
  volatility children in the inspector (done, see "Continuous levels in
  the builder"), Julia.

#### Zoom and pan on the time axis (2026-11-19): done

Phase 5's open item, and needed for the 120 Hz game sessions (~36k steps
per 5-minute block), where a whole-series plot shows an envelope only.

- **hgf_widgets:** `PlotViewport` (a `ValueNotifier<(double, double)?>`,
  null = every trial) is the visible x window of linked plots, shared like
  the hover cursor; `resolve` keeps a window inside the series (so a
  shorter series after a data change needs no reset), with a 4-trial
  minimum span. `TrajectoryPlot(viewport:)` reads it at paint time, so
  zooming repaints the panels without rebuilding them; the y range refits
  to the visible trials. Gestures: Ctrl/⌘ + scroll, a trackpad pinch
  (`PointerScaleEvent` on the web, pan-zoom events on desktop) or a
  two-finger touch pinch (each finger stays on its trial) zooms about the
  pointer; plain scroll zooms too unless the plot sits in a `Scrollable`
  (the phone layouts' lists keep their scroll; the event is claimed
  through the pointer-signal resolver only when the plot acts); a mouse
  drag on a zoomed plot, a sideways scroll or Shift + scroll pans; touch
  drags still scrub the hover cursor; double-click resets. An explicit
  `xRange` still fixes the range. `PlotViewportBar`: the window as a thumb
  on a track over the series (drag or tap to pan), zoom out / in, show
  everything, and "trials a–b of n".
- **Playground:** the home view's panels and the choice task's share one
  viewport, with the bar under the playback bar; a new preset resets it,
  and playback moves the window to keep the cursor in view. The builder's
  preview (HGF panels, response and outputs) and a deep network's
  prediction plots (rows) share one too, with the bar above them.
- Tests: hgf_widgets `viewport_test.dart` (window maths; wheel zoom keeps
  the trial under the pointer; in a list plain scroll scrolls and Ctrl
  zooms; mouse drag and sideways scroll pan; touch scrubs, two fingers
  pinch; a fixed `xRange` ignores it; the bar); playground
  `playground_test.dart` (every panel shares the bar's viewport, playback
  follows, a preset resets).

#### Continuous levels in the builder (2026-11-19): done

A continuous deep network (pyhgf's `kind="continuous"` layers) was a
chain in the builder: each level the value parent of the one below, with
only ω editable, and inserting or removing a level silently broke any
explicit `valueChildren` / `volatilityChildren` (indices into the layer
list).

- **Document** (`DocDeep`): `valueChildOf(i)` / `volatilityChildOf(i)`
  resolve hgf_deep's default (no child index: the value parent of the
  layer below), `parentOf(i, volatility:)` inverts them,
  `withChildren(i, value:, volatility:)` writes a level's wiring the short
  way (the default stores no indices, so documents stay as they were).
  `insertLevel(at, layer)` slots a level into the chain (the value parent
  of `at − 1`, taking over that layer's value parent; indices above
  shift); `removeLevel(r)` bridges it (its value parent takes its value
  child, its volatility parent loses its child; a level left with no
  child falls back to the default and `checkDeep` reports a clash).
  `DocLayer.copyWith` now edits the continuous fields (it dropped them).
- **Builder:** the level panel (`_ContinuousLevel`) picks what a level is
  the value parent and the volatility parent of (only layers below without
  another parent of that kind; "nothing" for one of the two), the value
  coupling and one-to-one value edges, κ and one-to-one κ (set on
  choosing a volatility child under the unbounded update when the sizes
  allow, since it needs it), ω (the observation layer's: its noise, empty
  = 0), the drift ρ and the AR(1) λ, and "Add a level above" (also on top,
  which the canvas's "+" can't). Any level above the observations can be
  removed while two layers remain (`canRemoveLayer`); a new level is as
  wide as the layer it predicts. The canvas draws the actual wiring:
  value edges solid, volatility edges dashed and tinted, and edges past
  other levels (a noise parent of the observations) as arcs on the right;
  the bar's summary names non-adjacent children. A *Continuous HGF*
  template: observations ← a level ← its volatility.
- Exports and training needed nothing: they already wrote every
  continuous field.
- Tests: hgf_fit `deep_document_test.dart` (resolution, short-form
  wiring, insert / remove keep every relation and round-trip, `copyWith`);
  playground `builder_deep_test.dart` (rewiring through the model, the
  panel at two widths, adding a level from it).

#### Model document (2026-11-16): done

- **`NetworkDocument`**: nodes by id (`ScalarNode`, `CategoricalNode`,
  `EfStateNode` (a group when `nNodes > 1`, as one `addEfState` call
  makes it), `DpStateNode`), a flat ordered `DocEdge` list, overrides
  (`InitialOverride`, `CouplingOverride`, `VectorOverride`) for what the
  declarations don't set, and the settings. Implied nodes are `id.k`
  (`NodeAddresses`). It compiles to `NetworkPlan`'s `BuildCall`s in node
  order, each edge declared by its later endpoint (only scalar nodes, and
  an ef-state node's value edge to a dp-state node, declare edges; anything
  else is a `FormatException` that says which node to move).
  `NetworkDocument.fromNetwork` goes through `NetworkPlan` (merged
  `addNodes` calls split into one node each). All 160 fixture networks
  (plain and perturbed) round-trip through JSON bit for bit (snapshot and
  trajectories, every field).
- **`ModelDocument`**: the network plus named inputs (`DocInput`: node,
  columns, `categories` for label columns, an observed-flag column), the
  response (`DocResponse`: `FitCodec` readout JSON with node addresses,
  option labels, reveals per option), parameters (`FitCodec` JSON with
  addresses in `node`/`parent`/`child`), trajectory outputs (`DocOutput`:
  a node's field or `surprise`, e.g. prediction errors for EEG), the data
  layout (`DocData`: participant column, time or time-step column), fit
  settings (`DocFit`) and an opaque canvas `layout`. `fromNetwork` /
  `fromModel` name inputs as the exports' CSV does (`observation`,
  `input_<i>`), so an exported CSV loads straight back.
- **`CompiledDocument`**: `network`, `model`, inputs in network order,
  `reveals` for `simulateChoices`, `subjects(CsvData)` (one `Subject` per
  participant, labels matched before missing markers: CsvData counts
  `none` as missing, which would have dropped every "nothing" press),
  `outputs(traj)` with `recordedFields`, and `exportSpec()`: the Dart and
  Python exports now take `ExportSpec.columnNames` and read the
  document's column names (a label input becomes one-hot `<name>_<label>`
  columns; choices are codes). Tested end to end: a 3-option
  (left/right/none) document's exported Dart script reads its named CSV and
  prints the in-process Laplace result.
- `CsvData` moved from hgf_deep to `package:hgf` (hgf_deep re-exports it).
- **Found:** a NaN input on an unobserved trial makes the parents' beliefs
  NaN from then on, in pyhgf (JAX and rshgf) and in hgf.dart: the mask is
  applied by multiplication ([P22](upstream/README.md#p22)). Documents
  read empty cells as 0 and unobserved. Open: an engine fix behind
  `NetworkFixes` (`jnp.where` semantics), as for P21.
- Left for later steps: label decoding in the exported scripts (they read
  numbers), relative bindings (team-mates), and transforms (step 2).

#### Expressions (2026-11-16): done

- **`Expr`** (`package:hgf`): parse (`2 * tanh(x / 2)`, `a.mean > 0`,
  `` `press left` ``, `press == 'left'`; `^`/`**`; errors carry the
  offset for the builder's text fields), a canonical print that parses
  back, closures for evaluation, and simplified symbolic derivatives.
  Functions: exp, log, sqrt, abs, sign, tanh, sigmoid, min, max, clip,
  where; data only: lag, diff, mate, missing, fill. `abs'(0) = 1`, as in
  JAX, so exports agree at the kink.
- **`ExprCoupling`**: a coupling written in `x`, with g′, g″, g‴
  derived. `parseCoupling` reads a name or an expression (they can't be
  confused: an expression reads `x`), so `Network.toJson`, `NetworkSpec`,
  `NetworkPlan` and the model document carry it as their `coupling_fn`
  string. Lowered to the IR (`lowerExpr`, new `sqrt`/`sign` rules and
  a CPU `sqrt` opcode): GPU kernels (f32 err 4e-7), forward tangents,
  reverse mode and exact Hessians all agree. Exports: Dart
  `ExprCoupling('…')`, pyhgf `lambda x: …` in JAX; pyhgf runs them at the
  parity tolerance (two synthetic networks joined `fixtureNetworks`).
- **`ExprReadout`** (`hgf_fit`): `choice` (softmax over option values,
  β written in), `gaussian` (mean and precision expressions) or
  `surprise` (any surprise reading `response`); beliefs bound by name,
  parameters fitted by name. Exact gradients from the symbolic
  derivatives (checked against finite differences), `GpuExprReadout` on
  the GPU, `FitCodec`, and exports (Dart constructor; pyhgf an
  `expr_readout_surprise` in JAX, scoring within 1e-8 of hgf_fit). It is
  what `ResponseModel.fn` was for; `fn` itself stays a stub in exports.
- **Data transforms** in the model document (`DocTransform`,
  `"transforms"`, applied by `CompiledDocument.transform` before
  `subjects`): new columns from expressions over columns and earlier
  transforms, per participant (`lag`, `diff`), labels compared as written
  (`none` is a press, not a gap), missing cells stay missing.
  `mate(x, k)`: the k-th other member of the participant's group
  (`DocData.groupColumn`, e.g. team per block) at the same time value,
  so reshuffled teams just work. The exports name derived columns in
  their header (the CSV must hold them).
- In a document's `ExprReadout`, `<address>.<field>` variables
  (`ball_v.expected_mean`, `cat.2.mean`) bind themselves.
- Left: printing transforms as pandas in the Python export; the
  builder UI (expression fields with live errors) comes with the canvas.
  (The previous response in readout expressions came with step 3.)

#### Choice follow-ups (2026-11-17): done

- **`SoftmaxReadout`** has three optional terms, each a parameter only
  when set (null leaves it out, so existing models keep their parameter
  lists): `bias` (per-option intercepts `bias_0`, `bias_1`, …; an option
  may now be empty, `{}`, and is then worth its bias alone, e.g. "do
  nothing"; only differences matter, so fit all but one), `stickiness`
  (`κ`, added to the option chosen on the previous trial; nothing on the
  first trial or after a miss) and `lapse` (`ε`: `(1 − ε) softmax(u) + ε /
  K`). Utility `uₖ = β vₖ + bₖ + κ [k = prev]`; parameters in the order
  `inverseTemperature`, `stickiness`, `lapse`, `bias_k`. Exact gradients
  (checked against finite differences), `FitCodec`, Dart and pyhgf
  exports (`softmax_surprise(…, stickiness=, lapse=, bias=)`).
- **The previous response** reaches response models through
  `ResponseModel.surpriseAfter` / `surprisePartialsAfter` / `sampleAfter`
  (defaults call the plain methods, so custom models and
  `ResponseModel.fn` are unchanged; `readsPreviousResponse` says who
  uses it). `simulate` and `simulateChoices` pass the previous draw.
  In the IR, `TrialSource.previousResponse()` (−1 where there is none):
  the CPU reverse mode, the batch kernel, the fit kernel (`respPrev`) and
  the gradient kernel.
- **`ExprReadout`** reads `previous` (−1 where there is none), so
  `where(previous == 0, kappa, 0)` writes a stickiness by hand; GPU and
  pyhgf exports included.
- Tests: two fit cases (the IGT plus a "pass" option with all three
  terms and a missed choice; a bandit `ExprReadout` with stickiness
  through `previous`) run through the CPU gradients, reverse mode and
  Hessians, the GPU fit tests and both exports; simulated choices show
  the repeat rate rising with `κ > 0` and falling with `κ < 0`, a large "pass" bias
  passing, and a lapse of 1 choosing uniformly.
- ~~Left for later: a decaying choice trace (choice kernel, Wilson &
  Collins 2019)~~ (done 2026-11-23, see "Choice kernel") instead of one-back stickiness, which needs carried
  state; the playground presets don't expose the new terms yet (the
  builder's readout node will).

#### Builder, slice 1 (2026-11-17): done

- **Our own canvas**, as expected. The pub.dev node editors (node_flow,
  fl_nodes_v2, vyuh_node_flow, graph_flow, …) are generic flow editors:
  none knows that parents sit above children, that one node can stand
  for a block of implied nodes, or re-filters at 60 fps, and each would
  be a dependency to keep compatible with dart2wasm. `BuilderCanvas` is a
  `CustomPainter` with its own gestures (no `InteractiveViewer`, whose
  pan fights node drags).
- **Document edits and checks in `hgf_fit`** (`document/edit.dart`):
  `NetworkDocumentEdits` (`withNode`, `withoutNode`, `replaceNode` with
  renames and shrinking blocks, `withEdge`, `replaceEdge` dropping the
  override that would win, `withParam`, `freshId`, and `ordered`, which
  keeps the document's node order when it compiles and otherwise puts
  dp-state and categorical nodes first, then ef-state, then scalar nodes,
  so the builder never thinks about order). `checkNetwork` returns
  `DocIssue`s (error or warning, with the nodes and edges concerned):
  kind rules (binary nodes take value edges only, a constant node takes
  no parents and needs a value child, categorical edges go to its
  implied nodes, dp-state clusters must add up to the batch size, …),
  cycles, duplicate edges, couplings that don't parse, overrides that
  address nothing, then whatever building throws. Warnings: a binary
  node without a continuous value parent, a coupling function without
  value children, a pair coupled both ways. All 164 fixture networks
  pass with no issues.
- **The builder page** (`apps/hgf_playground/lib/src/builder/`): a third
  destination in the shell, plus "Edit in builder" on the HGF page
  (opens its network with its edits). `BuilderModel` holds the
  document, the node positions, the selection, undo/redo (snapshots; a
  drag or slider is one step: `checkpoint()` then `record: false`), the
  issues, and the preview: the network built from the document and
  filtered on simulated data per input (reversals for binary, random
  walks for continuous, category reversals, mixtures for dp-state, at
  most 150 trials there) after every edit, coalesced to one per frame.
  The preview is the playground's `HgfTrajectoryView`, labelled by
  address.
- **Canvas:** layered automatic layout over document nodes (inputs at
  the bottom, barycentre ordering; a categorical or ef-state block is
  one node); typed ports (on top: parents, below: children; filled:
  value, hollow: volatility); dragging a wire shows green or red and the
  reason under the pointer, and when either end is a block a menu lists
  the allowed implied addresses (e.g. `x0.7`, the categorical node's
  shared volatility parent); value edges solid, volatility edges dashed
  and tinted, strengths and implied addresses labelled; nodes and edges
  with issues outlined in red or amber; live μ beside each node.
  Double-click adds a node, right-click adds parents/children or
  deletes, Del, Ctrl+Z / Ctrl+Shift+Z, F to fit, wheel or pinch to zoom.
- **Inspector:** a node's id (renames references), kind, the
  playground's parameter sliders, the coupling (named or an expression
  in `x`, parse errors as you type), block settings (categories, group
  size, dimension, learning, ν, α, batch size) and its edges; an edge's
  type, strength and direction; with nothing selected, the palette and
  the update scheme. The issues list selects what it names.
- Files: save/open the `hgf.document/1` JSON with the canvas positions
  in `layout.nodes`; a bare network document or `Network.toJson` opens
  too. Every preset opens in it and builds the same network
  (`test/builder_test.dart`, with a widget test that drags a wire from a
  port and deletes it from the keyboard).
- Left for later: implied nodes' own parameters (only as overrides
  through the document today; the categorical node's pyhgf arguments are
  editable), multi-select and copy/paste, sending a built network back to
  the HGF page (its data and fitting views assume one input; slice 2's
  data pipeline will feed them), ef-state xis.

#### Builder, slice 2 (2026-11-17): done

- **Nested canvases.** The builder opens on the model's *pipeline*, left
  to right: a data card (its columns, each with a port; roles tagged:
  participant, time, group), transform cards, the HGF network as one card
  (a row per named input; double-click or Enter opens the slice-1 canvas,
  a breadcrumb leads back), the response and the output cards. Wires are
  not stored: they are drawn from the document's references (an
  expression's variables, an input's columns, the response's column, the
  beliefs the response and outputs read). Drag a column's port onto a
  network input to read it, onto the response to record it, onto the
  background to make a transform of it; drag the network's beliefs port
  onto the background for an output. Undo covers both canvases (one
  history of `ModelDocument`s plus both layouts).
- **`BuilderModel` holds a `ModelDocument`** (`doc` is still its network,
  so slice 1 is unchanged). Every refresh matches the inputs to the built
  network's input nodes (`withInputsFor`: a new childless node gets an
  input named after it), runs `checkModel` against the loaded data's
  columns and compiles. Presets with a choice task open with their
  response (softmax over the decks/arms, option labels, reveals).
- **Data:** a loaded CSV (pick the participant in the preview) or
  simulated inputs as before, now with simulated responses
  (`CompiledDocument.simulate`: `simulateChoices` when options reveal
  inputs, else the response model's draws at the parameters' typical
  values). "Save simulated data" writes the document's own columns
  (`toCsv`; `subjects` reads it back); "Save with outputs" appends each
  named output to the data's rows (`withOutputs`), so the data's own time
  stamps stay next to the regressors (EEG). File → Export writes the Dart
  or pyhgf script from `CompiledDocument.exportSpec` with the previewed
  data (the fit when there are free parameters).
- **Inspector per part:** the data layout (participant, time or time-step,
  group column), transforms (name, expression with live parse errors,
  who reads it), inputs (name, column(s), category labels, observed-flag
  column), the response (Gaussian, binary or categorical softmax, softmax
  over named options with weight, bias, stickiness and lapse, or one
  expression per option with its parameters; recorded column, option
  labels, what each option reveals) and outputs (node, field or
  surprise). The preview adds the responses (recorded or simulated) and up
  to four outputs above the network's trajectories.
- **`hgf_fit`** (`document/model_edit.dart`): `ModelDocumentEdits`
  (`copyWith`, `withNetwork` with node renames followed into inputs,
  outputs, readout addresses, `ExprReadout` beliefs and parameters;
  outputs and parameters on removed nodes dropped; `withInputsFor`;
  `replaceInput` renaming reveals; transforms and `renameColumn`;
  outputs; `withResponse`), `checkModel` (network issues plus inputs,
  names, unknown columns, readouts that don't decode, outputs, data
  layout; `DocIssue.parts` names the pipeline part), and on
  `CompiledDocument`: `networkAt(x)`, `filter`, `simulate`, `toCsv`,
  `withOutputs`. `Expr.renamed` in `package:hgf`. Tests: CSV round trip,
  simulated choices, outputs per row, checks, renames (hgf_fit); presets
  with responses, adding parts with undo, two participants through a
  transform, renames, save/open, and a widget test dragging a column onto
  the network's input then double-clicking into the network.
- Left for later: generated data for inputs that read transforms (the
  simulation feeds the network directly; a saved CSV then holds the
  derived column), label decoding and pandas transforms in the exported
  Python, a decaying choice trace, multi-term softmax options in the
  inspector (JSON only), fitting from the builder (slice 3).

#### Builder, slice 3 (2026-11-17): first part done

- **Free parameters in the document**, edited by name
  (`document/parameters.dart`, `ModelDocumentParameters`): `freeTarget`
  names a parameter after what it sets (`omega_x2`, `kappa_x2_x1`,
  `w_x1_x0`, `beta`, …) with a prior around the current value
  (`suggestPrior`: ω `N(ω, 2²)` on [−16, 4], log-normal with the value as
  median for precisions, α, κ and β, normal for means, value couplings,
  stickiness and biases, truncated to [0, 1] for a lapse);
  `fixTarget`, `withPrior` (the transform follows the prior),
  `replaceParameter` (renames followed by the group level),
  `withoutParameter`. `checkParameters` (part `DocPart.fit`, run by
  `checkModel`): names, priors, targets that address no node or edge,
  response parameters the response model doesn't have.
- **The group level** (`DocGroup` in `ModelDocument.group`, JSON
  `"group"`): pooled parameters with their populations (`DocPopulation`:
  hyperpriors on μ and σ on the parameter's unconstrained scale;
  `around(prior)` gives `N(y₀, 1.5²)` and `HalfNormal(1)`), shared
  parameters and the parametrisation. `CompiledDocument.hierarchical` is
  the `HierarchicalModel`. MAP fits a group by empirical Bayes, NUTS
  samples the joint posterior; sharing under MAP is an error (empirical
  Bayes can't share). Removing a node, the response or a parameter drops
  it from the group.
- `CompiledDocument.currentValues()`: the free parameters' values as the
  document sets them, so the builder's preview and simulations follow the
  sliders, not the priors' typical values. A response of type
  `ObservationSurprise` reads no response column (`DocResponse.readsData`):
  "fit to the observations" is a response model in the builder.
- **Playground:** `DocumentFitJob` (MAP + Laplace or NUTS per
  participant, empirical Bayes, hierarchical NUTS; every method starts
  from the participants' MAP estimates) on the HGF page's `FitEngine`
  (the same pool, GPU and host isolate / Web Worker; encoded for the web
  host). It returns a full parameter vector per participant (shared
  values repeated) with 95 % intervals, and the group's typical values
  and spreads.
- **Builder:** a Fit card on the pipeline (method, the free parameters and
  their roles, fitted / stale); its inspector lists the parameters (name,
  prior type and numbers, individual / pooled / shared, the population's
  hyperpriors), the method and its settings, the Fit button with progress,
  and the results: per parameter a forest plot over participants (with
  the group's typical value, and simulated participants' true values as
  rings; a tap previews that participant), "preview at the estimates",
  and the estimates as CSV. "free" chips beside the network inspector's
  sliders, the edge strength and the response's parameters. Without
  loaded data the builder simulates 1–200 participants, each with its own
  inputs and, for several, its own parameter values drawn about the set
  ones (±0.3 sd on the unconstrained scale), which makes the fit a
  recovery check; several participants name a participant column.
  "Save with outputs" uses each participant's estimates.
- Tests: hgf_fit `document_parameters_test.dart` (suggestions, checks,
  group JSON round trip and compile, renames and removals, empirical Bayes
  on simulated participants, fit to the observations); playground
  `builder_fit_test.dart` (simulated participants, the four methods
  through the web host's wire format, preview at the estimates, stale
  results, the estimates CSV, the Fit panel's widgets at two widths).
- Left: relative bindings, a hierarchical
  parameter recovery (simulate from the populations), per-participant
  convergence diagnostics in the panel, and editing hyperpriors other
  than normal / half-normal. (The exports followed, below.)

#### Exports of every participant (2026-11-17): done

- **A model document's scripts read its own CSV**: `ExportSpec.layout`
  (a `DataLayout`, below) switches both generators to a document script
  that reads every participant as the builder does (labels, one-hot
  categories, observed-flag columns, a participant column, time or time-step
  columns, the transforms with `lag`/`diff`/`mate`), fits them all, writes
  `<data>_estimates.csv` (the builder's estimates CSV, group table
  included) and, with named outputs, `<data>_outputs.csv` (the data with a
  column per output, each participant filtered at their estimates: the EEG
  regressors). The data is embedded (`ExportSpec.csv`) or read from a file
  given on the command line (`dataFile` as the default).
  `CompiledDocument.exportSpec` fills in the layout, the group and the
  outputs; a model without free parameters exports without a fit.
- **Dart:** `buildNetwork()`, `buildModel()`, `buildGroup(model)` (a
  `HierarchicalModel` with the populations' hyperpriors), `networkAt(x)`,
  the `layout` as a `DataLayout(...)` literal, `outputs(traj)`. MAP +
  Laplace per participant, NUTS per participant, empirical Bayes or
  hierarchical NUTS, each starting from the participants' MAP estimates as
  the playground does: the scripts' results equal the in-process fits bit
  for bit (estimates, both CSVs; `test/document_export_test.dart`, which
  also analyses the scripts with `--fatal-infos`).
- **Python (pyhgf + PyMC):** the reader and the transforms ported
  (`parse_csv`, `participants`, a `Transforms` class with hgf.dart's NaN
  and text semantics: the generated code gives the same columns and
  subjects to 1e-12 on a reshuffled-teams table using every data function),
  one PyMC model over all participants (individual parameters with
  `dims="participant"`, pooled ones non-centred or centred around a
  population on hgf_fit's unconstrained scale through the parameter's own
  transform, shared ones once; one jitted, `wrap_jax`ped likelihood per
  participant). MAP per participant is `find_MAP` plus Laplace intervals
  from central differences of the gradient (no Jacobian, as hgf_fit):
  hgf_fit's estimates and intervals to 5 digits. With a group level the
  script samples the joint posterior by NUTS (also under MAP: PyMC has no
  empirical Bayes, and the docstring says so); it agrees with hgf_fit's
  hierarchical NUTS within Monte Carlo error. Outputs match hgf.dart to
  1e-15 (`test/document_export_python_test.dart`, in
  `melos run test:export-python`).
- **Library:** `ParticipantEstimates` (hgf_fit: from Laplace, empirical
  Bayes, NUTS or a hierarchical fit; `toCsv`, `toString`, `byParticipant`)
  with `GroupRow`/`GroupEstimate` moved from the playground (its fit job and
  estimates CSV now use it); `DataLayout`/`LayoutInput`
  (`hgf_fit/document.dart`: `subjects`, `transform`, `participantRows`,
  `withColumns`), which `CompiledDocument.subjects`/`withOutputs` now
  delegate to; `CsvData.toText()` in hgf.
- **Builder:** File → Export writes every participant: simulated ones
  embedded, loaded data read from its file (by name, next to the script, or
  a path on the command line).
- **Found:** `pm.sample` with JAX inside deadlocks in PyMC's forked chain
  processes (0 % CPU forever), so every exported script samples with
  `cores=1` (the old single-subject one too). Without `jax.jit` around the
  likelihood, PyMC's gradient retraces pyhgf every call (≫ 10 min for a
  3-participant fit; 3 ms per gradient jitted). The parity venv's pyhgf
  still crashes on a categorical node after a continuous one
  ([P7](upstream/README.md#p7)); the Python tests put it first.
- Left for later: generated data for inputs that read transforms (the
  simulated CSV then holds the derived column, and the script's transform
  would clash with it), ~~Laplace intervals for pooled parameters under MAP
  in Python (it samples instead), MAP restarts in the Python export (PyMC
  starts from the initial values only)~~ (both done 2026-11-23, see
  "Python export: empirical Bayes and MAP restarts").

#### Relative bindings (2026-11-17): done

- **Team-mates without an order:** `mates_sum(x)`, `mates_mean(x)` and
  `mates_count(x)` (data transforms, `package:hgf` `Expr` registry) over
  the other members of the participant's group at the same time whose x
  is not missing (sum and mean empty when none is; `mates_count` of a
  text column counts non-empty cells, so `mates_count(press)` counts
  presses). `mate(x, k)`'s "k-th other member" is the order of first
  appearance, arbitrary once teams are reshuffled; these are not.
  pyhgf export: `Transforms.mates` (the parity test's reshuffled-teams
  table uses all three).
- **Transforms step by step:** `TransformTable` evaluates the transforms
  at a block of rows at a time (each expression node keeps its column
  across passes, so `lag` finds what it shifts), and `applyTransforms`
  is one pass over every row; evaluating time step after time step gives
  the whole table bit for bit (tested with `lag`/`mate`/`mates_*` nested).
  `DataLayout.reader` reads a row at a time (`LayoutReader`), which
  `subjects` now uses.
- **Simulated together:** `HgfModel.simulateCoupled` steps every subject
  in one batch: predict, draw every response, then a callback fills that
  step's inputs (which may read the responses just drawn), then update.
  `CompiledDocument.simulateTogether(data, rng, x:)` writes each step's
  responses into the response column of the raw data, computes the
  transforms at that step's rows and reads the inputs from them;
  `inputsReadResponses` says when a document needs it (an input reads a
  transform that depends on the response's column, `lag(press)`
  included). It returns the raw data, which `subjects` reads back as the
  simulated subjects bit for bit. One clock: every participant needs as
  many rows. Not with options that reveal inputs (yet). Imitating teams
  agree on ~99 % of steps vs ~14 % for independent players in the test.
- **Builder:** simulated participants play in teams (size; reshuffled
  every N steps or never; a `team` group column is named when needed);
  a model whose inputs read responses is simulated together, and "Save
  simulated data", "Save with outputs" and File → Export use the raw data
  (no derived columns, so the scripts' transforms recompute them). The
  transform inspector has "From team-mates…" (how many / the share
  pressing each option, how many responded).
- **The real data** (`VideoGameParadigm-EEG-bids`, 36 participants so
  far, 6 sessions of 6): presses are events in `beh/*_events.tsv`
  (`trial_type` `press`, `value` left/right/none, onset, duration,
  `round`, `trial`, `team_id`, `phase_id`, `in_valid_window`, LSL time);
  each state holds until the next event. Rounds and team ranks per
  session in `derivatives/rt-data/blocks.csv`; there are
  `CONTROL_REVERSAL_*` events (zones where left/right swap?), input
  lock/unlock and power-ups. Each player has their own event times, so
  `mate()` needs the shared-clock node first (item 7).
- Left: reveals together with coupled simulation, a decaying choice
  trace, hierarchical recovery from the populations.

#### Events onto a shared clock (2026-11-17): done

What the user said about the data: everything is on one shared clock (LSL
on each iPad and the coordinator, a Bela board logging the timing chain
and forwarding it to the EEG amplifiers), so `t_lsl_coord` is the onset.
A press is a state that holds until the next event. Response times are
over 100 ms, so a coarser grid than the 120 Hz frames is fine. Input-lock
periods (after a ball falls) are observed: the game goes on, that team
can't affect it, and they may watch the other team play. Control
reversals swap left and right. `team_id` is the three players who share a
paddle; each sees indicators under the paddle for every team member (one
block per session is blinded: they don't know who is on their team; the
others have coloured physical indicators). Individual rounds are a
condition of their own (solo): no team-mates, nobody else seen.

- **`DocClock`** (`DocData.clock`, JSON `"clock"`, `hgf_fit/document/clock.dart`):
  `onsetColumn`, `step`, an optional `sessionColumn` (a grid per session,
  everyone in it sharing it), `streams` (`ClockStream`: which events,
  `when`, an expression over the event row; what they hold, name →
  expression, text copied as written) and `keep` (drops grid rows, e.g.
  `missing(press) == 0`). The grid's times are whole multiples of the step
  (printed exactly, so `mate` keys match and outputs sit on the LSL
  timeline), from each session's first event to its last; before a
  participant's first event of a stream its columns are empty; events at
  the same time keep file order. The grid's columns: participant, session,
  the document's time column, then the held columns
  (`DocData.columnsOf(header)`, what `checkModel` and the builder see).
  `DataLayout.clocked` puts data on the clock before the transforms; data
  that has the time column and no onset column is on it already
  (simulated data, a saved grid), so `simulateTogether`, "Save simulated
  data" and the exports' embedded data all read back.
- **An empty group cell means no team-mates** (`mate`, `mates_*`; Dart
  and Python), so solo rounds hold an empty team:
  `team = where(condition == 'joint', round * 10 + team_id, 0 / 0)`.
- **Exports:** Dart writes the `DocClock(...)` into its `DataLayout`;
  Python has `CLOCK` and `on_clock(table)` before the transforms. Both
  reproduce hgf.dart's grid, subjects and outputs on a two-session event
  table with presses, a reversal and a lock (`test/clocked_fixture.dart`
  in `document_export_test` and `document_export_python_test`).
- **Builder:** "Events onto a shared clock" in the Data inspector (event
  time column, step, session column, streams with "Events" and "Holds
  (name = expression; …)", keep rows). Turning it on guesses
  `t_lsl_coord`/`onset` and a press stream for a BIDS events table. The
  grid is cached per data and clock; the pipeline's data card shows the
  grid's columns.
- **Real data** (session 1, sub-001…006, presses, reversals, locks of the
  individual and joint phases: 101 644 events): on a 0.1 s grid 353 935
  rows in 1.3 s, team-mate columns in 1.1 s (VM). Solo rows have no
  team-mates (73 415); joint rows have two (280 470, 50 with fewer at round
  edges). Presses are balanced (left 117k, right 116k, none 121k).
- Left: ~~transform caching, a BIDS loader~~ (done, below); a "press seen
  at any time in the step" rule for presses shorter than a step (none now:
  the state at the step's time).

#### Whole sessions: transform caching, a BIDS loader (2026-11-17): done

- **`TransformCache`** (`hgf_fit/document/transforms.dart`), passed as
  `cache:` to `DataLayout.clocked/transform/subjects/withColumns` and
  `CompiledDocument.subjects/transform/withOutputs`. It keeps the last
  grid (per data, by identity, and clock), the last transformed table and
  the last subjects (`memo`, keyed by what the inputs and response read).
  The same transforms again: the cached table. Transforms appended, or
  edited from some point on: only those are computed, on a copy of the
  table with the earlier columns (`TransformTable._extend`). The rows'
  participants, previous rows and team-mates (`_Index`, the costly part
  of `mate`/`mates_*`) are kept while the data and the participant, group
  and time columns are. Bit for bit what `applyTransforms` gives
  (`transform_cache_test`: append, edit last, edit middle, shorten, new
  data, errors). The builder reads loaded data through one cache.
- **`mergeBidsEvents`** (`hgf_fit/document/bids.dart`): the
  per-participant `*_events.tsv` as one long table: `participant_id` (from
  the file's `sub-` entity), `session` (from `ses-`, when there is one),
  the events' columns (union, in order of first appearance), then
  `participants.tsv`'s columns joined on `participant_id`; `include`
  picks participants by their participants.tsv row, `keepRow` picks
  events. `bidsEntity`, `isBidsEvents`.
- **Builder: "Load BIDS…"** (Data inspector): a folder on desktop (every
  `sub-*/beh/*_events.tsv`, else every `sub-*/…/*_events.tsv`; not
  derivatives or sourcedata), the files themselves on the web (no
  folders: participants from the names). A dialog groups participants by
  a participants.tsv column (`group`, `session`, … guessed; the first
  group chosen to start with) and reads only the chosen ones' tables. A
  document without a participant column gets `participant_id`; the
  grouping column is what turning the clock on proposes as its session
  column. Fixed on the way: the Data inspector's column pickers dropped
  the clock (`DocData(...)` instead of `copyWith`).
- **Session 1 of the real data** (`benchmark/bin/bids_session.dart <bids
  root> [group]`, VM, AOT): read and parse 6 tables 1.6 s, merge
  (101 656 press/reversal/lock events) 0.06 s, clock (353 935 rows)
  1.7 s, transforms 1.4 s, subjects (transforms and reading) 1.7 s.
  Through the cache: the same
  again 0 ms, a transform appended 0.39 s, the last one edited 0.35–0.4
  s, the first one edited 0.9 s (team-mates kept); filtering one
  participant (59 000 steps) 11 ms. Most of what is left on an edit is
  copying and reading 354k rows; evaluating only the previewed
  participant would cut it further, but `mate` needs everyone's rows.

**Driving example: the user's 6-person hyperscanning experiment.** A
ball balancing on a beam (an elevator): a participant lifts the left or
the right side (never both), so the ball rises without falling off;
levels with obstacles, and dropping the ball or hitting a fatal obstacle
restarts the current level. Sessions: a visual baseline (video), a motor
baseline (bubble popping, onsets synchronised across iPads), 3 × 5 min
individual trials (learning the game alone), then 3 blocks of 5 × 5 min
team trials, two teams of three, teams reshuffled between blocks (a
tournament). Recorded, all time-synchronised: behaviour, surveys, EEG,
EMG (thumbs) and IMU. What this asks of the builder:
- **120 Hz** game state, no natural trials: resampling / decimation and
  event segmentation (level restarts, trial and block boundaries) are
  pipeline nodes; irregular time steps are already supported.
- The press is a **3-option choice per step** (left, right, nothing).
  "Nothing" is a real choice in teams (maximum upward speed is 1, each of
  three players contributes at most 1/3, so free-riding is possible), less
  so alone. Expect strong stickiness at 120 Hz (step 3).
- **Social inputs** are an open question: players see under the beam
  when their team-mates press, so a participant's model may take
  team-mates' presses as inputs. Bindings must be relative ("team-mate
  1's press"), and team membership changes per block.
- The user's main interest is **EEG**: whether group identity modulates
  synchrony. So trajectory outputs (prediction errors, precisions) per
  time stamp, aligned to the recordings, matter as much as fitted
  parameters. Per participant, per team and group levels are all
  legitimate analyses.

## Upstream issues

Found while porting and optimising. Since 2026-11-16 they are being passed
to the pyhgf maintainer, so expect fixes upstream: after each pyhgf
release, re-run `melos run fixtures`, then tick the fixed ones here and
check whether hgf.dart's workaround (`NetworkFixes`, `ehgfMgfCorrection`,
the dp `observed` skip, ...) can become the default or go. Details, suggested
fixes and runnable repros are in [upstream/README.md](upstream/README.md)
(pyhgf/rshgf scripts in `upstream/pyhgf/`, dart2wasm ones in
`upstream/dart2wasm/`). What hgf.dart does about each is noted there too.

- **pyhgf (JAX, and rshgf where noted)**
  - [x] [P1](upstream/README.md#p1) relaxed eHGF diverges (missing MGF
        terms; JAX and rshgf). Fixed upstream in #480; hgf.dart follows
        (2026-11-18: `ehgfMgfCorrection` removed, the terms are always on).
  - [x] [P2](upstream/README.md#p2) `lambert_w0` NaN for z ≳ 2.7e151 (`f1²`
        overflows). Fixed upstream in #475; hgf.dart follows.
  - [ ] [P3](upstream/README.md#p3) the update-sequence move loop mutates
        the list it iterates, scrambling the deferred steps (hgf.dart
        replays it).
  - [ ] [P4](upstream/README.md#p4) a parent of two ef-state nodes crashes
        the scheduler (`ValueError`).
  - [ ] [P5](upstream/README.md#p5) `add_ef_state` ignores `xis`.
  - [ ] [P6](upstream/README.md#p6) ν = ±∞ on missing observations with HGF
        learning.
  - [ ] [P7](upstream/README.md#p7) stale `update_fn` in the posterior pass:
        a categorical or dp-state node after a continuous one crashes (both
        reproduced 2026-11-06).
  - [ ] [P8](upstream/README.md#p8) JAX and rshgf order independent
        predictions differently (cosmetic).
  - [ ] [P9](upstream/README.md#p9) licence: MIT vs GPL-3.0.
  - [ ] [P10](upstream/README.md#p10) `categorical-state` with `n_nodes > 1`
        builds a broken graph.
  - [ ] [P11](upstream/README.md#p11) `binary_parameters` ignored; docstring
        says `3n + 2` nodes (it's `2n + 2`).
  - [ ] [P12](upstream/README.md#p12) categorical α = ±∞ on missing
        observations, and the surprise scores the empty cells. Fixed in
        hgf.dart (`NetworkFixes.categoricalMissing`, on by default,
        2026-11-18).
  - [x] [P13](upstream/README.md#p13) `dirichlet_kullback_leibler` NaN once
        Σα > 171 (Γ overflows). Fixed upstream in #475.
  - [ ] [P14](upstream/README.md#p14) dp-state ignores `observed`: missing
        samples are clustered, a NaN one opens a NaN cluster. Fix ready
        (`gen_fixtures.py`); hgf.dart skips them.
  - [ ] [P15](upstream/README.md#p15) dp-state results depend on JAX's PRNG
        mode and precision; pyhgf's tests pin the legacy mode and expect
        float32 values. Proposals are redrawn every trial from the same key.
  - [ ] [P16](upstream/README.md#p16) dp-state `batch_size` ≠ number of
        clusters fails inside the scan (also with the default 10).
  - [ ] [P17](upstream/README.md#p17) the unbounded volatility update (the
        default) runs away on 3-level binary HGFs: μ₂ only ratchets up until
        μ₁ explodes (JAX and rshgf; found with the playground, 2026-11-06).
  - [x] [P18](upstream/README.md#p18) `DeepNetwork`'s volatility levels run
        away (all three updates, frozen weights too), then NaN (2026-11-09).
        Fixed upstream in #481 (dropped the second-order term outright);
        `DeepFixes.curvatureFloor` removed (2026-11-29).
  - [ ] [P20](upstream/README.md#p20) dp-state defines no surprise, so dp
        networks can't be fitted (suggestion: the CRP predictive with the
        base measure for new clusters; 2026-11-10).
  - [ ] [P21](upstream/README.md#p21) the noise prediction error (#477)
        counts a bias parent's placeholder precision as (t α)² of variance
        (JAX and rshgf; 2026-11-12). hgf.dart fixes it by default
        (`NetworkFixes`).
- **rshgf**
  - [ ] [R1](upstream/README.md#r1) ef-state ignores `observed`; univariate
        fixed rate only.
  - [ ] [R2](upstream/README.md#r2) hot-path costs (string compares,
        per-call `Vec`s, clones when recording).
  - [ ] [R3](upstream/README.md#r3) GELU uses a 1.5e-7 `erfc` approximation.
  - [ ] [R4](upstream/README.md#r4) `DeepNetwork.batch_update` kernel: stale
        g″ weighting, ignores `predict_precision` (fix verified).
  - [ ] [R5](upstream/README.md#r5) `DeepNetwork(predict_precision=False)`
        panics.
- **dart2wasm**
  - [ ] [D1](upstream/README.md#d1) a typed-data view anywhere slows reads
        of non-view lists held in fields (~10%).
  - [ ] [D2](upstream/README.md#d2) `1 / 6` with int literals isn't folded.
  - [ ] [D3](upstream/README.md#d3) top-level `final` tables are null-checked
        at every use, with the initialiser inlined there.
  - [ ] [D4](upstream/README.md#d4) SIMD types emulated (10–15× slower).
  - [ ] [D5](upstream/README.md#d5) exp/log are JS imports.
  - [ ] [D6](upstream/README.md#d6) no way to drop `array.get` bounds checks.
  - [ ] [D7](upstream/README.md#d7) `Expando<int>` loses its values when it
        is the program's only Expando.

## Questions answered by the user

- Julia comparison: the new Julia HGF, once usable. Which scenarios and which
  version?
  - I think the Julia version can be tested against the current, latest:
    https://github.com/ComputationalPsychiatry/HierarchicalGaussianFiltering.jl
    juliaup is installed with the latest julia in:
    /home/zeyus/.juliaup/bin
- Which response models matter most for phase 6 (binary softmax, Gaussian,
  custom)?
  - I think Guassian is the most important, then binary softmax, then custom.
    everything should be implemented, but Gaussian is the most interesting.
- The playground's audience (students, workshops, experiment demos):
  this affects phase 5 scope.
  - All of the above, maybe a useful teaching tool in general for people to
    learn about the HGF and applications.
    I think it also serves as documentation for the engine.
- Repository and publishing: GitHub org (NexusDynamic?), and pub.dev name
  `hgf`.
  - GitHub org will likely be the one from the core team. Pub.dev likely hgf.
    Both are undecided yet, but the group's org is:
    https://github.com/ComputationalPsychiatry

## Starting a new session

Phase W is done apart from the optional SIMD variant and W5 (both AOT
only). Phase 4's node kinds are all done: ef-state (2026-11-05),
categorical-state and dp-state (2026-11-06). Left in Phase 4: per-child
coupling functions (only if needed), `sample` for the vector kinds, and
a surprise for dp-state (`BatchNetwork` runs every node kind since
2026-11-10). Phase 5's first version is
done (2026-11-06): `packages/hgf_widgets` and `apps/hgf_playground`, with
views and presets for every node kind; see its open items. CI runs on
every push, and the playground deploys to
https://zeyus-research.github.io/hgf.dart/ from `main`. Phase 6 has
started: `packages/hgf_fit` does MAP estimation, the Laplace
approximation, NUTS, exact gradients and hierarchical models
(2026-11-06), and runs them on worker pools (`FitWorkers`: isolates, and
Web Workers on the web, 2026-11-06). The playground has a fitting view on
those workers (2026-11-07), and fits categorical networks since
2026-11-10. See Phase 6's open items. Phase 7's GPU probe is
done and a go (2026-11-07, `packages/hgf_gpu`); its follow-ups (HGF neural
networks, GPU tangents and a GPU transport for hgf_fit) are listed there.
The HGF neural networks have a CPU baseline (`packages/hgf_deep`,
2026-11-09, parity with JAX f64) and run batched on the GPU
(`GpuDeepNetwork`, 2026-11-10), and the sequential `fit` runs on the GPU
for ensembles (`GpuDeepEnsemble`, 2026-11-10). The sequential kernel keeps
its state in workgroup memory where that pays (2026-11-10); open there:
tile sizes for small batches, and a browser benchmark. hgf_deep saves and
loads networks and reads CSV datasets (`example/workflow.dart`). Phase 8:
the parameter recovery view, the fit host isolate (desktop), categorical
fitting, the web's fit host worker and WebGPU queue polling (Firefox:
100 ms → 0.25 ms per round trip), dp fitting (a dp-state surprise),
column mapping on import and CSV exports are done (2026-11-10), and so is
choice tasks (`SoftmaxReadout`, `simulateChoices`, `IowaGamblingTask`,
CPU and GPU; the playground's IGT and two-armed bandit presets). Export to
code is done (2026-11-11: Dart and pyhgf/PyMC scripts from the playground
or `dart run hgf_fit:export`). 2026-11-12: hgf_deep has the rest of
pyhgf's learning (weight beliefs, sample weights, `update_input_layer`),
reverse mode is wired into `GpuFitter` and runs on the CPU too (with exact
Hessians), and the benchmarks ran on an Apple M3 Pro; pyhgf #477 (noise
parents of continuous input nodes) is ported, with fixtures at pyhgf
`1e6e98d7` and the P21 fix (`NetworkFixes`); hgf_deep has continuous
layers (2026-11-12). pyhgf v0.3.3 (#478, Δt scaling on continuous state
nodes) is ported (2026-11-13). The playground switches between relaxed
and mean-field updates (2026-11-16; its eHGF MGF switch went with P1's
upstream fix, 2026-11-18). Phase 9, the model
builder, started 2026-11-16 (LSL / real-time sources shelved until
after it): the model document and expressions (couplings, readouts and
data transforms) are done (2026-11-16), and the choice follow-ups
(stickiness, lapse, option bias; 2026-11-17) and the builder's first
two slices, the HGF graph canvas and the pipeline around it (data,
transforms, response, outputs; 2026-11-17), and the first part of slice 3
(free parameters, the group level, fitting every participant from the
builder; 2026-11-17), and the exports of every participant and the group
level, Dart and pyhgf/PyMC, and relative bindings with team-mates
simulated together, and events onto a shared clock, a BIDS loader and
transform caching for whole sessions (2026-11-17), deep networks in the
builder beside or instead of the HGF network, with Dart and pyhgf exports,
the data-pipeline steps, and deep networks trained in the builder with their
predictions wired into the HGF inputs (2026-11-17), and continuous levels'
wiring and couplings in the builder (2026-11-19), and zoom and pan on the
plots' time axis (2026-11-19); next Julia export (after
upstream settles). 2026-11-18: P1 is fixed
upstream (#480) and ported (`ehgfMgfCorrection` removed; fixtures at
`4db3b093`); hgf_deep's weight-belief rule, `updateInputLayer` and sample
weights run on the GPU; the macOS build hook makes `dart test` and
`flutter test` work with the bundled wgpu-native; a CI job runs the
WebGPU suite on SwiftShader. ef-state runs on the GPU (2026-11-18: vector
slots and multi-column inputs in the trial IR; ν from the update's gain),
and so does categorical-state (2026-11-18, with P12 fixed in hgf.dart:
`NetworkFixes.categoricalMissing`); the playground has an HGF-learning
ef preset that can be fitted. 2026-11-19: dp-state runs on the GPU too
(one cooperative workgroup per element sharing the candidate search), so
every node kind has a kernel and the playground's dp fits run there.
Phase 7b's open items: sampler ensembles on worker isolates, tuning, and
hardware coverage. 2026-11-23: both GPU CI jobs block; `SoftmaxReadout` has a decaying
choice kernel (carried response state, CPU/IR/GPU/exports/builder); the
Python export fits pooled groups under MAP by empirical Bayes and restarts
MAP from prior draws.

```sh
cd hgf.dart
melos bootstrap
melos run test && melos run test:parity           # should be all green
melos run test:wasm-release                       # parity at dart2wasm -O4
melos run bench:playground                        # playground frame times (Wasm)
melos run bench:fit                               # MAP fitting vs pyhgf + JAX
melos run bench:nuts                              # NUTS vs PyMC and NumPyro (~8 min)
melos run bench:hier                              # hierarchical NUTS vs NumPyro, PyMC (~4 min)
melos run bench:parallel                          # FitWorkers speed-ups (~15 min)
melos run test:web-workers                        # FitWorkers on Web Workers (Chrome)
melos run bench:web-parallel                      # ... and their speed-ups (~10 min)
melos run bench:playground-fit                    # the playground's fits (~3 min)
melos run fixtures:deep && melos run bench:deep   # hgf_deep: fixtures, speed vs pyhgf
melos run test:gpu && melos run bench:gpu-deep    # GPU kernels incl. GpuDeepNetwork
melos run test:gpu-firefox                        # the same in Firefox (WebGPU on the real GPU)
melos run test:export-python                      # exported Python run by pyhgf (needs tool/parity/.venv)
melos run bench:gpu-ensemble                      # GpuDeepEnsemble (sequential fit)
(cd apps/hgf_playground && flutter run -d chrome --wasm)   # try it
dart compile exe packages/hgf/benchmark/bin/profile_modes.dart -o /tmp/pm && \
  (cd packages/hgf && /tmp/pm)                    # ns/trial baseline per mode
```

Re-read this file and `docs/FEASIBILITY.md`, then pick the next unchecked
item. After pulling pyhgf, run `melos run fixtures` first.
