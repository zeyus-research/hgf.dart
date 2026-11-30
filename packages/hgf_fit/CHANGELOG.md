## Unreleased

- **Readout covariates.** `ExprReadout` reads per-trial data next to
  beliefs and parameters (`covariates:`; `ResponseModel.covariates`).
  Subjects carry them in `Subject.covariates` (`nTime x nCovariates`,
  row-major), and the `…After` methods take the trial's row (`covariates`,
  `covariatesAt`). They are wired through the batched objective (forward
  and reverse mode, `IrReverse` registers), `simulate`, `simulateChoices`,
  `simulateCoupled`, the GPU fit kernel (`TrialSource.covariate`; the
  subject table gains a sixth word), the model documents (`DataLayout.
  covariateColumns`, read from the columns the readout names; `toCsv`
  writes them back), the Web Worker transport, and the Dart and Python
  exports (`ExportData.covariates` / `covariateNames`, `exportCovariates`).
  `HgfKernel` (`GpuBatch`) and the reverse-mode spike `GradKernel` refuse
  them for now. On a trial without a response a covariate is not read, so
  it may be missing (NaN) there, in reverse-mode gradients too. When
  simulating, a NaN covariate gives a NaN (missed) response.
  `ExportData` checks its covariates: names with the values, whole rows,
  the response's names in its order (`ExportSpec`), and no clash with
  another column's name.
- Python export: a missed (NaN) response no longer makes the gradients of
  `ExprReadout` and `GaussianReadout` NaN. The value was masked, but
  `jnp.where` passed `0 x NaN` back, so PyMC's MAP failed on any data with
  a missed response. Found with the covariate document test.

## 0.1.1

- The trial IR (GPU and CPU kernels) follows pyhgf #484 (no MGF terms in
  the relaxed prediction or the eHGF re-prediction) and #483 (per-edge
  relaxed factors π̄_{a|b} for children with several value parents).
- Deep documents and the generated code drop `DeepFixes.curvatureFloor`
  (pyhgf #481); a `curvature_floor` key is ignored.
- Choice kernels
- Response models carry state from trial to trial. On the GPU, traces are
  carried similar to the network state, meaning that gradients work without
  a special case.
- Python export: Grouped MAP runs the same method instead of NUTS.

## 0.1.0

- Continuous deep networks' wiring: `DocDeep.valueChildOf`,
  `volatilityChildOf` and `parentOf` resolve hgf_deep's default children;
  `withChildren` writes a level's wiring (no indices for the default);
  `insertLevel` and `removeLevel` keep every relation while indices shift.
  `DocLayer.copyWith` edits the continuous-only fields (it dropped them).
- dp-state nodes in the trial IR, for the GPU kernels (no tangents or SSA
  form, so `IrReverse` and gradients refuse them): the clusters' means and
  sigmas, the assignment compared in log space, and the surprise under
  the predictive mixture. The candidate search is a cooperative WGSL
  function (`dpPrelude`, one workgroup of `dpThreads` per element;
  `kernelEntry` writes either kind of entry point, `dpProposalTable` the
  proposals in f32). A cluster carries its mean and variance, updated as
  `v ← (1 − r)(v + r δ²)`, where the CPU subtracts `E x²` and `m²` (20×
  more accurate in f32). `TrialCompiler.dpRuns`, `dpNodes`,
  `dpClusters`; `GpuResponse.dpSurprise` (`irResponseOf` maps
  `DpSurprise`); `varOf` and `vectorSlot` address a dp node's α, sensory
  precision, counts and clusters, and `FitKernel` parameters may target
  any of them.
- categorical-state nodes in the trial IR (so in `IrReverse` and the GPU
  kernels): the indicators to the binary nodes, and with
  `TrialCompiler.vectorState` α, the probabilities, the KL divergence
  (`lgamma`, `digamma` and `expm1` in the WGSL prelude) and the surprise.
  α's Δ comes from the gain of the binary node's parent, as ν's does for
  ef-state. New IR responses `GpuResponse.categoricalSurprise` and
  `GpuCategoricalSoftmax` (`irResponseOf` maps `CategoricalSurprise` and
  `CategoricalSoftmaxReadout` to them). `TrialCompiler.efState` is now
  `vectorState`, `efScaleNodes` `gainNodes`; `vectorSlot`,
  `vectorLength` and `fieldSlot` address the vector slots. Two categorical
  models in the shared fit cases (a softmax over 3 categories with missed
  responses; the categorical surprise over 4 with missing observations and
  time steps, mean-field eHGF).
- The Dart export writes `NetworkFixes(..., categoricalMissing: ...)`;
  the pyhgf export warns when a categorical input runs with P12's fix.
- ef-state nodes in the trial IR (so in `IrReverse` and the GPU
  kernels): the sufficient statistics to the tracking parents, ν and ξ
  (`TrialCompiler.efState`: off in the likelihood kernels, which never
  read them). Inputs span `Network.nInputColumns` columns:
  `TrialSource.input` takes a column, `TrialSource.observed` an input
  node. Two ef-state models in the shared fit cases (a bivariate HGF-1
  with missing observations and time steps; a continuous input beside an
  ef-state one).
- The trial IR follows pyhgf #478 (input drift and noise prediction error
  without Δt, t·α on value messages from state children), so `IrReverse`
  and the GPU kernels match `Network` with `timeSteps`. The Python
  export's P21 warning says α².
- The trial IR (GPU kernels, `IrReverse`) has pyhgf #477's noise parents
  and `NetworkFixes`; the export plan carries `fixes`, the Dart export
  writes them when not the default, and the Python export warns where
  P21's fix makes pyhgf differ. Noise-parent models in the shared fit
  cases (reverse = forward, exact Hessians).
- Reverse-mode gradients on the CPU: `HgfModel(gradientMode:)` (`auto` by
  default: reverse above `reverseAbove` = 16 parameters, where it costs a
  flat 8–12 likelihoods against forward mode's `1 + 0.6·k`).
  `package:hgf_fit/ir.dart` now holds the trial IR (moved from hgf_gpu)
  and `IrReverse`, which evaluates it and its adjoints in f64 on every
  platform. `HgfModel.exactHessians` (forward-over-reverse) and
  `laplace(exactHessian: true)`. `Prior.d2LogDensity`,
  `Transform.d2ToConstrained`, `Transform.d2LogAbsJacobian`. The codec
  carries the gradient mode.

- Export to code (`package:hgf_fit/codegen.dart`, `dart run
  hgf_fit:export`): a network or a model, with its data and fit settings,
  as a runnable Dart script (`DartExport`) or Python script on pyhgf and
  PyMC (`PythonExport`). `NetworkPlan` recovers the builder calls from a
  `Network.toJson()` snapshot and checks they rebuild it exactly.

- Choice tasks. `SoftmaxReadout`: choices among options valued at
  weighted sums of beliefs (`pₖ ∝ exp(β vₖ)`; one node per option with
  `SoftmaxReadout.nodes`, or e.g. `W − L` for pyhgf's two-armed bandit),
  with exact gradients, sampling and `FitCodec` support.
  `HgfModel.simulateChoices(…, reveals:)` simulates the closed loop where
  the choice decides which inputs are observed, and returns fit-ready
  subjects. `IowaGamblingTask`: the decks' payoff schedule, a network and
  readout, and `data(choices, payoffs)` for recorded data
  (`example/iowa_gambling_task.dart`, `test/choice_task_test.dart`).
- `DpSurprise` is serialisable (`ObservationSurprise(DpSurprise())`), so dp
  networks can be fitted (α, sensory precision); without exact gradients,
  use `NelderMead` for MAP (`test/dp_fit_test.dart`).
- `FitCodec.encodeTarget` / `decodeTarget` are public (a parameter's
  target as JSON on its own).
- `Lbfgs` and `NelderMead` run as explicit state machines instead of
  `sync*` bodies, with bit-identical iterates. On the JIT VM (`dart run`,
  `dart test`, Flutter debug) every live `sync*` run compiled its own
  on-stack-replacement copy of the loop once the function got hot,
  10–25 ms each: `fitMap` on 200 subjects took 4.2 s instead of 0.14 s.
  AOT, dart2wasm and dart2js were unaffected.
- Categorical models: `CategoricalSoftmaxReadout` (choices among a
  categorical node's categories, `pₖ ∝ μ̂ₖ^β`, with exact gradients and
  sampling) and `ObservationSurprise(CategoricalSurprise())`; both in
  `FitCodec`.
- `Subject.inputs` has `network.nInputColumns` columns per trial (one-hot
  rows for categorical inputs); `observed` one flag per trial and input.

- `FitWorkers.defaultCount`: the logical processors `spawn` uses by
  default (`Platform.numberOfProcessors` / `navigator.hardwareConcurrency`).

- `NutsEnsemble`: the NUTS drivers now advance all chains as a state
  machine over flat per-chain buffers (Stan's tree recursion as an
  explicit stack) instead of one `sync*` generator per chain. The draws
  are bit-identical to `Nuts.chain`'s; the driver's own cost per chain and
  leapfrog step drops from 1.7–5.8 µs (400–8000 chains) to 0.7–0.9 µs and
  no longer grows with the number of chains. GPU NUTS on 2000 agents
  (8000 chains) goes from 139 s to 30 s.
- `BatchedObjective.evaluateGradientPasses`: points and gradients in flat
  arrays (one pass over the points themselves with exact gradients).
- `PassRunner`: the fitting functions' extension methods (`fitMap`,
  `laplace`, `sampleNuts`, `sampleHierarchical`, `fitEmpiricalBayes`) are
  now on this interface, which `FitWorkers` implements, so other
  evaluators (`hgf_gpu`'s `GpuFitter`) run them too.
  `FitWorkers.evaluatePass` answers a single pass.
- `Pass.precise` marks passes that need f64 (finite-difference gradients,
  Hessians, `fitMap`'s reported values); lower-precision runners answer
  them on the CPU.
- `HgfModel.completeNegLogPosterior`: the prior and Jacobian terms (and
  their gradient) from likelihoods computed elsewhere.
- `benchmark/bin/nuts_overhead.dart`: the NUTS driver's own cost per chain
  and step.
- For apps: `FitWorkers.cancel()` (running jobs fail with `FitCancelled`
  before their next pass), `FitWorkers.yieldInterval` (a pool without
  workers gives way to the event loop that often, so a UI keeps drawing),
  and `SamplingProgress` for `sampleNuts` (transitions done / total;
  `ChainOutput.iterations` counts each chain's).
- `FitWorkers` on the web: Web Workers running a separately compiled worker
  (`package:hgf_fit/fit_worker.dart`, `runFitWorker()`), compiled with
  `dart compile js` or `wasm`; `FitWorkers.spawn(script:
  FitWorkerScript.wasm('fit_worker.wasm'))`. Results are bit-identical to
  the main thread when the worker is compiled like the page. The pool,
  its slicing and streams are shared with the isolate version (now one
  `FitWorkers` class over a transport).
- `FitCodec`: models as JSON (`encodeModel`/`decodeModel`, parameters,
  priors, transforms, response models), with decoders for custom types.
  The built-in priors, transforms and response models have `toJson()`;
  custom ones override it. A decoded model evaluates bit for bit like the
  original.
- Errors raised in a worker now arrive as an error carrying the worker's
  message and stack trace (no longer `RemoteError`, which the web lacks).
- Isolate-parallel fitting: `FitWorkers` is a pool of worker isolates
  (`FitWorkers.spawn()`, one per processor by default), and
  `workers.fitMap`, `.laplace`, `.sampleNuts`, `.sampleHierarchical`,
  `.fitEmpiricalBayes` and `.evaluate` give the same results as the
  synchronous functions, bit for bit. Each batched pass is split into
  slices across the workers, and drivers with independent tasks run them as
  concurrent streams, so the slowest chain doesn't set every pass's barrier.
  On the web the pool has no workers and runs inline.
- The drivers are now `Program`s: `sync*` generators yielding `Pass`es
  (one `HgfModel.negLogPosterior` call each) and `Concurrent` streams,
  answered by `runInline` or a `FitWorkers` pool, and public so that custom
  drivers can run on the pool too. `BatchedObjective.evaluatePasses` /
  `hessianPasses`, `HierarchicalObjective.evaluatePasses` and
  `minimizeAllPasses` are the program forms of the existing methods.

- Hierarchical models: `HierarchicalModel` over a subject-level `HgfModel`,
  with pooled parameters (each subject's value, on the parameter's
  unconstrained scale, drawn from a `Population` `N(μ, σ²)` with hyperpriors
  on `μ` and `σ`), shared parameters (one value for all subjects) and
  independent ones; centred or non-centred (default). `sampleHierarchical`
  samples the joint posterior by NUTS, all subjects of all chains in one
  batched pass per leapfrog step, with exact gradients; `HierarchicalFit`
  gives summaries by group or subject and ArviZ JSON with a `subject`
  dimension. `fitEmpiricalBayes`: type-II maximum likelihood of the
  populations by Laplace-EM, with shrunken subject estimates and the
  evidence.
- `HgfModel.withPriors` (a copy with some priors replaced, sharing the
  compiled network and batches), `negLogPosterior(includePrior:)` and
  `BatchedObjective(includePrior:)`, and `minimizeAll` (the lock-step
  optimiser driver behind `fitMap`).

- Exact gradients: `HgfModel.negLogPosterior(gradient:)` differentiates the
  negative log posterior with forward-mode tangents through the filter
  (`BatchNetwork.tangents`, one direction per parameter), the priors
  (`Prior.dLogDensity`) and the transforms (`Transform.dToConstrained`,
  `dLogAbsJacobian`). `HgfModel.hasExactGradients` says whether the model
  allows it (the response model reports partials and every parameter
  target carries tangents). `Gradients` (`exact`, `central`, `forward`,
  replacing `Differences`) picks the method for `BatchedObjective`,
  `fitMap` and `sampleNuts`; exact is the default where available.
- `ResponseModel.surprisePartials` / `supportsGradients` and
  `ResponsePartials` (`add` for beliefs, `addParameter` for the model's own
  parameters); implemented by `GaussianReadout`, `BinarySoftmaxReadout`
  and `ObservationSurprise`, and by `ResponseModel.fn(surprisePartials:)`.

- First version: `HgfModel`, `Subject`, `Parameter` (node fields, couplings,
  response parameters), priors (`Normal`, `TruncatedNormal`, `Uniform`,
  `HalfNormal`, `LogNormal`, `GammaPrior`, `Flat`) with matching transforms,
  response models (`GaussianReadout`, `BinarySoftmaxReadout`,
  `ObservationSurprise`, `ResponseModel.fn`), batched objectives with
  finite-difference gradients (`BatchedObjective`), `Lbfgs` and `NelderMead`,
  and `fitMap`, which fits every subject in lock step.
- `laplace`: Laplace approximation around MAP estimates (Hessian by finite
  differences in one batched pass, `BatchedObjective.hessians`), with
  covariance, standard errors, intervals and log evidence. `normalQuantile`.
- `sampleNuts`: posterior draws by the No-U-Turn Sampler (Stan's algorithm:
  multinomial trajectories, generalised no-U-turn criterion, dual-averaging
  step size, windowed unit/diagonal/dense metric adaptation), every chain of
  every subject advanced in lock step with one batched pass per leapfrog
  step. `PosteriorDraws` with summaries, rank-normalised split R̂, bulk and
  tail ESS, MCSE and E-BFMI (the same estimators as ArviZ), CSV export in
  Stan's column layout, and `NutsFit.toJson()` for ArviZ's `from_dict`.
  `sampleFunction` runs the sampler on any log density.
