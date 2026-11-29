## Unreleased

- Parity with pyhgf `cd7e176d` (fixtures regenerated):
  - #481 (P18, reported from here): the value posterior of volatile layers
    is first-order in the coupling function, with no `−g″·msg` term.
    `DeepFixes.curvatureFloor` is removed: upstream now does what it did,
    and more. A `curvature_floor` key in saved networks or documents is
    ignored. The `floor_*` fixtures are now plain `p18_*` ones.
  - #484: no MGF term `1/(2π̂_vol)` (volatile layers) or `κ²/(2π̂)`
    (continuous layers) in the predicted volatility or in the eHGF and
    unbounded reconstructions.
  - #483: per-edge relaxed factors. A parent's posterior and the input
    error message integrate each child's other parents over their predicted
    beliefs. This applies to volatile children with feedforward uncertainty
    and predicted precisions, and to every continuous layer.
  - #486's opt-in `coupling_moments="exact"` is not ported yet.

## 0.1.0

- `checkLearningRequest` (and `sweepsReachTop`) are public, so hgf_gpu
  checks learning calls as `DeepNetwork` does.
- Continuous layers follow pyhgf #480: under relaxed updates the eHGF
  precision update re-predicts each volatility child with the MGF term
  `Σ κ²/(2π̂)` of its parents. Fixtures regenerated at pyhgf `4db3b093`.
- Continuous layers follow pyhgf #478: the observation layer's drift and
  noise prediction error take no Δt, and a state layer's value messages
  to its parent take t·W. The 28 `continuous_*` fixtures regenerated at
  pyhgf `d9958ece`. `input_layer_feedforward_tonic` is checked at rel
  1e-8: its synaptic fit runs away (P18/P19), growing a last-ulp JAX
  difference to 4.4e-9 by 1e192.
- Continuous layers (pyhgf's continuous `DeepNetwork`, `input_data`):
  `LayerKind.continuous`, `addLayer(valueChildren:, volatilityChildren:,
  valueCoupling:, volatilityCoupling:, volatilityFullyConnected:,
  tonicDrift:, autoconnectionStrength:)`, `DeepNetwork.inputData`,
  `volatilityWeights`, `isContinuous`, `ContinuousTopology`. Standard,
  eHGF and unbounded updates, mean-field, noise parents of the
  observation layer (pyhgf #477). Saved by `toJson`. 28 new pyhgf
  fixtures within 1e-9, and checked against hgf's `Network`.
  `addLayer(addConstantInput:)` and `tonicVolatilityVol:` are now
  nullable (`null` keeps the previous defaults).

- The rest of pyhgf's learning: `LearningKind.synapticUncertainty`
  (weight beliefs; `SynapticUncertainty` settings, `installWeightBelief`,
  `weightPrecisionDeltas`, saved by `toJson` and `snapshot`),
  `batchUpdate(sampleWeight:)`, `DeepNetwork(updateInputLayer:)` and
  `checkGradientHealth` (`GradientHealth`). 16 new pyhgf fixtures, all
  within 1e-9.

- `DeepNetwork.toJson` / `DeepNetwork.fromJson`: save a network (settings,
  layers, weights, per-node parameters, current beliefs) and load it back
  bit for bit; custom couplings by name.
- `Dataset.fromCsv` (and `CsvData`): datasets from CSV text, with feature
  and target columns by name, text class labels (`classNames`),
  regression with one or more targets, rows with missing values dropped.
  `Dataset.featureNames`.
- `minibatches`: an epoch of shuffled minibatches for `batchUpdate`.
- `Standardiser(mean, sd)`, `toJson` / `fromJson`, to save the input
  scaling with a model.
- `example/workflow.dart` (+ `example/data/wine.csv`, UCI wine, CC BY 4.0):
  load, split, standardise, train with early stopping (`fit` or
  minibatches), evaluate, save and reload. README: "Getting started with
  your own data".
- `Layer` (a built layer, from `DeepNetwork.debugLayers`) is exported, for
  `hgf_gpu`'s `GpuDeepNetwork`.

- Batched products (`batchUpdate`, `predict`) run on `Float64x2` lanes on
  native targets: ~2.8× faster GEMM kernel, bit-identical to the scalar
  kernel, which Wasm and JS builds keep (`Float64x2` is emulated there).
- `batchUpdate`'s weight gradient runs through the same tiled product
  (bit-identical): with the above, `batchUpdate` 1.3–1.6× faster.
- Fixed: `weightInitialisation(seed:)` gave different weights in every run
  (it seeded through `Object.hash`, which is randomised per process).
- First version: a port of pyhgf's vectorised `DeepNetwork` (2026-11-09).
  - Layers of volatile, binary and categorical (output only) nodes, dense or
    one-to-one weights with an optional bias column, per-layer coupling
    functions (`CouplingFn` from hgf, or `CustomCoupling`).
  - Standard, eHGF and unbounded volatility updates; relaxed or mean-field;
    `feedforwardUncertainty`, `carryPrecision`, `predictPrecision`,
    `tonicVolatility`, initial-belief overrides.
  - `fit` (sequential, pyhgf's scan), `batchUpdate` (pyhgf's batch step,
    returning the input-layer errors), `predict`, recorded trajectories.
  - `Sgd` and `Adam` with optax's arithmetic; Xavier, He, orthogonal and
    sparse weight initialisation.
  - Float64; matches pyhgf's JAX backend under `jax_enable_x64` to 1e-9 on
    26 fixtures (`tool/parity/gen_deep_fixtures.py`), NaN included.
