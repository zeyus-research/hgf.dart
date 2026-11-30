import 'dart:math' as math;
import 'dart:typed_data';

import 'package:hgf/hgf.dart';

import 'ir/eval.dart';
import 'ir/response.dart';
import 'ir/trial.dart';
import 'parameter.dart';
import 'prior.dart';
import 'response_model.dart';

/// One subject's data: the observations the network filters and, for
/// response models that score behaviour, the subject's responses.
final class Subject {
  /// [inputs] is laid out as for `Network.inputData` (row-major
  /// `nTime x nInputColumns`: one column per input node, `dimension` for an
  /// ef-state input and one per category for a categorical one);
  /// [observed] has one flag per trial and input node (`0` marks a missing
  /// observation; the shape of [inputs] when every input is scalar);
  /// [timeSteps] has one entry per trial; [responses] has at least one per
  /// trial (NaN marks a missed response); [covariates] holds the values the
  /// response model reads from the data on each trial
  /// ([ResponseModel.covariates]), row-major `nTime x nCovariates`.
  Subject({
    required this.inputs,
    this.responses,
    this.observed,
    this.timeSteps,
    this.covariates,
    this.id,
  });

  final Float64List inputs;
  final Float64List? responses;
  final Float64List? observed;
  final Float64List? timeSteps;
  final Float64List? covariates;

  /// A label for reports.
  final Object? id;

  @override
  String toString() => 'Subject(${id ?? '#$hashCode'})';
}

/// A generative model to fit: a [network] (the perceptual model, compiled
/// once and copied into batches), a [response] model, and the free
/// [parameters] estimated per subject.
///
/// The objective for a subject with parameters `x` is the negative log
/// posterior `−log p(responses | x) − Σ log prior(xᵢ)`. Batched evaluation
/// ([negLogPosterior]) runs many (subject, parameter) pairs through one
/// `BatchNetwork` pass; the optimisers in `fitMap` use it to fit every
/// subject at once. Gradients are exact where the model allows it
/// ([hasExactGradients]: forward-mode tangents through the filter, one
/// direction per parameter), finite differences in the same pass otherwise.
final class HgfModel {
  HgfModel({
    required Network network,
    required this.response,
    required List<Parameter> parameters,
    this.blockSize = 256,
    this.gradientMode = GradientMode.auto,
    this.reverseAbove = defaultReverseAbove,
  }) : _reverseState = _ReverseState(),
       network = network..build(),
       parameters = List.unmodifiable(parameters),
       _batches = {},
       _responseNames = response.parameters.keys.toList(growable: false),
       _responseDefaults = Float64List.fromList(
         response.parameters.values.toList(),
       ) {
    final names = <String>{};
    for (final p in parameters) {
      if (!names.add(p.name)) {
        throw ArgumentError('Duplicate parameter name "${p.name}"');
      }
      for (final t in p.targets) {
        switch (t) {
          case NodeTarget(:final node):
            _checkNode(node);
          case ValueCouplingTarget(:final parent, :final child):
            _checkNode(parent);
            _checkNode(child);
            if (!network.valueChildrenOf(parent).contains(child)) {
              throw ArgumentError('$child is not a value child of $parent');
            }
          case VolatilityCouplingTarget(:final parent, :final child):
            _checkNode(parent);
            _checkNode(child);
            if (!network.volatilityChildrenOf(parent).contains(child)) {
              throw ArgumentError(
                '$child is not a volatility child of $parent',
              );
            }
          case ResponseTarget(:final name):
            if (!_responseNames.contains(name)) {
              throw ArgumentError(
                '${response.runtimeType} has no parameter "$name" '
                '(it has ${_responseNames.join(', ')})',
              );
            }
        }
      }
    }
    response.prepare(network);
    // Fail early on node kinds the batched engine doesn't support.
    BatchNetwork(network, 1);
  }

  HgfModel._withParameters(HgfModel base, this.parameters)
    : network = base.network,
      response = base.response,
      blockSize = base.blockSize,
      gradientMode = base.gradientMode,
      reverseAbove = base.reverseAbove,
      _reverseState = base._reverseState,
      _responseNames = base._responseNames,
      _responseDefaults = base._responseDefaults,
      _batches = base._batches;

  /// This model with the priors of the parameters named in [priors]
  /// replaced (transforms and starting values kept). The copy shares the
  /// compiled network and its batches, so it is cheap to make: for prior
  /// sensitivity checks, or empirical Bayes, which refits with updated
  /// group-level priors.
  HgfModel withPriors(Map<String, Prior> priors) {
    for (final n in priors.keys) {
      if (!names.contains(n)) {
        throw ArgumentError('The model has no parameter "$n"');
      }
    }
    return HgfModel._withParameters(this, [
      for (final p in parameters)
        switch (priors[p.name]) {
          null => p,
          final prior => Parameter(
            p.name,
            targets: p.targets,
            prior: prior,
            transform: p.transform,
            initial: p.initial != null && prior.contains(p.initial!)
                ? p.initial
                : null,
          ),
        },
    ]);
  }

  /// The perceptual model.
  final Network network;

  /// How responses arise from beliefs.
  final ResponseModel response;

  /// The free parameters, in the order of parameter vectors.
  final List<Parameter> parameters;

  /// `BatchNetwork.blockSize` for the batches.
  final int blockSize;

  /// How [negLogPosterior] computes exact gradients: forward-mode tangents
  /// through `BatchNetwork` (cost about `1 + 0.6·dimension` likelihoods),
  /// reverse mode ([IrReverse]: a fixed multiple of the likelihood), or
  /// [GradientMode.auto]: reverse once [dimension] exceeds
  /// [reverseAbove]. Models reverse mode can't express (vector node kinds,
  /// custom couplings or responses, multi-column inputs) use forward mode
  /// whatever this says ([reverseUnsupported] tells why).
  final GradientMode gradientMode;

  /// [GradientMode.auto] uses reverse mode above this many parameters.
  final int reverseAbove;

  /// The default [reverseAbove]. Measured on the CPU (AOT, Apple M3 Pro,
  /// `benchmark/bin/reverse_cpu.dart`): forward mode costs about
  /// `1 + 0.6·k` likelihoods, reverse mode 8–12, so they cross between
  /// k ≈ 12 and 18 depending on the model.
  static const defaultReverseAbove = 16;

  final _ReverseState _reverseState;

  /// Why reverse mode is unavailable for this model (`null` when it is
  /// available).
  String? get reverseUnsupported {
    _reverse();
    return _reverseState.reason;
  }

  /// Whether [negLogPosterior] computes gradients in reverse mode.
  bool get usesReverseGradients => switch (gradientMode) {
    GradientMode.forward => false,
    GradientMode.reverse => _reverse() != null,
    GradientMode.auto => dimension > reverseAbove && _reverse() != null,
  };

  /// The reverse-mode evaluator and each parameter's slots, built once
  /// (`null` where the model has no IR form).
  _Reverse? _reverse() {
    final st = _reverseState;
    if (st.built) return st.value;
    st.built = true;
    try {
      final ir = IrReverse(network, irResponseOf(response));
      final responseNames = response.parameters.keys.toList();
      // The slot each target sets; the last parameter wins, as on the CPU.
      final owner = <int, int>{};
      for (var i = 0; i < dimension; i++) {
        for (final t in parameters[i].targets) {
          final v = switch (t) {
            NodeTarget(:final node, :final field) =>
              gpuNodeFields.contains(field)
                  ? TrialCompiler.fieldVar(node, field)
                  : throw UnsupportedError('No IR slot for $field'),
            ValueCouplingTarget(:final parent, :final child) =>
              'a${parent}_$child',
            VolatilityCouplingTarget(:final parent, :final child) =>
              'k${parent}_$child',
            ResponseTarget(:final name) => 'rp${responseNames.indexOf(name)}',
          };
          owner[ir.slotOfVar[v]!] = i;
        }
      }
      st.value = _Reverse(ir, [
        for (var i = 0; i < dimension; i++)
          Int32List.fromList([
            for (final MapEntry(:key, :value) in owner.entries)
              if (value == i) key,
          ]),
      ]);
    } on UnsupportedError catch (e) {
      st.reason = '${e.message}';
    }
    return st.value;
  }

  final List<String> _responseNames;
  final Float64List _responseDefaults;
  final Map<(int, bool), BatchNetwork> _batches;

  /// Whether [negLogPosterior] can return exact gradients: the response
  /// model supports tangents and every parameter targets something the
  /// tangents reach (a field in `BatchNetwork.tangentFields`, a coupling
  /// strength or a response parameter).
  late final bool hasExactGradients =
      response.supportsGradients &&
      parameters.every(
        (p) => p.targets.every(
          (t) => switch (t) {
            NodeTarget(:final field) => BatchNetwork.tangentFields.contains(
              field,
            ),
            _ => true,
          },
        ),
      );

  /// Number of free parameters.
  int get dimension => parameters.length;

  /// The parameter names, in order.
  List<String> get names => [for (final p in parameters) p.name];

  void _checkNode(int node) {
    if (node < 0 || node >= network.nNodes) {
      throw ArgumentError.value(node, 'node', 'No such node');
    }
  }

  /// The starting point on the constrained scale (each parameter's
  /// `initial` or prior typical value).
  Float64List start() =>
      Float64List.fromList([for (final p in parameters) p.start]);

  /// [x] (constrained) mapped to the unconstrained scale.
  Float64List toUnconstrained(List<double> x) => Float64List.fromList([
    for (var i = 0; i < dimension; i++)
      parameters[i].transform.toUnconstrained(x[i]),
  ]);

  /// [y] (unconstrained) mapped to the constrained scale.
  Float64List toConstrained(List<double> y) => Float64List.fromList([
    for (var i = 0; i < dimension; i++)
      parameters[i].transform.toConstrained(y[i]),
  ]);

  /// `Σ log prior(xᵢ)` on the constrained scale.
  double logPrior(List<double> x) {
    var s = 0.0;
    for (var i = 0; i < dimension; i++) {
      s += parameters[i].prior.logDensity(x[i]);
    }
    return s;
  }

  /// [x] as a name → value map.
  Map<String, double> named(List<double> x) => {
    for (var i = 0; i < dimension; i++) parameters[i].name: x[i],
  };

  /// A parameter vector drawn from the priors.
  Float64List samplePrior(math.Random rng) =>
      Float64List.fromList([for (final p in parameters) p.prior.sample(rng)]);

  /// Negative log posterior of each element, in one batched pass per group
  /// of subjects sharing a trial count and time steps.
  ///
  /// Element `e` is subject `subjects[subjectOf[e]]` with unconstrained
  /// parameters `y[e * dimension + i]`. [out] receives
  /// `−log p(responses | x) − log p(x)`, and with [jacobian] also
  /// `− Σ log |dxᵢ/dyᵢ|` (the density on the unconstrained scale, for
  /// samplers). Non-finite values become `+∞`. [negLogLikelihood], if given,
  /// receives the first term alone.
  ///
  /// With [gradient] (length `nE * dimension`, needs [hasExactGradients]),
  /// `gradient[e * dimension + i]` receives the exact derivative of `out[e]`
  /// with respect to `y[e * dimension + i]`, from forward-mode tangents
  /// through the filter (NaN where `out[e]` is `+∞`). A pass with gradients
  /// costs more per element than one without, but far less than the
  /// `dimension + 1` elements of a finite-difference gradient.
  ///
  /// [includePrior] (one entry per parameter) leaves out the prior and
  /// Jacobian terms of the parameters marked `false`: a hierarchical model
  /// puts its own group-level terms in their place.
  void negLogPosterior(
    List<Subject> subjects,
    Int32List subjectOf,
    Float64List y,
    Float64List out, {
    bool jacobian = false,
    Float64List? negLogLikelihood,
    Float64List? gradient,
    List<bool>? includePrior,
  }) {
    final k = dimension, nE = subjectOf.length;
    if (y.length != nE * k) {
      throw ArgumentError('y must have ${nE * k} entries ($nE x $k)');
    }
    if (out.length != nE) throw ArgumentError('out must have $nE entries');
    if (includePrior != null && includePrior.length != k) {
      throw ArgumentError('includePrior must have $k entries');
    }
    final exact = gradient != null;
    if (exact) {
      if (!hasExactGradients) {
        throw UnsupportedError(
          'This model has no exact gradients (see hasExactGradients)',
        );
      }
      if (gradient.length != nE * k) {
        throw ArgumentError('gradient must have ${nE * k} entries');
      }
    }
    if (exact && usesReverseGradients) {
      return _negLogPosteriorReverse(
        subjects,
        subjectOf,
        y,
        out,
        jacobian: jacobian,
        negLogLikelihood: negLogLikelihood,
        gradient: gradient,
        includePrior: includePrior,
      );
    }
    final groups = _group(subjects, subjectOf);
    final x = Float64List(nE * k);
    final dxdy = exact ? Float64List(nE * k) : null;
    for (var e = 0; e < nE; e++) {
      for (var i = 0; i < k; i++) {
        final t = parameters[i].transform, yi = y[e * k + i];
        x[e * k + i] = t.toConstrained(yi);
        dxdy?[e * k + i] = t.dToConstrained(yi);
      }
    }
    for (final g in groups) {
      final b = g.elements.length;
      final batch = _batch(b, tangents: exact);
      final (params, paramTangents) = _applyParameters(
        batch,
        g.elements,
        x,
        dxdy,
      );
      final (data, observed, perElement) = _data(subjects, subjectOf, g);
      final bound = _BoundResponse(
        response,
        params,
        _responseNames.length,
        [for (final e in g.elements) subjects[subjectOf[e]].responses],
        [for (final e in g.elements) subjects[subjectOf[e]].covariates],
        paramTangents,
      );
      final grad = exact ? Float64List(b * k) : null;
      final totals = batch.surprise(
        data,
        bound,
        observed: observed,
        timeSteps: g.timeSteps,
        perElement: perElement,
        gradient: grad,
      );
      for (var j = 0; j < b; j++) {
        final e = g.elements[j];
        final nll = totals[j];
        negLogLikelihood?[e] = nll;
        _complete(
          e,
          nll,
          x,
          y,
          dxdy,
          out,
          grad,
          j,
          gradient,
          jacobian,
          includePrior,
        );
      }
    }
  }

  /// The exact Hessian of each element's negative log posterior with
  /// respect to its unconstrained parameters `y` (`k × k`, row-major), by
  /// forward-over-reverse through the trial's IR (`IrReverse`): one
  /// Hessian-vector product per parameter, each about twice the cost of a
  /// reverse-mode gradient. With [jacobian] and [includePrior] as in
  /// [negLogPosterior]. NaN where the value is not finite.
  ///
  /// Needs reverse mode ([reverseUnsupported] `null`). For Laplace
  /// approximations; with few parameters the finite differences of
  /// `laplace` (`2k² + 1` likelihoods) are cheaper, these are exact.
  List<Float64List> exactHessians(
    List<Subject> subjects,
    Int32List subjectOf,
    Float64List y, {
    bool jacobian = false,
    List<bool>? includePrior,
  }) {
    final rev = _reverse();
    if (rev == null) {
      throw UnsupportedError(
        'Exact Hessians need reverse mode: ${_reverseState.reason}',
      );
    }
    final ir = rev.ir;
    final k = dimension, nE = subjectOf.length, nS = ir.nSlots;
    if (y.length != nE * k) {
      throw ArgumentError('y must have ${nE * k} entries ($nE x $k)');
    }
    // Element e, direction j is element e * k + j of the sweep.
    final m = nE * k;
    final subj = Int32List(m);
    final slots = Float64List(m * nS), dir = Float64List(m * nS);
    final x = Float64List(nE * k);
    for (var e = 0; e < nE; e++) {
      for (var i = 0; i < k; i++) {
        x[e * k + i] = parameters[i].transform.toConstrained(y[e * k + i]);
      }
      for (var j = 0; j < k; j++) {
        final r = e * k + j;
        subj[r] = subjectOf[e];
        slots.setAll(r * nS, ir.initialSlots);
        for (var i = 0; i < k; i++) {
          for (final s in rev.slotsOf[i]) {
            slots[r * nS + s] = x[e * k + i];
          }
        }
        for (final s in rev.slotsOf[j]) {
          dir[r * nS + s] = 1.0;
        }
      }
    }
    final nll = Float64List(m);
    final adj = Float64List(m * nS), hvp = Float64List(m * nS);
    ir.hessianVectorProducts(subjects, subj, slots, dir, nll, adj, hvp);
    double sumOver(Float64List a, int r, int i) {
      var v = 0.0;
      for (final s in rev.slotsOf[i]) {
        v += a[r * nS + s];
      }
      return v;
    }

    return [
      for (var e = 0; e < nE; e++)
        () {
          final h = Float64List(k * k);
          if (!nll[e * k].isFinite) return h..fillRange(0, k * k, double.nan);
          final d1 = Float64List(k), d2 = Float64List(k);
          for (var i = 0; i < k; i++) {
            final t = parameters[i].transform, yi = y[e * k + i];
            d1[i] = t.dToConstrained(yi);
            d2[i] = t.d2ToConstrained(yi);
          }
          // The likelihood: J·H_x·J, H_x[i][j] from direction j.
          for (var i = 0; i < k; i++) {
            for (var j = 0; j < k; j++) {
              h[i * k + j] = d1[i] * d1[j] * sumOver(hvp, e * k + j, i);
            }
          }
          // Symmetric to rounding: average the two triangles.
          for (var i = 0; i < k; i++) {
            for (var j = i + 1; j < k; j++) {
              final v = (h[i * k + j] + h[j * k + i]) / 2;
              h[i * k + j] = v;
              h[j * k + i] = v;
            }
          }
          for (var i = 0; i < k; i++) {
            final p = parameters[i], xi = x[e * k + i], yi = y[e * k + i];
            // The chain rule's second term: ∂ℓ/∂x · d²x/dy².
            var v = sumOver(adj, e * k, i) * d2[i];
            if (includePrior == null || includePrior[i]) {
              v -=
                  p.prior.d2LogDensity(xi) * d1[i] * d1[i] +
                  p.prior.dLogDensity(xi) * d2[i];
              if (jacobian) v -= p.transform.d2LogAbsJacobian(yi);
            }
            h[i * k + i] += v;
          }
          return h;
        }(),
    ];
  }

  /// [negLogPosterior] with the likelihood's gradient from reverse mode.
  void _negLogPosteriorReverse(
    List<Subject> subjects,
    Int32List subjectOf,
    Float64List y,
    Float64List out, {
    required bool jacobian,
    required Float64List? negLogLikelihood,
    required Float64List gradient,
    required List<bool>? includePrior,
  }) {
    final rev = _reverse()!;
    final ir = rev.ir;
    final k = dimension, nE = subjectOf.length, nS = ir.nSlots;
    final slots = Float64List(nE * nS);
    for (var e = 0; e < nE; e++) {
      slots.setAll(e * nS, ir.initialSlots);
      for (var i = 0; i < k; i++) {
        final xi = parameters[i].transform.toConstrained(y[e * k + i]);
        for (final s in rev.slotsOf[i]) {
          slots[e * nS + s] = xi;
        }
      }
    }
    final nll = Float64List(nE);
    final adj = Float64List(nE * nS);
    ir.evaluate(subjects, subjectOf, slots, nll, adjoints: adj);
    final lg = Float64List(nE * k);
    for (var e = 0; e < nE; e++) {
      for (var i = 0; i < k; i++) {
        var a = 0.0;
        for (final s in rev.slotsOf[i]) {
          a += adj[e * nS + s];
        }
        lg[e * k + i] =
            a * parameters[i].transform.dToConstrained(y[e * k + i]);
      }
    }
    negLogLikelihood?.setAll(0, nll);
    completeNegLogPosterior(
      y,
      nll,
      out,
      jacobian: jacobian,
      likelihoodGradient: lg,
      gradient: gradient,
      includePrior: includePrior,
    );
  }

  /// Element [e]'s posterior from its likelihood [nll]: the prior and
  /// Jacobian terms, and with [gradient] their derivatives added to the
  /// likelihood's (`likelihoodGradient[j * k + i]`, with respect to y).
  @pragma('vm:prefer-inline')
  void _complete(
    int e,
    double nll,
    Float64List x,
    Float64List y,
    Float64List? dxdy,
    Float64List out,
    Float64List? likelihoodGradient,
    int j,
    Float64List? gradient,
    bool jacobian,
    List<bool>? includePrior,
  ) {
    final k = dimension;
    var v = nll;
    for (var i = 0; i < k; i++) {
      if (includePrior != null && !includePrior[i]) continue;
      final p = parameters[i];
      v -= p.prior.logDensity(x[e * k + i]);
      if (jacobian) v -= p.transform.logAbsJacobian(y[e * k + i]);
    }
    final value = v.isNaN ? double.infinity : v;
    out[e] = value;
    if (gradient == null) return;
    for (var i = 0; i < k; i++) {
      final p = parameters[i], ei = e * k + i;
      var gi = likelihoodGradient![j * k + i];
      if (includePrior == null || includePrior[i]) {
        gi -= p.prior.dLogDensity(x[ei]) * dxdy![ei];
        if (jacobian) gi -= p.transform.dLogAbsJacobian(y[ei]);
      }
      gradient[ei] = value.isFinite ? gi : double.nan;
    }
  }

  /// [negLogPosterior] from likelihoods computed elsewhere (e.g. on a GPU):
  /// [negLogLikelihood] holds each element's `−log p(responses | x)` and,
  /// with [gradient], [likelihoodGradient] its derivatives with respect to
  /// `y` (`[e * dimension + i]`). Adds the prior and Jacobian terms the way
  /// [negLogPosterior] does.
  void completeNegLogPosterior(
    Float64List y,
    Float64List negLogLikelihood,
    Float64List out, {
    bool jacobian = false,
    Float64List? likelihoodGradient,
    Float64List? gradient,
    List<bool>? includePrior,
  }) {
    final k = dimension, nE = negLogLikelihood.length;
    if (y.length != nE * k || out.length != nE) {
      throw ArgumentError('y, out and negLogLikelihood disagree in size');
    }
    if ((gradient == null) != (likelihoodGradient == null)) {
      throw ArgumentError('gradient needs likelihoodGradient');
    }
    final x = Float64List(nE * k);
    final dxdy = gradient != null ? Float64List(nE * k) : null;
    for (var e = 0; e < nE; e++) {
      for (var i = 0; i < k; i++) {
        final t = parameters[i].transform, yi = y[e * k + i];
        x[e * k + i] = t.toConstrained(yi);
        dxdy?[e * k + i] = t.dToConstrained(yi);
      }
    }
    for (var e = 0; e < nE; e++) {
      _complete(
        e,
        negLogLikelihood[e],
        x,
        y,
        dxdy,
        out,
        likelihoodGradient,
        e,
        gradient,
        jacobian,
        includePrior,
      );
    }
  }

  /// The negative log posterior of one [subject] at constrained parameters
  /// [x].
  double negLogPosteriorAt(Subject subject, List<double> x) {
    final out = Float64List(1);
    negLogPosterior([subject], Int32List(1), toUnconstrained(x), out);
    return out[0];
  }

  /// Simulated responses of each subject (its inputs; responses ignored)
  /// under the constrained parameters `x[s]`.
  List<Float64List> simulate(
    List<Subject> subjects,
    List<List<double>> x,
    math.Random rng,
  ) {
    if (x.length != subjects.length) {
      throw ArgumentError('One parameter vector per subject');
    }
    final k = dimension, n = subjects.length;
    final subjectOf = Int32List.fromList([for (var s = 0; s < n; s++) s]);
    final flat = Float64List(n * k);
    for (var s = 0; s < n; s++) {
      if (x[s].length != k) throw ArgumentError('x[$s] must have $k values');
      flat.setRange(s * k, (s + 1) * k, x[s]);
    }
    final out = <Float64List>[
      for (final s in subjects) Float64List(s.inputs.length ~/ _nColumns),
    ];
    for (final g in _group(subjects, subjectOf, needResponses: false)) {
      final b = g.elements.length;
      final batch = _batch(b);
      final (params, _) = _applyParameters(batch, g.elements, flat);
      final (data, observed, perElement) = _data(subjects, subjectOf, g);
      final per = perElement ? b : 1;
      final width = _nColumns * per, flags = _nInputs * per;
      final row = Float64List(width);
      final rowObs = observed == null ? null : Float64List(flags);
      batch.reset();
      final p = _responseNames.length;
      final ns = response.stateSize;
      final nCov = response.covariates.length;
      final state = Float64List(b * ns);
      for (var t = 0; t < g.nTime; t++) {
        row.setRange(0, width, data, t * width);
        rowObs?.setRange(0, flags, observed!, t * flags);
        batch.step(
          row,
          observed: rowObs,
          timeStep: g.timeSteps?[t] ?? 1.0,
          perElement: perElement,
        );
        for (var j = 0; j < b; j++) {
          final o = out[subjectOf[g.elements[j]]];
          o[t] = response.sampleAfter(
            batch,
            j,
            t,
            t > 0 ? o[t - 1] : double.nan,
            params,
            j * p,
            rng,
            state: state,
            stateAt: j * ns,
            covariates: subjects[subjectOf[g.elements[j]]].covariates,
            covariatesAt: t * nCov,
          );
          if (ns > 0) response.advanceState(state, j * ns, o[t], params, j * p);
        }
      }
    }
    return out;
  }

  /// Simulated choices in a task where the choice decides what the agent
  /// observes: bandits, the Iowa Gambling Task, and the like.
  ///
  /// Each subject's [Subject.inputs] hold every option's outcome on every
  /// trial (what the agent would see whichever option it took). On each
  /// trial the agent predicts, [response] draws a choice `c` from those
  /// predictions (under the constrained parameters `x[s]`), and only the
  /// input nodes listed in `reveals[c]` (positions in `network.inputIdxs`)
  /// observe their outcome; the others are missing for that trial, so their
  /// beliefs only grow less certain. A subject's own [Subject.observed]
  /// flags still apply on top. A NaN choice (a response model that can't
  /// decide, e.g. on diverged beliefs) reveals nothing.
  ///
  /// Returns, per subject, a [Subject] with the same inputs and time steps,
  /// the observed flags the choices produced, and the choices as responses:
  /// ready to fit, e.g. for parameter recovery.
  List<Subject> simulateChoices(
    List<Subject> subjects,
    List<List<double>> x,
    math.Random rng, {
    required List<List<int>> reveals,
  }) {
    if (x.length != subjects.length) {
      throw ArgumentError('One parameter vector per subject');
    }
    final nIn = _nInputs;
    for (final r in reveals) {
      for (final i in r) {
        if (i < 0 || i >= nIn) {
          throw RangeError.range(i, 0, nIn - 1, 'reveals', 'Not an input');
        }
      }
    }
    final k = dimension, n = subjects.length;
    final subjectOf = Int32List.fromList([for (var s = 0; s < n; s++) s]);
    final flat = Float64List(n * k);
    for (var s = 0; s < n; s++) {
      if (x[s].length != k) throw ArgumentError('x[$s] must have $k values');
      flat.setRange(s * k, (s + 1) * k, x[s]);
    }
    final choices = <Float64List>[
      for (final s in subjects) Float64List(s.inputs.length ~/ _nColumns),
    ];
    final seen = <Float64List>[
      for (final s in subjects) Float64List(s.inputs.length ~/ _nColumns * nIn),
    ];
    for (final g in _group(subjects, subjectOf, needResponses: false)) {
      final b = g.elements.length;
      final batch = _batch(b);
      final (params, _) = _applyParameters(batch, g.elements, flat);
      final (data, observed, perElement) = _data(subjects, subjectOf, g);
      final nCols = _nColumns, per = perElement ? b : 1;
      final row = Float64List(nCols * b), rowObs = Float64List(nIn * b);
      batch.reset();
      final p = _responseNames.length;
      final ns = response.stateSize;
      final nCov = response.covariates.length;
      final state = Float64List(b * ns);
      for (var t = 0; t < g.nTime; t++) {
        final dt = g.timeSteps?[t] ?? 1.0;
        batch.predict(timeStep: dt);
        for (var c = 0; c < nCols; c++) {
          for (var j = 0; j < b; j++) {
            row[c * b + j] = data[(t * nCols + c) * per + (perElement ? j : 0)];
          }
        }
        rowObs.fillRange(0, rowObs.length, 0.0);
        for (var j = 0; j < b; j++) {
          final s = subjectOf[g.elements[j]];
          final choice = response.sampleAfter(
            batch,
            j,
            t,
            t > 0 ? choices[s][t - 1] : double.nan,
            params,
            j * p,
            rng,
            state: state,
            stateAt: j * ns,
            covariates: subjects[s].covariates,
            covariatesAt: t * nCov,
          );
          if (ns > 0) {
            response.advanceState(state, j * ns, choice, params, j * p);
          }
          choices[s][t] = choice;
          if (choice.isNaN) continue;
          final ci = choice.toInt();
          if (ci < 0 || ci >= reveals.length || ci != choice) {
            throw StateError(
              '${response.runtimeType} chose $choice; reveals has '
              '${reveals.length} options',
            );
          }
          for (final i in reveals[ci]) {
            final o = observed == null
                ? 1.0
                : observed[(t * nIn + i) * per + (perElement ? j : 0)];
            rowObs[i * b + j] = o;
            seen[s][t * nIn + i] = o;
          }
        }
        batch.step(row, observed: rowObs, timeStep: dt, perElement: true);
      }
    }
    return [
      for (var s = 0; s < n; s++)
        Subject(
          inputs: subjects[s].inputs,
          observed: seen[s],
          timeSteps: subjects[s].timeSteps,
          responses: choices[s],
          covariates: subjects[s].covariates,
          id: subjects[s].id,
        ),
    ];
  }

  /// Simulated responses of agents who see each other's: the subjects are
  /// stepped together, one time step at a time, and on each step every
  /// agent predicts, [response] draws its response from those predictions
  /// (under `x[s]`; a readout of a belief's `mean` reads the previous
  /// step's), and then [inputsAt] fills in that step's inputs, which may
  /// depend on the responses just drawn (a team-mate's press, …). With
  /// [reveals], each choice then decides which inputs are observed, as in
  /// [simulateChoices].
  ///
  /// [inputsAt] gets the step `t`, the responses per subject (NaN: none),
  /// and the step's inputs (`s * nInputColumns + c`) and observed flags
  /// (`s * nInputs + i`), filled from the subjects' own; it overwrites what
  /// depends on the responses. All subjects need the same number of steps
  /// and the same time steps (one clock).
  ///
  /// Returns, per subject, a [Subject] with the inputs and observed flags
  /// as filtered and the responses drawn.
  List<Subject> simulateCoupled(
    List<Subject> subjects,
    List<List<double>> x,
    math.Random rng, {
    required void Function(
      int t,
      Float64List responses,
      Float64List inputs,
      Float64List observed,
    )
    inputsAt,
    List<List<int>>? reveals,
  }) {
    final n = subjects.length;
    if (x.length != n) throw ArgumentError('One parameter vector per subject');
    if (n == 0) return const [];
    final nIn = _nInputs, nCols = _nColumns, k = dimension;
    for (final r in reveals ?? const <List<int>>[]) {
      for (final i in r) {
        if (i < 0 || i >= nIn) {
          throw RangeError.range(i, 0, nIn - 1, 'reveals', 'Not an input');
        }
      }
    }
    final nTime = subjects.first.inputs.length ~/ math.max(1, nCols);
    final steps = subjects.first.timeSteps;
    for (final s in subjects) {
      if (s.inputs.length != nTime * nCols) {
        throw ArgumentError('Coupled subjects need the same number of steps');
      }
      _validateCovariates(s, nTime);
      final ts = s.timeSteps;
      for (var t = 0; t < nTime; t++) {
        if ((ts?[t] ?? 1.0) != (steps?[t] ?? 1.0)) {
          throw ArgumentError('Coupled subjects need the same time steps');
        }
      }
    }
    final flat = Float64List(n * k);
    for (var s = 0; s < n; s++) {
      if (x[s].length != k) throw ArgumentError('x[$s] must have $k values');
      flat.setRange(s * k, (s + 1) * k, x[s]);
    }
    final batch = _batch(n);
    final (params, _) = _applyParameters(batch, [
      for (var s = 0; s < n; s++) s,
    ], flat);
    final p = _responseNames.length;
    final ns = response.stateSize;
    final state = Float64List(n * ns);
    final choices = [for (var s = 0; s < n; s++) Float64List(nTime)];
    final inputs = [for (var s = 0; s < n; s++) Float64List(nTime * nCols)];
    final seen = [for (var s = 0; s < n; s++) Float64List(nTime * nIn)];
    final now = Float64List(n), u = Float64List(n * nCols);
    final obs = Float64List(n * nIn);
    final row = Float64List(nCols * n), rowObs = Float64List(nIn * n);
    batch.reset();
    for (var t = 0; t < nTime; t++) {
      final dt = steps?[t] ?? 1.0;
      batch.predict(timeStep: dt);
      for (var s = 0; s < n; s++) {
        now[s] = choices[s][t] = response.sampleAfter(
          batch,
          s,
          t,
          t > 0 ? choices[s][t - 1] : double.nan,
          params,
          s * p,
          rng,
          state: state,
          stateAt: s * ns,
          covariates: subjects[s].covariates,
          covariatesAt: t * response.covariates.length,
        );
        if (ns > 0) response.advanceState(state, s * ns, now[s], params, s * p);
        u.setRange(s * nCols, (s + 1) * nCols, subjects[s].inputs, t * nCols);
        final o = subjects[s].observed;
        for (var i = 0; i < nIn; i++) {
          obs[s * nIn + i] = o == null ? 1.0 : o[t * nIn + i];
        }
      }
      inputsAt(t, now, u, obs);
      for (var s = 0; s < n; s++) {
        if (reveals != null) {
          final c = now[s];
          final shown = List.filled(nIn, false);
          if (!c.isNaN) {
            final ci = c.toInt();
            if (ci < 0 || ci >= reveals.length || ci != c) {
              throw StateError(
                '${response.runtimeType} chose $c; reveals has '
                '${reveals.length} options',
              );
            }
            for (final i in reveals[ci]) {
              shown[i] = true;
            }
          }
          for (var i = 0; i < nIn; i++) {
            if (!shown[i]) obs[s * nIn + i] = 0;
          }
        }
        for (var c = 0; c < nCols; c++) {
          row[c * n + s] = u[s * nCols + c];
        }
        for (var i = 0; i < nIn; i++) {
          rowObs[i * n + s] = obs[s * nIn + i];
        }
        inputs[s].setRange(t * nCols, (t + 1) * nCols, u, s * nCols);
        seen[s].setRange(t * nIn, (t + 1) * nIn, obs, s * nIn);
      }
      batch.step(row, observed: rowObs, timeStep: dt, perElement: true);
    }
    return [
      for (var s = 0; s < n; s++)
        Subject(
          inputs: inputs[s],
          observed: seen[s],
          timeSteps: subjects[s].timeSteps,
          responses: choices[s],
          covariates: subjects[s].covariates,
          id: subjects[s].id,
        ),
    ];
  }

  /// Input nodes (observed flags per trial).
  int get _nInputs => network.inputIdxs.length;

  /// Data columns per trial.
  int get _nColumns => network.nInputColumns;

  BatchNetwork _batch(int b, {bool tangents = false}) {
    final key = (b, tangents);
    if (_batches.length > 16 && !_batches.containsKey(key)) _batches.clear();
    return _batches[key] ??= BatchNetwork(
      network,
      b,
      blockSize: blockSize,
      tangents: tangents ? dimension : 0,
    );
  }

  /// Sets the batch's per-element node and coupling parameters from [x]
  /// (`x[e * dimension + i]` for the group's elements) and returns the
  /// response parameters, element-major.
  ///
  /// With [dxdy] (`dx/dy` per entry of [x]), the batch carries one tangent
  /// direction per parameter, seeded with `dxᵢ/dyᵢ` on each of parameter
  /// i's targets (and zero on the others, so a later parameter that sets the
  /// same target replaces it, as it does the value); the response
  /// parameters' tangents are returned too, `[(j * p + slot) * k + d]`.
  (Float64List, Float64List?) _applyParameters(
    BatchNetwork batch,
    List<int> elements,
    Float64List x, [
    Float64List? dxdy,
  ]) {
    final b = elements.length, k = dimension, p = _responseNames.length;
    final params = Float64List(b * p);
    for (var j = 0; j < b; j++) {
      params.setRange(j * p, (j + 1) * p, _responseDefaults);
    }
    final paramTangents = dxdy == null ? null : Float64List(b * p * k);
    if (dxdy != null) batch.clearTangents();
    final values = Float64List(b);
    final seed = Float64List(b), zero = Float64List(b);
    for (var i = 0; i < k; i++) {
      for (var j = 0; j < b; j++) {
        values[j] = x[elements[j] * k + i];
        if (dxdy != null) seed[j] = dxdy[elements[j] * k + i];
      }
      for (final t in parameters[i].targets) {
        switch (t) {
          case NodeTarget(:final node, :final field):
            batch.setInitial(node, field, values);
            if (dxdy != null) {
              for (var d = 0; d < k; d++) {
                batch.setInitialTangent(node, field, d, d == i ? seed : zero);
              }
            }
          case ValueCouplingTarget(:final parent, :final child):
            batch.setValueCoupling(parent, child, values);
            if (dxdy != null) {
              for (var d = 0; d < k; d++) {
                batch.setValueCouplingTangent(
                  parent,
                  child,
                  d,
                  d == i ? seed : zero,
                );
              }
            }
          case VolatilityCouplingTarget(:final parent, :final child):
            batch.setVolatilityCoupling(parent, child, values);
            if (dxdy != null) {
              for (var d = 0; d < k; d++) {
                batch.setVolatilityCouplingTangent(
                  parent,
                  child,
                  d,
                  d == i ? seed : zero,
                );
              }
            }
          case ResponseTarget(:final name):
            final slot = _responseNames.indexOf(name);
            for (var j = 0; j < b; j++) {
              params[j * p + slot] = values[j];
              if (paramTangents != null) {
                final o = (j * p + slot) * k;
                paramTangents.fillRange(o, o + k, 0.0);
                paramTangents[o + i] = seed[j];
              }
            }
        }
      }
    }
    return (params, paramTangents);
  }

  /// The group's observations: shared if every element filters the same
  /// series, otherwise laid out per element.
  (Float64List, Float64List?, bool) _data(
    List<Subject> subjects,
    Int32List subjectOf,
    _Group g,
  ) {
    final first = subjects[subjectOf[g.elements.first]];
    final shared = g.elements.every((e) {
      final s = subjects[subjectOf[e]];
      return identical(s.inputs, first.inputs) &&
          identical(s.observed, first.observed);
    });
    if (shared) return (first.inputs, first.observed, false);
    final b = g.elements.length;
    final n = g.nTime * _nColumns, nObs = g.nTime * _nInputs;
    final anyObserved = g.elements.any(
      (e) => subjects[subjectOf[e]].observed != null,
    );
    final data = Float64List(n * b);
    final observed = anyObserved ? Float64List(nObs * b) : null;
    for (var j = 0; j < b; j++) {
      final s = subjects[subjectOf[g.elements[j]]];
      final u = s.inputs, o = s.observed;
      for (var r = 0; r < n; r++) {
        data[r * b + j] = u[r];
      }
      if (observed != null) {
        for (var r = 0; r < nObs; r++) {
          observed[r * b + j] = o == null ? 1.0 : o[r];
        }
      }
    }
    return (data, observed, true);
  }

  /// Elements grouped by trial count and time steps (one batch each).
  List<_Group> _group(
    List<Subject> subjects,
    Int32List subjectOf, {
    bool needResponses = true,
  }) {
    final nCols = _nColumns;
    final checked = <int>{};
    final groups = <_Group>[];
    for (var e = 0; e < subjectOf.length; e++) {
      final si = subjectOf[e];
      if (si < 0 || si >= subjects.length) {
        throw RangeError.index(si, subjects, 'subjectOf[$e]');
      }
      final s = subjects[si];
      if (checked.add(si)) _validate(s, nCols, needResponses);
      final nTime = s.inputs.length ~/ nCols;
      _Group? g;
      for (final c in groups) {
        if (c.nTime == nTime && _sameSteps(c.timeSteps, s.timeSteps)) {
          g = c;
          break;
        }
      }
      (g ?? (groups..add(_Group(nTime, s.timeSteps))).last).elements.add(e);
    }
    return groups;
  }

  void _validate(Subject s, int nCols, bool needResponses) {
    if (s.inputs.length % nCols != 0) {
      throw ArgumentError(
        '$s: ${s.inputs.length} inputs is not a multiple of $nCols input '
        'columns',
      );
    }
    final nTime = s.inputs.length ~/ nCols;
    if (s.observed case final o? when o.length != nTime * _nInputs) {
      throw ArgumentError(
        '$s: observed must have one flag per trial and input node',
      );
    }
    if (s.timeSteps case final ts? when ts.length != nTime) {
      throw ArgumentError('$s: timeSteps must have one entry per trial');
    }
    _validateCovariates(s, nTime);
    if (needResponses && response.usesResponses) {
      final r = s.responses;
      if (r == null) throw ArgumentError('$s has no responses');
      if (r.length < nTime) {
        throw ArgumentError('$s: ${r.length} responses for $nTime trials');
      }
    }
  }

  /// [Subject.covariates] has [ResponseModel.covariates] values per trial.
  void _validateCovariates(Subject s, int nTime) {
    final nCov = response.covariates.length;
    if (nCov == 0) return;
    final c = s.covariates;
    if (c == null) {
      throw ArgumentError(
        '$s has no covariates; the response model reads '
        '${response.covariates.join(', ')}',
      );
    }
    if (c.length != nTime * nCov) {
      throw ArgumentError(
        '$s: ${c.length} covariate values for $nTime trials x $nCov '
        'covariates',
      );
    }
  }

  static bool _sameSteps(Float64List? a, Float64List? b) {
    if (identical(a, b)) return true;
    if (a == null || b == null || a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }
}

/// The token shared by [model] and every copy made from it by
/// `withPriors` (they share compiled batches). Package-internal.
Object modelFamily(HgfModel model) => model._batches;

/// [base] with [parameters] in place of its own, sharing its compiled
/// batches (what `withPriors` makes). Package-internal.
HgfModel modelWithParameters(HgfModel base, List<Parameter> parameters) =>
    HgfModel._withParameters(base, parameters);

final class _Group {
  _Group(this.nTime, this.timeSteps);

  final int nTime;
  final Float64List? timeSteps;
  final List<int> elements = [];
}

/// A [ResponseModel] bound to one batch: per-element parameters and
/// responses.
final class _BoundResponse extends ResponseFunction {
  _BoundResponse(
    this.model,
    this.params,
    this.nParams,
    this.responses,
    this.covariates, [
    this.paramTangents,
  ]) : _nCov = model.covariates.length;

  final ResponseModel model;
  final Float64List params;
  final int nParams;
  final List<Float64List?> responses;

  /// Per element, its subject's [Subject.covariates].
  final List<Float64List?> covariates;
  final int _nCov;
  final Float64List? paramTangents;

  ResponsePartials? _partials;

  /// [ResponseModel.stateSize] values per element, and the trial each
  /// element's state is at.
  late final Float64List _state = Float64List(
    responses.length * model.stateSize,
  );
  late final Int32List _at = Int32List(responses.length);

  /// Brings [element]'s state to trial [t] (trials come in order).
  void _stateFor(int element, int t) {
    final n = model.stateSize;
    if (t == 0) {
      _state.fillRange(element * n, (element + 1) * n, 0.0);
    } else if (_at[element] != t) {
      throw StateError(
        '${model.runtimeType} carries state: trials must come in order '
        '(element $element at ${_at[element]}, got $t)',
      );
    }
    _at[element] = t + 1;
  }

  void _advance(int element, double response) => model.advanceState(
    _state,
    element * model.stateSize,
    response,
    params,
    element * nParams,
  );

  @override
  bool get supportsGradients => model.supportsGradients;

  @override
  double batchSurprisePartials(
    BatchNetwork network,
    int t,
    int element,
    SurprisePartials partials,
  ) {
    final r = responses[element];
    final offset = element * nParams;
    final p = _partials = bindResponsePartials(
      _partials,
      paramTangents!,
      partials,
      offset,
      network.tangents,
    );
    final response = r == null ? double.nan : r[t];
    if (model.stateSize == 0) {
      return model.surprisePartialsAfter(
        network,
        element,
        t,
        response,
        r == null || t == 0 ? double.nan : r[t - 1],
        params,
        offset,
        p,
        covariates: covariates[element],
        covariatesAt: t * _nCov,
      );
    }
    _stateFor(element, t);
    final s = model.surprisePartialsAfter(
      network,
      element,
      t,
      response,
      r == null || t == 0 ? double.nan : r[t - 1],
      params,
      offset,
      p,
      state: _state,
      stateAt: element * model.stateSize,
      covariates: covariates[element],
      covariatesAt: t * _nCov,
    );
    _advance(element, response);
    return s;
  }

  @override
  double surprise(Network network, int t) =>
      throw UnsupportedError('batch only');

  @override
  double batchSurprise(BatchNetwork network, int t, int element) {
    final r = responses[element];
    final response = r == null ? double.nan : r[t];
    if (model.stateSize == 0) {
      return model.surpriseAfter(
        network,
        element,
        t,
        response,
        r == null || t == 0 ? double.nan : r[t - 1],
        params,
        element * nParams,
        covariates: covariates[element],
        covariatesAt: t * _nCov,
      );
    }
    _stateFor(element, t);
    final s = model.surpriseAfter(
      network,
      element,
      t,
      response,
      r == null || t == 0 ? double.nan : r[t - 1],
      params,
      element * nParams,
      state: _state,
      stateAt: element * model.stateSize,
      covariates: covariates[element],
      covariatesAt: t * _nCov,
    );
    _advance(element, response);
    return s;
  }
}

/// How [HgfModel.negLogPosterior] computes exact gradients.
enum GradientMode {
  /// Reverse mode above [HgfModel.reverseAbove] parameters, forward mode
  /// otherwise.
  auto,

  /// Forward-mode tangents through `BatchNetwork`.
  forward,

  /// Reverse mode ([IrReverse]).
  reverse,
}

final class _Reverse {
  _Reverse(this.ir, this.slotsOf);

  final IrReverse ir;

  /// The slots each parameter sets.
  final List<Int32List> slotsOf;
}

/// Built lazily, shared by the copies of a model ([HgfModel.withPriors]).
final class _ReverseState {
  bool built = false;
  _Reverse? value;
  String? reason;
}
