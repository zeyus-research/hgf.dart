// RiseTogether evaluation models: what players believe about their own
// ability, their team-mates' and the opposing team's, learned from trial
// outcomes and read out by their ratings after each trial.
//
// Data: RiseTogether-analysis `export_hgf.py --kind trial` (one
// `*_desc-hgftrial_events.tsv` per participant; columns in
// `src/rt_analyses/methods/hgf_trial_export.py`). Plan: RiseTogether-analysis
// `docs/analysis-plan.md`, section 6.8.
//
// Clock: one step per trial outcome (time k for the k-th trial played), then
// one step per rating (k + 0.01 j). Three solo trials come first, then three
// joint blocks of about five trials, with new team-mates and opponents in
// every block.
//
// Perception (all continuous nodes, no volatility parents; 18 outcomes are
// too few to learn a volatility):
//
//   self (omega_self) --1-------> solo   (solo outcome, precision zeta)
//   self --credit--> team_r <--2/3-- mates_r (omega_other)   r = block 0..2
//   opp_r (omega_other) --------> oppin_r
//
// `team_r` is the team's outcome in block r: the player's own ability
// weighted by `credit`, plus the team-mates' (a new pair every block, so a
// new node, starting from the prior). The prediction error of a team
// outcome is split between self and mates by their uncertainties and the
// two couplings: `credit` is how much of the team's result the player
// treats as theirs (a third, if they weigh themselves as one of three).
//
// Response: each rating (1-7) ~ N(mean, 1 / rating_prec), with
//
//   mean = a_item + wy_group * y + wb_group * belief  (+ wc * y_opp)
//
// - item: solo perf_self (a_solo), joint perf_self (a_tself), performance
//   (a_team), performance_other (a_opp);
// - group: self (both perf_self items), team, opp;
// - y: the outcome just seen (solo, team, opponent);
// - belief: the posterior mean after it: self; the team's expected outcome
//   (credit * self + 2/3 * mates_r, the same weights as team_r's
//   parents, so the share the player gives themselves is fitted, not
//   assumed to be a third; 2/3 * mates_r without credit); opp_r.
//
// wy and wb separate two readings of a rating: the outcome just seen, and a
// belief carried across trials. A negative wb, with a positive wy, is a
// rating of the outcome relative to what was expected (a contrast effect).
//
// The readout reads the rating's item/block code (`code`), the outcome just
// seen (`yi`) and the opponents' outcome (`yo`) as covariates (data
// columns, one value per step).
import 'package:hgf/hgf.dart';
import 'package:hgf_fit/document.dart';
import 'package:hgf_fit/hgf_fit.dart';

/// The derivative's tables (`*_desc-hgftrial_events.tsv`).
const evalDesc = 'hgftrial';

/// Readout variants, by name; each is a set of letters, and any set of
/// them is a valid `--variant` too:
///
/// - `y`: ratings read the outcome just seen;
/// - `b`: ratings read the beliefs (an HGF learns them);
/// - `c`: the opponent's outcome on the self and team ratings (social
///   comparison);
/// - `n`: no credit: team outcomes don't reach the self belief (no
///   `self -> team_r` edge), which keeps what solo play taught.
///
/// `outcome` (y) is the no-learning baseline, `outcomecmp` (yc) adds
/// comparison to it; `both` (yb) is the main model.
const evalVariants = {
  'outcome': 'y',
  'outcomecmp': 'yc',
  'belief': 'b',
  'both': 'yb',
  'nocredit': 'ybn',
  'compare': 'ybc',
  'comparenocredit': 'ybcn',
};

/// The letters of [variant] (a name of [evalVariants], or letters), or
/// null if it is neither.
String? evalFlags(String variant) {
  final f = evalVariants[variant] ?? variant;
  final ok =
      RegExp(r'^[ybcn]+$').hasMatch(f) &&
      (f.contains('y') || f.contains('b')) &&
      !(f.contains('n') && !f.contains('b'));
  return ok ? f : null;
}

const _blocks = 3;

/// Priors on the data's scales: outcomes in SDs of all players' results,
/// ratings 1-7, time in trials.
const _evalPriors = (
  omegaSelf: Normal(-2, 2),
  omegaOther: Normal(-2, 2),
  credit: Normal(1 / 3, 0.5),
  zeta: LogNormal(0.7, 1), // outcome precision: sd ~0.7 within a person
  a: Normal(4, 2),
  w: Normal(0, 2),
  ratingPrec: LogNormal(0, 1.5),
);

Map<String, Object?> _p(String name, List<DocTarget> targets, Prior prior) => {
  'name': name,
  'targets': targets,
  'prior': prior.toJson(),
  'transform': prior.defaultTransform.toJson(),
};

/// The evaluation model, [variant] one of [evalVariants]. With [fixZeta],
/// the outcome precision is fixed at that value instead of fitted: it trades
/// off against `credit` (both set how far a team outcome moves `self`).
ModelDocument evaluation(String variant, {double? fixZeta}) {
  final flags =
      evalFlags(variant) ?? (throw ArgumentError.value(variant, 'variant'));
  final beliefs = flags.contains('b');
  final outcome = flags.contains('y');
  final credit = !flags.contains('n');
  final compare = flags.contains('c');

  // The rating's code: 0 solo perf_self; 1 + 3 r + j for block r's joint
  // item j (0 perf_self, 1 performance, 2 performance_other); -1 none.
  String term(String w, String x) => '$w * $x';
  String mean(int code) {
    final parts = <String>[];
    final String a, group, belief, opp;
    if (code == 0) {
      (a, group, belief, opp) = ('a_solo', 'self', 'self', '');
    } else {
      final r = (code - 1) ~/ 3, j = (code - 1) % 3;
      (a, group, belief, opp) = switch (j) {
        0 => ('a_tself', 'self', 'self', 'yo'),
        1 => (
          'a_team',
          'team',
          credit && beliefs
              ? '(credit * self + 2 * mates$r / 3)'
              : '(2 * mates$r / 3)',
          'yo',
        ),
        _ => ('a_opp', 'opp', 'opp$r', ''),
      };
    }
    parts.add(a);
    if (outcome) parts.add(term('wy_$group', 'yi'));
    if (beliefs) parts.add(term('wb_$group', belief));
    if (compare && opp.isNotEmpty) parts.add(term('wc', opp));
    return parts.join(' + ');
  }

  var meanExpr = mean(3 * _blocks);
  for (var code = 3 * _blocks - 1; code >= 0; code--) {
    meanExpr = 'where(code < ${code + 0.5}, ${mean(code)}, $meanExpr)';
  }

  final outPrec = {NodeField.precision: ?fixZeta};
  final nodes = <ScalarNode>[
    ScalarNode(
      'self',
      kind: NodeKind.continuousState,
      params: {NodeField.mean: 0, NodeField.precision: 1},
    ),
    ScalarNode('solo', kind: NodeKind.continuousState, params: outPrec),
    for (var r = 0; r < _blocks; r++) ...[
      ScalarNode(
        'mates$r',
        kind: NodeKind.continuousState,
        params: {NodeField.mean: 0, NodeField.precision: 1},
      ),
      ScalarNode('team$r', kind: NodeKind.continuousState, params: outPrec),
      ScalarNode(
        'opp$r',
        kind: NodeKind.continuousState,
        params: {NodeField.mean: 0, NodeField.precision: 1},
      ),
      ScalarNode('oppin$r', kind: NodeKind.continuousState, params: outPrec),
    ],
  ];
  final edges = <DocEdge>[
    const DocEdge(EdgeType.value, 'self', 'solo'),
    for (var r = 0; r < _blocks; r++) ...[
      if (credit) DocEdge(EdgeType.value, 'self', 'team$r', strength: 1 / 3),
      DocEdge(EdgeType.value, 'mates$r', 'team$r', strength: 2 / 3),
      DocEdge(EdgeType.value, 'opp$r', 'oppin$r'),
    ],
  ];

  final transforms = <DocTransform>[
    DocTransform('is_out', '(item < -0.5) * outcome_seen'),
    DocTransform('solo_seen', 'is_out * (joint == 0)'),
    DocTransform('solo_in', 'fill(y_solo, 0)'),
    DocTransform('team_in', 'fill(y_team, 0)'),
    DocTransform('opp_in', 'fill(y_opp, 0)'),
    DocTransform('yo', 'opp_in'),
    for (var r = 0; r < _blocks; r++)
      DocTransform('seen$r', 'is_out * (joint == 1) * (round == $r)'),
    DocTransform(
      'code',
      'where(item < -0.5, -1, where(item < 0.5, 0, 3 * round + item))',
    ),
    DocTransform(
      'yi',
      'where(item > 2.5, opp_in, where(joint == 1, team_in, solo_in))',
    ),
    // Ratings of a trial whose outcome wasn't recorded aren't scored.
    DocTransform(
      'rating_scored',
      'where((item > -0.5) * (outcome_seen == 1), rating, 0 / 0)',
    ),
  ];

  final inputs = <DocInput>[
    DocInput(
      'solo',
      node: 'solo',
      columns: ['solo_in'],
      observedColumn: 'solo_seen',
    ),
    for (var r = 0; r < _blocks; r++) ...[
      DocInput(
        'team$r',
        node: 'team$r',
        columns: ['team_in'],
        observedColumn: 'seen$r',
      ),
      DocInput(
        'oppin$r',
        node: 'oppin$r',
        columns: ['opp_in'],
        observedColumn: 'seen$r',
      ),
    ],
  ];

  final readBeliefs = <String, Object?>{
    if (beliefs) ...{
      'self': {'node': 'self', 'field': 'mean'},
      for (var r = 0; r < _blocks; r++) ...{
        'mates$r': {'node': 'mates$r', 'field': 'mean'},
        'opp$r': {'node': 'opp$r', 'field': 'mean'},
      },
    },
  };
  final groups = ['self', 'team', 'opp'];
  final readoutParams = <String, double>{
    for (final a in ['a_solo', 'a_tself', 'a_team', 'a_opp']) a: 4.0,
    if (outcome)
      for (final g in groups) 'wy_$g': 0.5,
    if (beliefs)
      for (final g in groups) 'wb_$g': 0.5,
    if (compare) 'wc': 0.0,
    // The team belief's self weight: the coupling self -> team_r.
    if (beliefs && credit) 'credit': 1 / 3,
    'rating_prec': 1.0,
  };

  return ModelDocument(
    name: 'risetogether-eval-$variant${fixZeta == null ? '' : '-zeta$fixZeta'}',
    network: NetworkDocument(nodes: nodes, edges: edges),
    inputs: inputs,
    response: DocResponse(
      'rating',
      readout: {
        'type': 'ExprReadout',
        'kind': 'gaussian',
        'gaussian': {'mean': meanExpr, 'precision': 'rating_prec'},
        'beliefs': readBeliefs,
        'parameters': readoutParams,
        'covariates': ['code', if (outcome) 'yi', if (compare) 'yo'],
      },
      columns: ['rating_scored'],
    ),
    parameters: [
      if (beliefs) ...[
        _p('omega_self', [
          nodeTarget('self', NodeField.tonicVolatility),
        ], _evalPriors.omegaSelf),
        _p('omega_other', [
          for (var r = 0; r < _blocks; r++) ...[
            nodeTarget('mates$r', NodeField.tonicVolatility),
            nodeTarget('opp$r', NodeField.tonicVolatility),
          ],
        ], _evalPriors.omegaOther),
        if (credit)
          _p('credit', [
            for (var r = 0; r < _blocks; r++)
              couplingTarget(EdgeType.value, 'self', 'team$r'),
            responseTarget('credit'),
          ], _evalPriors.credit),
        if (fixZeta == null)
          _p('zeta', [
            nodeTarget('solo', NodeField.precision),
            for (var r = 0; r < _blocks; r++) ...[
              nodeTarget('team$r', NodeField.precision),
              nodeTarget('oppin$r', NodeField.precision),
            ],
          ], _evalPriors.zeta),
      ],
      for (final a in ['a_solo', 'a_tself', 'a_team', 'a_opp'])
        _p(a, [responseTarget(a)], _evalPriors.a),
      if (outcome)
        for (final g in groups)
          _p('wy_$g', [responseTarget('wy_$g')], _evalPriors.w),
      if (beliefs)
        for (final g in groups)
          _p('wb_$g', [responseTarget('wb_$g')], _evalPriors.w),
      if (compare) _p('wc', [responseTarget('wc')], _evalPriors.w),
      _p('rating_prec', [
        responseTarget('rating_prec'),
      ], _evalPriors.ratingPrec),
    ],
    transforms: transforms,
    outputs: [
      const DocOutput('mu_self', node: 'self', field: 'mean'),
      for (var r = 0; r < _blocks; r++) ...[
        DocOutput('mu_mates$r', node: 'mates$r', field: 'mean'),
        DocOutput('mu_opp$r', node: 'opp$r', field: 'mean'),
        DocOutput('pe_team$r', node: 'team$r', field: 'value_prediction_error'),
      ],
      const DocOutput('pi_self', node: 'self', field: 'precision'),
    ],
    data: DocData(participantColumn: 'participant_id', timeColumn: 'time'),
  );
}
