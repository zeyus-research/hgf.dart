// RiseTogether partner model: does a player keep a belief about how
// strongly their current team-mates correct the ball, and adjust their own
// corrections to it?
//
// Data: RiseTogether-analysis `export_hgf.py --kind window` (one
// `*_desc-hgfwin_events.tsv` per participant; columns in
// `src/rt_analyses/methods/hgf_window_export.py`). Plan: RiseTogether-analysis
// `docs/analysis-plan.md`, section 6.9.
//
// Clock: one step per 15 s window of joint play, time in minutes (the
// minutes between trials pass as time). Gains are standardised (SDs of
// all joint windows).
//
// Perception: one continuous node per block (new team-mates every block):
//
//   mates_r (omega_m, starts at N(0, 1)) --> matesin_r (the team-mates'
//   mean corrective gain in the window, precision 1)
//
// The input precision is fixed: with responses only, the learning rate
// depends on the ratio of omega_m to it, so only one of them can be fitted.
//
// Response: the player's own gain in the window ~ N(mean, 1 / prec),
//
//   mean = a + kappa * own previous window + c_now * mates this window
//          + beta_speed * ball speed + gamma * belief
//
// - `belief`: the expected mean of mates_r before this window (what the
//   player expects of their team-mates from the windows so far). gamma < 0
//   is compensation: pushing less when the team-mates are expected to push
//   hard. The other terms absorb habit (kappa), the shared ball (c_now:
//   everyone corrects more when the ball needs it) and the ball's speed.
// - Variants: `none` (gamma = 0: no partner model), `lag1` (the team-mates'
//   previous window instead of a belief: a learning rate of 1), `belief`
//   (the HGF), `placebo` (the same HGF on the opposing team, who share no
//   physics with the player), `both` (belief and placebo). `own`,
//   `ownbelief`, `ownboth`: the same with the player's own gain tracked by
//   a node of its own (`own`, omega_own, read by kappa_own), which takes up
//   slow drifts in their style, so the beliefs about others must explain
//   more than that. `ownblock`: `ownbelief` with a gamma per block (roles
//   may change with practice or with the team); `owntrial`: plus
//   gamma_trial, a change of gamma across the trials of a block (centred:
//   gamma_b - gamma_trial in the first trial, gamma_b + gamma_trial in the
//   fifth).
//
// The readout reads per-window data (block, own previous gain, the
// team-mates' gain now, ball speed) as covariates.
import 'package:hgf/hgf.dart';
import 'package:hgf_fit/document.dart';
import 'package:hgf_fit/hgf_fit.dart';

/// The derivative's tables (`*_desc-hgfwin_events.tsv`).
const partnerDesc = 'hgfwin';

const partnerVariants = [
  'none',
  'lag1',
  'belief',
  'placebo',
  'both',
  'own',
  'ownbelief',
  'ownboth',
  'ownblock',
  'owntrial',
];

const _blocks = 3;

const _partnerPriors = (
  omega: Normal(-1, 2), // log variance per minute of the team-mates' gain
  a: Normal(0, 1),
  w: Normal(0, 1),
  prec: LogNormal(0, 1),
);

Map<String, Object?> _p(String name, List<DocTarget> targets, Prior prior) => {
  'name': name,
  'targets': targets,
  'prior': prior.toJson(),
  'transform': prior.defaultTransform.toJson(),
};

/// The belief nodes of one kind of other ([who]: `mates` or `opp`), one per
/// block, learning from the column [column].
({
  List<ScalarNode> nodes,
  List<DocEdge> edges,
  List<DocInput> inputs,
  List<DocTransform> transforms,
})
_others(String who, String column) => (
  nodes: [
    for (var r = 0; r < _blocks; r++) ...[
      ScalarNode(
        '$who$r',
        kind: NodeKind.continuousState,
        params: {NodeField.mean: 0, NodeField.precision: 1},
      ),
      ScalarNode(
        '${who}in$r',
        kind: NodeKind.continuousState,
        params: {NodeField.precision: 1},
      ),
    ],
  ],
  edges: [
    for (var r = 0; r < _blocks; r++)
      DocEdge(EdgeType.value, '$who$r', '${who}in$r'),
  ],
  inputs: [
    for (var r = 0; r < _blocks; r++)
      DocInput(
        '${who}in$r',
        node: '${who}in$r',
        columns: ['${who}_in'],
        observedColumn: '${who}_seen$r',
      ),
  ],
  transforms: [
    DocTransform('${who}_in', 'fill($column, 0)'),
    for (var r = 0; r < _blocks; r++)
      DocTransform('${who}_seen$r', '(round == $r) * (missing($column) == 0)'),
  ],
);

/// The belief about [who] in the current block, as an expression.
String _current(String who) =>
    'where(code < 0.5, ${who}0, where(code < 1.5, ${who}1, ${who}2))';

ModelDocument partner(String variant) {
  if (!partnerVariants.contains(variant)) {
    throw ArgumentError.value(variant, 'variant');
  }
  final mates = const {
    'belief',
    'both',
    'ownbelief',
    'ownboth',
    'ownblock',
    'owntrial',
  }.contains(variant);
  final lag1 = variant == 'lag1';
  // gamma per block (roles may change with practice and with the team),
  // and (owntrial) a change of gamma across the trials of a block (getting
  // to know these team-mates).
  final perBlock = variant == 'ownblock' || variant == 'owntrial';
  final trend = variant == 'owntrial';
  final pts = [
    'code',
    'prev',
    'now',
    'speed_now',
    if (lag1) 'mprev',
    if (trend) 'tc',
  ];
  final opp = const {'placebo', 'both', 'ownboth'}.contains(variant);
  // The player's own gain tracked by an HGF too (one node, all blocks):
  // their slow drifts, so that the beliefs about others must explain more.
  final own = variant.startsWith('own');
  final m = _others('mates', 'mates_z'), o = _others('opp', 'opp_z');

  final terms = [
    'a',
    'kappa * prev',
    'c_now * now',
    'beta_speed * speed_now',
    if (lag1) 'gamma * mprev',
    if (mates && !perBlock) 'gamma * ${_current('mates')}',
    if (perBlock)
      'where(code < 0.5, gamma0 * mates0, '
          'where(code < 1.5, gamma1 * mates1, gamma2 * mates2))',
    if (trend) 'gamma_trial * tc * ${_current('mates')}',
    if (opp) 'gamma_opp * ${_current('opp')}',
    if (own) 'kappa_own * own',
  ];
  final beliefs = <String, Object?>{
    if (mates)
      for (var r = 0; r < _blocks; r++)
        'mates$r': {'node': 'mates$r', 'field': 'expected_mean'},
    if (opp)
      for (var r = 0; r < _blocks; r++)
        'opp$r': {'node': 'opp$r', 'field': 'expected_mean'},
    if (own) 'own': {'node': 'own', 'field': 'expected_mean'},
  };
  final readoutParams = <String, double>{
    'a': 0,
    'kappa': 0.3,
    'c_now': 0.2,
    'beta_speed': 0,
    if ((mates && !perBlock) || lag1) 'gamma': 0,
    if (perBlock)
      for (var r = 0; r < _blocks; r++) 'gamma$r': 0,
    if (trend) 'gamma_trial': 0,
    if (opp) 'gamma_opp': 0,
    if (own) 'kappa_own': 0.5,
    'prec': 1,
  };

  return ModelDocument(
    name: 'risetogether-partner-$variant',
    network: NetworkDocument(
      nodes: [
        if (mates) ...m.nodes,
        if (opp) ...o.nodes,
        if (own) ...[
          ScalarNode(
            'own',
            kind: NodeKind.continuousState,
            params: {NodeField.mean: 0, NodeField.precision: 1},
          ),
          ScalarNode(
            'ownin',
            kind: NodeKind.continuousState,
            params: {NodeField.precision: 1},
          ),
        ],
      ],
      edges: [
        if (mates) ...m.edges,
        if (opp) ...o.edges,
        if (own) const DocEdge(EdgeType.value, 'own', 'ownin'),
      ],
    ),
    inputs: [
      if (mates) ...m.inputs,
      if (opp) ...o.inputs,
      if (own)
        DocInput(
          'ownin',
          node: 'ownin',
          columns: ['own_in'],
          observedColumn: 'own_seen',
        ),
    ],
    response: DocResponse(
      'gain',
      readout: {
        'type': 'ExprReadout',
        'kind': 'gaussian',
        'gaussian': {'mean': terms.join(' + '), 'precision': 'prec'},
        'beliefs': beliefs,
        'parameters': readoutParams,
        'covariates': pts,
      },
      columns: ['gain_scored'],
    ),
    parameters: [
      if (mates)
        _p('omega_m', [
          for (var r = 0; r < _blocks; r++)
            nodeTarget('mates$r', NodeField.tonicVolatility),
        ], _partnerPriors.omega),
      if (opp)
        _p('omega_o', [
          for (var r = 0; r < _blocks; r++)
            nodeTarget('opp$r', NodeField.tonicVolatility),
        ], _partnerPriors.omega),
      if (own)
        _p('omega_own', [
          nodeTarget('own', NodeField.tonicVolatility),
        ], _partnerPriors.omega),
      _p('a', [responseTarget('a')], _partnerPriors.a),
      for (final w in [
        'kappa',
        'c_now',
        'beta_speed',
        if ((mates && !perBlock) || lag1) 'gamma',
        if (perBlock)
          for (var r = 0; r < _blocks; r++) 'gamma$r',
        if (trend) 'gamma_trial',
        if (opp) 'gamma_opp',
        if (own) 'kappa_own',
      ])
        _p(w, [responseTarget(w)], _partnerPriors.w),
      _p('prec', [responseTarget('prec')], _partnerPriors.prec),
    ],
    transforms: [
      if (mates) ...m.transforms,
      if (opp) ...o.transforms,
      // The readout's covariates (data columns it reads on each window).
      DocTransform('code', 'round'),
      DocTransform('prev', 'fill(prev_gain_z, 0)'),
      DocTransform('own_in', 'fill(gain_z, 0)'),
      DocTransform('own_seen', 'missing(gain_z) == 0'),
      DocTransform('now', 'fill(mates_z, 0)'),
      DocTransform('speed_now', 'fill(speed_z, 0)'),
      // The trial within the block, centred: -1 first, +1 fifth.
      DocTransform('tc', '(trial - 2) / 2'),
      // The team-mates' previous window, within the trial (lag1 only).
      DocTransform('mprev', 'where(window > 0.5, fill(lag(mates_z, 1), 0), 0)'),
      // Scored where the player and both team-mates have a gain.
      DocTransform(
        'gain_scored',
        'where((missing(gain_z) == 0) * (missing(mates_z) == 0), '
            'gain_z, 0 / 0)',
      ),
    ],
    outputs: [
      if (mates)
        for (var r = 0; r < _blocks; r++)
          DocOutput('mu_hat_mates$r', node: 'mates$r', field: 'expected_mean'),
    ],
    data: DocData(
      participantColumn: 'participant_id',
      timeColumn: 'time',
      steps: [FilterStep(Expr.parse("condition == 'joint'"))],
    ),
  );
}
