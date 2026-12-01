// RiseTogether: HGF models of ball-balancing presses, fitted on the
// experiment's BIDS derivative (`export_hgf.py` in RiseTogether-analysis:
// one 20 Hz `*_desc-hgf20hz_events.tsv` per participant).
//
//   dart run example/risetogether/risetogether.dart <derivative root> \
//       [--model m1|m2] [--variant free|fixed|pw|perc] [--cue vel|tilt] \
//       [--condition individual|joint] [--sessions 1,2] [--recover k] \
//       [--group] [--out dir] [--emit] [--outputs]
//
// The models are fixed in RiseTogether-analysis/docs/analysis-plan.md,
// section 6. In short:
//
// - Perception (M1): a cue through a 2-level continuous HGF: `cue`
//   (input, perceptual precision zeta) <- `cue_v` (x1, omega1) <- `vol`
//   (x2, omega2); the ball's position (`pos` <- `pos_v`) tracked precisely.
//   The cue (--cue) is the ball's velocity along the paddle (half-widths/s),
//   or the paddle's tilt 300 ms before the response (the delay at which
//   presses follow the tilt best). Inputs are unobserved while input is
//   locked (the ball is being reset).
// - How volatility reaches the choices (--variant): free, fixed perceptual
//   precision, precision-weighted values, or perception only (see
//   `variants`). --recover runs a parameter-recovery study.
// - Responses: left / none / right at every 20 Hz step, recoded to the
//   push (left and right swapped inside a control-reversal zone): a softmax
//   on `beta_c * mu_hat_cue + beta_x * mu_hat_pos` for right, its negative
//   plus a bias for left, a bias for none, and one-back stickiness kappa.
//   Presses correct the ball's motion (a right press when it drifts right),
//   so beta_c > 0. Locked steps have no response.
// - M2 (joint only): M1 plus the team-mates' mean push as a third input
//   (`mates` <- `mates_v`), weighted by gamma.
// - One subject is one participant's trials of one condition in time order;
//   the minutes between trials are time steps like any other, so the
//   ball's belief is reset by the prediction variance growing over them
//   while the volatility belief carries over.
//
// Writes to --out (default `<root>/../hgf-fits/<model>-<condition>`):
// `document.json` (open it in the playground), `estimates.csv` (one row per
// participant: MAP or empirical-Bayes estimates, Laplace sds) and, with
// --outputs, `outputs.csv` (per step: prediction errors, surprise; for EEG).
// --emit also writes the merged `data.csv` and the document's generated Dart
// and pyhgf/PyMC scripts on it (the parity check).
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:hgf/hgf.dart';
import 'package:hgf_fit/codegen.dart';
import 'package:hgf_fit/document.dart';
import 'package:hgf_fit/hgf_fit.dart';
import 'package:hgf_gpu/hgf_gpu.dart';
import 'package:hgf_gpu/native.dart';
import 'package:risetogether_example/evaluation.dart';
import 'package:risetogether_example/partner.dart';

const usage = '''
Usage: dart run example/risetogether/risetogether.dart <derivative root> [options]

  --model m1|m2|eval|partner  perceptual model (default m1; m2 is joint only;
                              partner: a belief about the team-mates' corrections
                              on the desc-hgfwin derivative, lib/partner.dart;
                              eval: beliefs from trial outcomes, read out by
                              the ratings, on the desc-hgftrial derivative;
                              see lib/evaluation.dart)
  --variant free|fixed|pw|perc  how volatility reaches the choices (default free;
                              eval: outcome|outcomecmp|belief|both|nocredit|
                              compare|comparenocredit or letters ybcn, default both;
                              partner: none|lag1|belief|placebo|both, default belief)
  --workers <n>               isolates for the fits (default: every core; 0: this one)
  --runner pool|gpu           where the passes run (default pool)
  --nuts                      also sample the posterior by NUTS from the MAP
  --chains <n>, --warmup <n>, --draws <n>   NUTS settings (default 4, 500, 500)
  --max-depth <d>             NUTS maximum tree depth: at most 2^d leapfrog
                              steps per transition (default 10)
  --recover-group <r>         (with --group) population recovery: r simulated
                              datasets from known populations, refitted by
                              empirical Bayes (recovery_group.csv)
  --fix-omega1 <v>            fix the cue's tonic volatility at v
  --fix-zeta <v>              (eval) fix the outcome precision at v
  --drift                     a drift (value) parent on the cue: the filter extrapolates
  --cue vel|tilt              what the HGF tracks: ball velocity, or the paddle's
                              tilt 300 ms before the response (default vel)
  --recover <k>               parameter recovery: k simulated agents per participant
                              around their MAP fit, refitted (recovery.csv)
  --condition individual|joint  which trials (default joint)
  --sessions 1,2,...          rt_session_id of participants.tsv (default all)
  --group                     empirical Bayes over participants (default: each alone)
  --shared a,b,...            (with --group --nuts) these parameters take one value
                              for everyone; the rest stay pooled. Skips empirical
                              Bayes, which can't share parameters
  --out <dir>                 where results go
  --outputs                   also write per-step trajectories (outputs.csv)
  --emit                      also write data.csv and the generated Dart/Python scripts
''';

/// The derivative's events tables, one per participant.
const desc = 'hgf20hz';

Never _fail(String m) {
  stderr
    ..writeln(m)
    ..writeln()
    ..write(usage);
  exit(64);
}

/// A parameter of the document, as `FitCodec` JSON (nodes by address).
Map<String, Object?> _param(
  String name,
  Map<String, Object?> target,
  Prior prior,
) => {
  'name': name,
  'targets': [target],
  'prior': prior.toJson(),
  'transform': prior.defaultTransform.toJson(),
};

Map<String, Object?> _node(String node, String field) => {
  'type': 'node',
  'node': node,
  'field': field,
};

Map<String, Object?> _response(String name) => {
  'type': 'response',
  'name': name,
};

/// The data pipeline both models share: the push actually made (0 left,
/// 1 none, 2 right; left and right swapped inside a reversal zone, missing
/// while locked), the inputs and whether they were seen.
List<DocTransform> _transforms(String cue) => [
  // In control: not locked, and not in the last [preLossS] s before the
  // ball is lost (control has broken down by then: presses decouple from
  // the tilt, r 0.5 -> 0.15-0.3). Those steps are still seen, not scored.
  DocTransform(
    'in_control',
    '(locked == 0) * ((missing(to_loss) + (fill(to_loss, 0) >= $preLossS)) > 0)',
  ),
  DocTransform(
    'push',
    'where(in_control == 0, 0 / 0, '
        'where(reversed == 1, 1 - press_sign, press_sign + 1))',
  ),
  DocTransform('seen_pos', '(locked == 0) * (missing(offset) == 0)'),
  DocTransform('pos_in', 'fill(offset, 0)'),
  ...switch (cue) {
    'vel' => [
      DocTransform('seen_cue', '(locked == 0) * (missing(velocity) == 0)'),
      DocTransform('cue_in', 'fill(velocity, 0)'),
    ],
    // The paddle's tilt [tiltLag] steps back (the reaction delay), scaled to
    // about the velocity's spread; unseen where the lag reaches into a lock
    // or another trial.
    _ => [
      DocTransform('tilt', '$tiltScale * lag(angle, $tiltLag)'),
      DocTransform(
        'seen_cue',
        '(locked == 0) * (lag(locked, $tiltLag) == 0) * '
            '(onset - lag(onset, $tiltLag) < ${(tiltLag + 0.5) * 0.05}) * '
            '(missing(tilt) == 0)',
      ),
      DocTransform('cue_in', 'fill(tilt, 0)'),
    ],
  },
];

/// The tilt cue: the stored paddle angle (screen coordinates: up is the
/// paddle tipping clockwise, its right end down, so the ball will roll
/// right) [tiltLag] grid steps (50 ms each) before the response, times
/// [tiltScale]. Presses correlate best with the angle 300 ms earlier
/// (r = 0.50 individual, 0.45 joint), above velocity at any lag.
const tiltLag = 6;

/// Responses this close to a loss (s) are not scored; see `in_control`.
const preLossS = 2.0;
const tiltScale = 20.0;
const cues = ['vel', 'tilt'];

DocData _data(String condition) => DocData(
  participantColumn: 'participant_id',
  timeColumn: 'onset',
  groupColumn: 'team',
  steps: [FilterStep(Expr.parse("condition == '$condition'"))],
);

/// Priors, on the scales of the data: velocity in half-widths per second
/// (sd about 0.4-0.5), time in seconds.
const _priors = (
  omega1: Normal(-1, 2), // velocity's log variance rate per second
  omega2: Normal(-4, 2), // the volatility's
  omegaD: Normal(-2, 2), // the drift's (the cue's rate of change)
  zeta: LogNormal(3, 1.5), // perceptual precision of velocity (sd ~0.2)
  betaC: Normal(0, 3), // weight of the predicted velocity
  betaX: Normal(0, 3), // weight of the predicted position
  gamma: Normal(0, 3), // weight of the team-mates' predicted push (M2)
  kappa: Normal(2, 2), // one-back stickiness
  bias: Normal(0, 2),
);

/// Structural options of the perceptual model.
///
/// - [omega1]: fix the cue's tonic volatility at this value instead of
///   fitting it (it is not identified from the choices; plan 6.3).
/// - [drift]: give the cue's state a value parent (`drift`, tonic
///   volatility `omega_d`): its mean is a drift rate, so the prediction
///   extrapolates (`mu_hat = mu + dt * mu_drift`). For velocity, the drift
///   plays the role of the acceleration the tilt causes: a filter that
///   predicts where the velocity is going.
typedef Structure = ({double? omega1, bool drift});

const Structure plain = (omega1: null, drift: false);

/// The perceptual precision of velocity when it is fixed (variant `fixed`):
/// sd 0.1 half-widths/s, about a fifth of the velocity's sd in play.
const zetaFixed = 100.0;

/// How the ball's volatility can reach the choices (see the plan, 6.3):
///
/// - `free`: perceptual precision zeta fitted; values read mu_hat.
/// - `fixed`: zeta fixed at [zetaFixed], so omega1 sets the learning rate.
/// - `pw`: zeta fitted, values precision-weighted: mu_hat * sqrt(pi_hat).
///   beta_c and zeta trade off along a ridge (pi_hat scales with zeta).
/// - `pwfix`: `pw` with zeta fixed at [zetaFixed]: beta_c carries the
///   scale, and only how pi_hat varies over time (the volatility belief)
///   is left to inform omega2.
///   (the predicted velocity in units of its own uncertainty).
/// - `perc`: no responses: the HGF fitted to the ball's velocity alone
///   (pyhgf's total Gaussian surprise); omega1, omega2, zeta.
const variants = ['free', 'fixed', 'pw', 'pwfix', 'perc'];

bool _zetaFixed(String variant) => variant == 'fixed' || variant == 'pwfix';
bool _weighted(String variant) => variant == 'pw' || variant == 'pwfix';

/// The value of "push right" (left is its negative): beliefs times weights.
String _right(bool social, String variant) =>
    '${_weighted(variant) ? 'beta_c * cue * sqrt(pi_cue)' : 'beta_c * cue'}'
    ' + beta_x * pos${social ? ' + gamma * mates' : ''}';

ModelDocument _model(
  String name,
  String condition, {
  required bool social,
  String variant = 'free',
  String cue = 'vel',
  Structure structure = plain,
}) {
  String opt(int k, String value) => '$value + where(previous == $k, kappa, 0)';
  return ModelDocument(
    name: name,
    network: NetworkDocument(
      nodes: [
        _cueNode(variant),
        ScalarNode(
          'cue_v',
          kind: NodeKind.continuousState,
          params: {NodeField.tonicVolatility: ?structure.omega1},
        ),
        ScalarNode('vol', kind: NodeKind.continuousState),
        if (structure.drift)
          ScalarNode('drift', kind: NodeKind.continuousState),
        ScalarNode('pos', kind: NodeKind.continuousState),
        ScalarNode(
          'pos_v',
          kind: NodeKind.continuousState,
          params: {NodeField.tonicVolatility: 0},
        ),
        if (social) ...[
          ScalarNode('mates', kind: NodeKind.continuousState),
          ScalarNode('mates_v', kind: NodeKind.continuousState),
        ],
      ],
      edges: [
        const DocEdge(EdgeType.value, 'cue_v', 'cue'),
        const DocEdge(EdgeType.volatility, 'vol', 'cue_v'),
        if (structure.drift) const DocEdge(EdgeType.value, 'drift', 'cue_v'),
        const DocEdge(EdgeType.value, 'pos_v', 'pos'),
        if (social) const DocEdge(EdgeType.value, 'mates_v', 'mates'),
      ],
    ),
    inputs: [
      DocInput(
        'cue',
        node: 'cue',
        columns: ['cue_in'],
        observedColumn: 'seen_cue',
      ),
      DocInput(
        'pos',
        node: 'pos',
        columns: ['pos_in'],
        observedColumn: 'seen_pos',
      ),
      if (social)
        DocInput(
          'mates',
          node: 'mates',
          columns: ['mates_in'],
          observedColumn: 'seen_pos',
        ),
    ],
    response: DocResponse(
      'push',
      readout: {
        'type': 'ExprReadout',
        'kind': 'choice',
        'options': [
          opt(0, '-(${_right(social, variant)}) + bias_left'),
          opt(1, 'bias_none'),
          opt(2, _right(social, variant)),
        ],
        'beliefs': {
          'cue': {'node': 'cue_v', 'field': 'expected_mean'},
          'pos': {'node': 'pos_v', 'field': 'expected_mean'},
          if (_weighted(variant))
            'pi_cue': {'node': 'cue_v', 'field': 'expected_precision'},
          if (social) 'mates': {'node': 'mates_v', 'field': 'expected_mean'},
        },
        'parameters': {
          'beta_c': 2.0,
          'beta_x': 1.0,
          if (social) 'gamma': 0.0,
          'kappa': 2.0,
          'bias_left': 0.0,
          'bias_none': 0.0,
        },
      },
      columns: ['push'],
      options: ['left', 'none', 'right'],
    ),
    parameters: [
      if (structure.omega1 == null)
        _param('omega1', _node('cue_v', 'tonic_volatility'), _priors.omega1),
      _param('omega2', _node('vol', 'tonic_volatility'), _priors.omega2),
      if (structure.drift)
        _param('omega_d', _node('drift', 'tonic_volatility'), _priors.omegaD),
      if (!_zetaFixed(variant))
        _param('zeta', _node('cue', 'precision'), _priors.zeta),
      _param('beta_c', _response('beta_c'), _priors.betaC),
      _param('beta_x', _response('beta_x'), _priors.betaX),
      if (social) _param('gamma', _response('gamma'), _priors.gamma),
      _param('kappa', _response('kappa'), _priors.kappa),
      _param('bias_left', _response('bias_left'), _priors.bias),
      _param('bias_none', _response('bias_none'), _priors.bias),
    ],
    transforms: [
      ..._transforms(cue),
      if (social) ...[
        // The team-mates' pushes, -1 left .. +1 right (locked: 0).
        DocTransform('push_sign', 'fill(push, 1) - 1'),
        DocTransform('mates_in', 'fill(mates_mean(push_sign), 0)'),
      ],
    ],
    outputs: [
      ..._cueOutputs,
      if (social)
        const DocOutput(
          'mu_hat_mates',
          node: 'mates_v',
          field: 'expected_mean',
        ),
    ],
    data: _data(condition),
  );
}

ScalarNode _cueNode(String variant) => ScalarNode(
  'cue',
  kind: NodeKind.continuousState,
  params: {if (_zetaFixed(variant)) NodeField.precision: zetaFixed},
);

const _cueOutputs = [
  DocOutput('mu_hat_cue', node: 'cue_v', field: 'expected_mean'),
  DocOutput('pe_cue', node: 'cue_v', field: 'value_prediction_error'),
  DocOutput('pi_hat_cue', node: 'cue_v', field: 'expected_precision'),
  DocOutput('pe_vol', node: 'vol', field: 'volatility_prediction_error'),
  DocOutput('mu_vol', node: 'vol', field: 'mean'),
  DocOutput('surprise_cue', node: 'cue', field: 'surprise'),
];

/// M1: the ball (its velocity through an HGF, its position tracked).
ModelDocument m1(
  String condition, [
  String variant = 'free',
  String cue = 'vel',
  Structure structure = plain,
]) => variant == 'perc'
    ? _perception(condition, cue)
    : _model(
        'risetogether-m1-$cue-$variant-$condition',
        condition,
        social: false,
        variant: variant,
        cue: cue,
        structure: structure,
      );

/// M2 (joint): M1 plus the team-mates' mean push, weighted by gamma.
ModelDocument m2(
  String condition, [
  String variant = 'free',
  String cue = 'vel',
  Structure structure = plain,
]) => _model(
  'risetogether-m2-$cue-$variant-$condition',
  condition,
  social: true,
  variant: variant,
  cue: cue,
  structure: structure,
);

/// The perception-only variant: M1's velocity HGF fitted to the ball's
/// velocity itself, no responses. Its parameters describe the ball as the
/// person's filter would have to track it; its trajectories are the EEG
/// regressors.
ModelDocument _perception(String condition, String cue) => ModelDocument(
  name: 'risetogether-m1-$cue-perc-$condition',
  network: NetworkDocument(
    nodes: [
      _cueNode('perc'),
      ScalarNode('cue_v', kind: NodeKind.continuousState),
      ScalarNode('vol', kind: NodeKind.continuousState),
    ],
    edges: const [
      DocEdge(EdgeType.value, 'cue_v', 'cue'),
      DocEdge(EdgeType.volatility, 'vol', 'cue_v'),
    ],
  ),
  inputs: [
    DocInput(
      'cue',
      node: 'cue',
      columns: ['cue_in'],
      observedColumn: 'seen_cue',
    ),
  ],
  response: DocResponse(
    'surprise',
    readout: {
      'type': 'ObservationSurprise',
      'function': 'TotalGaussianSurprise',
    },
  ),
  parameters: [
    _param('omega1', _node('cue_v', 'tonic_volatility'), _priors.omega1),
    _param('omega2', _node('vol', 'tonic_volatility'), _priors.omega2),
    _param('zeta', _node('cue', 'precision'), _priors.zeta),
  ],
  transforms: _transforms(cue),
  outputs: _cueOutputs,
  data: _data(condition),
);

/// Population of a pooled parameter: around its prior's centre. The
/// [shared] parameters take one value for everyone instead.
DocGroup _group(ModelDocument doc, [Set<String> shared = const {}]) => DocGroup(
  pooled: {
    for (final p in doc.parameters)
      if (!shared.contains(p['name']))
        p['name']! as String: DocPopulation.around(
          const FitCodec().decodePrior(p['prior']! as Map<String, Object?>),
        ),
  },
  shared: shared,
);

/// The derivative's tables of the chosen sessions, merged.
BidsMerge load(Directory root, Set<int>? sessions, {String tableDesc = desc}) {
  final participants = CsvData.parse(
    File('${root.path}/participants.tsv').readAsStringSync(),
  );
  final idCol = participants.header.indexOf('participant_id');
  final sesCol = participants.header.indexOf('rt_session_id');
  final wanted = {
    for (final r in participants.rows)
      if (sessions == null || sessions.contains(int.parse(r[sesCol]))) r[idCol],
  };
  final tables = <BidsTable>[];
  for (final f in root.listSync(recursive: true).whereType<File>()) {
    final rel = f.path.substring(root.path.length);
    if (!isBidsEvents(rel, datatype: 'beh') ||
        !rel.contains('desc-$tableDesc')) {
      continue;
    }
    if (!wanted.contains(bidsEntity(rel, 'sub'))) continue;
    tables.add((name: rel, table: CsvData.parse(f.readAsStringSync())));
  }
  if (tables.isEmpty) {
    _fail('No *_desc-${tableDesc}_events.tsv under ${root.path}');
  }
  return mergeBidsEvents(tables, participants: participants);
}

double _gauss(math.Random rng) {
  final u = 1 - rng.nextDouble(), v = rng.nextDouble();
  return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v);
}

/// Parameter recovery on the real inputs: for each fitted participant, [k]
/// agents with parameters drawn around the participant's MAP estimate
/// (`N(y, 0.5²)` on each parameter's unconstrained scale), their responses
/// simulated on the participant's own input sequence (for the
/// perception-only model, the velocity itself simulated from the HGF on the
/// participant's time steps), then fitted again by MAP + Laplace.
///
/// Writes `recovery.csv` (true and estimated values per agent) and prints,
/// per parameter, the correlation of true and estimated values on the
/// unconstrained scale, the mean error, the 95% interval coverage and how
/// far the estimates moved from the prior towards the truth.
Future<void> recover(
  PassRunner workers,
  CompiledDocument c,
  List<FitResult> fits,
  int k,
  math.Random rng,
  Directory out,
  void Function(String) lap, {
  NutsSettings? nuts,
  FitWorkers? polish,
}) async {
  final hgf = c.model!;
  final params = hgf.parameters;
  final names = hgf.names;
  final perception = hgf.response is ObservationSurprise;
  final yTrue = <List<double>>[], xTrue = <List<double>>[];
  final sims = <Subject>[];
  for (final f in fits) {
    for (var r = 0; r < k; r++) {
      final y = [
        for (var j = 0; j < names.length; j++) f.y[j] + 0.5 * _gauss(rng),
      ];
      final x = [
        for (var j = 0; j < names.length; j++)
          params[j].transform.toConstrained(y[j]),
      ];
      yTrue.add(y);
      xTrue.add(x);
      final id = '${f.subject.id}#$r';
      if (perception) {
        final s = f.subject, n = s.timeSteps!.length;
        final obs = Float64List(n);
        c
            .networkAt(x)
            .sample(
              n,
              random: rng,
              timeSteps: s.timeSteps,
              record: false,
              observations: obs,
            );
        sims.add(Subject(inputs: obs, timeSteps: s.timeSteps, id: id));
      } else {
        final s = c.simulate([f.subject], rng, x: [x]).single;
        // No response where the participant had none (locked steps).
        final real = f.subject.responses!,
            resp = Float64List.fromList(s.responses!);
        for (var t = 0; t < resp.length; t++) {
          if (real[t].isNaN) resp[t] = double.nan;
        }
        sims.add(
          Subject(
            inputs: s.inputs,
            observed: s.observed,
            timeSteps: s.timeSteps,
            responses: resp,
            covariates: f.subject.covariates,
            id: id,
          ),
        );
      }
    }
  }
  lap('recovery: ${sims.length} agents simulated');
  var fit = await workers.fitMap(
    hgf,
    sims,
    restarts: 2,
    random: math.Random(11),
  );
  lap('recovery: MAP (${fit.passes} passes)');
  if (polish != null) {
    fit = await polish.fitMap(
      hgf,
      sims,
      start: [for (final r in fit.results) r.x.toList()],
    );
    lap('recovery: MAP polished on the CPU (${fit.passes} passes)');
  }
  final lp = await workers.laplace(hgf, fit);
  lap('recovery: Laplace');
  final lines = [
    _csvRow([
      'agent',
      for (final n in names) '${n}_true',
      for (final n in names) n,
      for (final n in names) '${n}_y_true',
      for (final n in names) '${n}_y',
      for (final n in names) '${n}_y_sd',
    ]),
  ];
  for (final (i, r) in fit.results.indexed) {
    lines.add(
      _csvRow([
        r.subject.id,
        ...xTrue[i],
        ...r.x,
        ...yTrue[i],
        ...r.y,
        ...lp.results[i].unconstrainedStandardErrors,
      ]),
    );
  }
  File('${out.path}/recovery.csv').writeAsStringSync(lines.join('\n'));
  stdout.writeln('  MAP + Laplace (95% interval: estimate ± 1.96 sd)');
  _recoveryTable(names, yTrue, [
    for (final (i, r) in fit.results.indexed)
      (
        y: r.y.toList(),
        covered: [
          for (var j = 0; j < names.length; j++)
            (r.y[j] - yTrue[i][j]).abs() <=
                1.96 * lp.results[i].unconstrainedStandardErrors[j],
        ],
      ),
  ]);
  if (nuts == null) return;
  final (progress, ticker) = _progress('recovery NUTS');
  final post = await workers.sampleNuts(
    hgf,
    sims,
    sampler: Nuts(maxTreeDepth: nuts.maxDepth),
    chains: nuts.chains,
    warmup: nuts.warmup,
    draws: nuts.draws,
    start: [for (final r in fit.results) r.x.toList()],
    progress: progress,
  );
  ticker.cancel();
  lap('recovery: NUTS (${post.passes} passes)');
  final rhat = post.results.fold<double>(
    0,
    (m, d) => d.summary().fold(m, (m, s) => math.max(m, s.rhat)),
  );
  final div = post.results.fold<int>(0, (n, d) => n + d.divergences);
  final deep = post.results.fold<int>(
    0,
    (n, d) => n + d.maxDepthHits(nuts.maxDepth),
  );
  stdout.writeln(
    '  NUTS (posterior median; 95% interval: 2.5-97.5% quantiles); '
    'max R-hat ${rhat.toStringAsFixed(3)}, $div divergences, '
    '$deep at max depth',
  );
  _recoveryTable(names, yTrue, [
    for (final (i, d) in post.results.indexed)
      (
        y: [
          for (var j = 0; j < names.length; j++)
            params[j].transform.toUnconstrained(d.quantile(j, 0.5)),
        ],
        covered: [
          for (var j = 0; j < names.length; j++)
            d.quantile(j, 0.025) <= xTrue[i][j] &&
                xTrue[i][j] <= d.quantile(j, 0.975),
        ],
      ),
  ]);
  _writeNuts(post, '${out.path}/recovery_nuts');
}

/// Population-level recovery: [r] simulated datasets. In each, every
/// pooled parameter's population mean is the empirical-Bayes estimate of
/// the real data moved by `N(0, 0.3²)`, its sd the estimated one; each
/// subject's parameters are drawn from those populations (unconstrained
/// scale), its responses simulated on its own inputs, and the dataset is
/// fitted again by empirical Bayes. Prints, per parameter, the true and
/// estimated population means across datasets.
Future<void> recoverPopulation(
  PassRunner workers,
  CompiledDocument c,
  List<Subject> subjects,
  EmpiricalBayesFit eb,
  int r,
  math.Random rng,
  Directory out,
  void Function(String) lap,
) async {
  final hgf = c.model!;
  final params = hgf.parameters, names = hgf.names;
  final lines = [
    _csvRow([
      'dataset',
      for (final n in names) ...[
        '${n}_mu_true',
        '${n}_mu',
        '${n}_sd_true',
        '${n}_sd',
      ],
    ]),
  ];
  final truth = <List<double>>[], est = <List<double>>[];
  for (var d = 0; d < r; d++) {
    final mu = <String, double>{}, sd = <String, double>{};
    for (final n in names) {
      final p = eb.populations[n];
      if (p == null) continue;
      mu[n] = p.mean + 0.3 * _gauss(rng);
      sd[n] = p.sd;
    }
    final xs = [
      for (final _ in subjects)
        [
          for (var j = 0; j < names.length; j++)
            params[j].transform.toConstrained(
              (mu[names[j]] ?? 0) + (sd[names[j]] ?? 0) * _gauss(rng),
            ),
        ],
    ];
    final sims = c.simulate(subjects, rng, x: xs);
    final masked = [
      for (final (i, s) in sims.indexed)
        () {
          final real = subjects[i].responses!;
          final resp = Float64List.fromList(s.responses!);
          for (var t = 0; t < resp.length; t++) {
            if (real[t].isNaN) resp[t] = double.nan;
          }
          return Subject(
            inputs: s.inputs,
            observed: s.observed,
            timeSteps: s.timeSteps,
            responses: resp,
            covariates: subjects[i].covariates,
            id: subjects[i].id,
          );
        }(),
    ];
    final fit = await workers.fitEmpiricalBayes(c.hierarchical!, masked);
    lap('population recovery: dataset ${d + 1}/$r');
    truth.add([for (final n in names) mu[n] ?? double.nan]);
    est.add([for (final n in names) fit.populations[n]?.mean ?? double.nan]);
    lines.add(
      _csvRow([
        d,
        for (final n in names) ...[
          mu[n],
          fit.populations[n]?.mean,
          sd[n],
          fit.populations[n]?.sd,
        ],
      ]),
    );
  }
  File('${out.path}/recovery_group.csv').writeAsStringSync(lines.join('\n'));
  stdout.writeln(
    '  population means (unconstrained scale), across $r datasets:',
  );
  stdout.writeln(
    '  ${'parameter'.padRight(10)}   r(true,est)  mean err  slope',
  );
  for (var j = 0; j < names.length; j++) {
    final t = [for (final v in truth) v[j]], e = [for (final v in est) v[j]];
    final n = t.length;
    final mt = t.fold(0.0, (a, b) => a + b) / n;
    final me = e.fold(0.0, (a, b) => a + b) / n;
    var sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (var i = 0; i < n; i++) {
      sxy += (t[i] - mt) * (e[i] - me);
      sxx += (t[i] - mt) * (t[i] - mt);
      syy += (e[i] - me) * (e[i] - me);
    }
    stdout.writeln(
      '  ${names[j].padRight(10)}   '
      '${(sxy / math.sqrt(sxx * syy)).toStringAsFixed(2).padLeft(11)}  '
      '${(me - mt).toStringAsFixed(3).padLeft(8)}  '
      '${(sxy / sxx).toStringAsFixed(2).padLeft(5)}',
    );
  }
}

/// NUTS settings (`--nuts`).
typedef NutsSettings = ({int chains, int warmup, int draws, int maxDepth});

/// Per parameter: r(true, estimate) and the slope of estimate on truth on
/// the unconstrained scale (1 recovered, 0 the data say nothing), the mean
/// error, and how often the 95% interval covered the truth.
void _recoveryTable(
  List<String> names,
  List<List<double>> yTrue,
  List<({List<double> y, List<bool> covered})> est,
) {
  stdout.writeln(
    '  ${'parameter'.padRight(10)}   r(true,est)  mean err  coverage95  slope',
  );
  for (var j = 0; j < names.length; j++) {
    final t = [for (final y in yTrue) y[j]];
    final e = [for (final r in est) r.y[j]];
    final n = t.length;
    double mean(List<double> v) => v.fold(0.0, (a, b) => a + b) / v.length;
    final mt = mean(t), me = mean(e);
    var sxy = 0.0, sxx = 0.0, syy = 0.0, err = 0.0;
    for (var i = 0; i < n; i++) {
      sxy += (t[i] - mt) * (e[i] - me);
      sxx += (t[i] - mt) * (t[i] - mt);
      syy += (e[i] - me) * (e[i] - me);
      err += e[i] - t[i];
    }
    final cover = est.where((r) => r.covered[j]).length;
    stdout.writeln(
      '  ${names[j].padRight(10)}   '
      '${(sxy / math.sqrt(sxx * syy)).toStringAsFixed(2).padLeft(11)}  '
      '${(err / n).toStringAsFixed(3).padLeft(8)}  '
      '${(cover / n).toStringAsFixed(2).padLeft(10)}  '
      '${(sxx > 0 ? sxy / sxx : double.nan).toStringAsFixed(2).padLeft(5)}',
    );
  }
}

/// `<base>_summary.csv` (per subject and parameter: mean, sd, 2.5 / 50 /
/// 97.5% quantiles, R-hat, bulk and tail ESS, divergences) and
/// `<base>_draws/<subject>.json` (ArviZ `from_dict`).
void _writeNuts(NutsFit post, String base) {
  final lines = [
    'participant_id,parameter,mean,sd,q2.5,median,q97.5,rhat,ess_bulk,'
        'ess_tail,divergences',
  ];
  final dir = Directory('${base}_draws')..createSync(recursive: true);
  for (final d in post.results) {
    final id = '${d.subject?.id}';
    for (final (j, s) in d.summary().indexed) {
      lines.add(
        _csvRow([
          id,
          s.name,
          s.mean,
          s.sd,
          d.quantile(j, 0.025),
          s.median,
          d.quantile(j, 0.975),
          s.rhat,
          s.essBulk,
          s.essTail,
          d.divergences,
        ]),
      );
    }
    File(
      '${dir.path}/${id.replaceAll('#', '_')}.json',
    ).writeAsStringSync(jsonEncode(d.toArviz()));
  }
  File('${base}_summary.csv').writeAsStringSync(lines.join('\n'));
}

String _csvRow(Iterable<Object?> cells) => cells
    .map((c) => c is double ? (c.isFinite ? '$c' : 'n/a') : '${c ?? 'n/a'}')
    .join(',');

Future<void> main(List<String> args) async {
  if (args.isEmpty || args.contains('-h') || args.contains('--help')) {
    stdout.write(usage);
    return;
  }
  String? rootPath, outPath;
  var model = 'm1', condition = 'joint';
  String? variantArg;
  var recoverK = 0;
  var cue = 'vel';
  int? workerCount;
  var runnerName = 'pool';
  NutsSettings? nuts;
  var chains = 4, warmup = 500, draws = 500, maxDepth = 10;
  double? fixOmega1, fixZeta;
  var drift = false;
  var recoverGroup = 0;
  Set<int>? sessions;
  var shared = <String>{};
  var group = false, outputs = false, emit = false;
  for (var i = 0; i < args.length; i++) {
    final a = args[i];
    String value() =>
        i + 1 < args.length ? args[++i] : _fail('$a needs a value');
    switch (a) {
      case '--model':
        model = value();
      case '--variant':
        variantArg = value();
      case '--workers':
        workerCount = int.parse(value());
      case '--cue':
        cue = value();
      case '--runner':
        runnerName = value();
      case '--nuts':
        nuts = (chains: 0, warmup: 0, draws: 0, maxDepth: 0);
      case '--chains':
        chains = int.parse(value());
      case '--warmup':
        warmup = int.parse(value());
      case '--draws':
        draws = int.parse(value());
      case '--max-depth':
        maxDepth = int.parse(value());
      case '--fix-omega1':
        fixOmega1 = double.parse(value());
      case '--fix-zeta':
        fixZeta = double.parse(value());
      case '--drift':
        drift = true;
      case '--recover-group':
        recoverGroup = int.parse(value());
      case '--recover':
        recoverK = int.parse(value());
      case '--condition':
        condition = value();
      case '--sessions':
        sessions = {for (final s in value().split(',')) int.parse(s)};
      case '--out':
        outPath = value();
      case '--group':
        group = true;
      case '--shared':
        shared = value().split(',').toSet();
      case '--outputs':
        outputs = true;
      case '--emit':
        emit = true;
      case final s when s.startsWith('-'):
        _fail('Unknown option $s');
      default:
        rootPath = a;
    }
  }
  if (rootPath == null) _fail('No derivative root');
  final evalModel = model == 'eval', partnerModel = model == 'partner';
  final variant =
      variantArg ??
      (evalModel
          ? 'both'
          : partnerModel
          ? 'belief'
          : 'free');
  if (evalModel && evalFlags(variant) == null) {
    _fail('Unknown eval --variant $variant');
  }
  if (partnerModel && !partnerVariants.contains(variant)) {
    _fail('Unknown partner --variant $variant');
  }
  if (!{'individual', 'joint'}.contains(condition)) _fail('Bad --condition');
  if (fixZeta != null && !evalModel) _fail('--fix-zeta is for --model eval');
  if (model == 'm2' && condition != 'joint') _fail('m2 is for joint trials');
  if (!evalModel && !partnerModel && !variants.contains(variant)) {
    _fail('Unknown --variant $variant');
  }
  if (!cues.contains(cue)) _fail('Unknown --cue $cue');
  if (model == 'm2' && variant == 'perc') _fail('perc is M1 only');
  if (group && recoverK > 0) _fail('--recover runs without --group');
  if (recoverGroup > 0 && !group) _fail('--recover-group needs --group');
  if (shared.isNotEmpty && (!group || nuts == null)) {
    _fail('--shared needs --group and --nuts');
  }
  if (shared.isNotEmpty && recoverGroup > 0) {
    _fail('--recover-group runs empirical Bayes: no --shared');
  }
  if (!{'pool', 'gpu'}.contains(runnerName)) _fail('Bad --runner');
  if (nuts != null) {
    nuts = (chains: chains, warmup: warmup, draws: draws, maxDepth: maxDepth);
  }
  final Structure structure = (omega1: fixOmega1, drift: drift);
  var doc = switch (model) {
    'm1' => m1(condition, variant, cue, structure),
    'm2' => m2(condition, variant, cue, structure),
    'eval' => evaluation(variant, fixZeta: fixZeta),
    'partner' => partner(variant),
    _ => _fail('Unknown --model $model'),
  };
  final unknown = shared.difference({
    for (final p in doc.parameters) p['name']! as String,
  });
  if (unknown.isNotEmpty) _fail('--shared: no parameter ${unknown.join(', ')}');
  if (group) doc = doc.copyWith(group: _group(doc, shared));
  final root = Directory(rootPath);
  final out = Directory(
    outPath ??
        '${root.parent.path}/hgf-fits/'
            '${evalModel || partnerModel ? '$model-$variant' : '$model-$cue-$variant-$condition'}',
  )..createSync(recursive: true);

  final sw = Stopwatch()..start();
  void lap(String what) {
    stdout.writeln('${what.padRight(44)} ${sw.elapsedMilliseconds} ms');
    sw.reset();
  }

  final merged = load(
    root,
    sessions,
    tableDesc: evalModel
        ? evalDesc
        : partnerModel
        ? partnerDesc
        : desc,
  );
  lap('load ${merged.participants.length} participants');
  final c = doc.compile();
  final subjects = c.subjects(merged.data);
  final steps = subjects.fold<int>(0, (n, s) => n + s.timeSteps!.length);
  lap('subjects: ${subjects.length}, $steps steps');
  File(
    '${out.path}/document.json',
  ).writeAsStringSync(const JsonEncoder.withIndent('  ').convert(doc.toJson()));

  final hgf = c.model!;
  final names = hgf.names;
  final rows = <List<Object?>>[];
  // Every pass split across a pool of isolates (bit-identical results).
  final pool = await FitWorkers.spawn(count: workerCount);
  // On the GPU, passes that need f64 (Laplace's Hessians, the reported
  // MAP values) still run on the pool.
  final PassRunner workers;
  if (runnerName == 'gpu') {
    final backend = WgpuBackend.create() ?? _fail('No wgpu adapter');
    stdout.writeln('GPU: ${backend.description}');
    // Native reads block without yielding to the event loop: yield now and
    // then so the progress timer fires and stdout is flushed.
    workers = GpuFitter(backend, cpu: pool)
      ..yieldInterval = const Duration(seconds: 1);
  } else {
    workers = pool;
  }
  if (group) {
    // Empirical Bayes can't share parameters: with --shared, NUTS only.
    EmpiricalBayesFit? eb;
    if (shared.isEmpty) {
      eb = await workers.fitEmpiricalBayes(c.hierarchical!, subjects);
      lap('empirical Bayes');
      for (final MapEntry(:key, :value) in eb.populations.entries) {
        stdout.writeln('  population $key: mean ${value.mean}, sd ${value.sd}');
      }
    }
    if (nuts case final n?) {
      final (progress, ticker) = _progress('hierarchical NUTS');
      final hf = await workers.sampleHierarchical(
        c.hierarchical!,
        subjects,
        sampler: Nuts(maxTreeDepth: n.maxDepth),
        chains: n.chains,
        warmup: n.warmup,
        draws: n.draws,
        progress: progress,
      );
      ticker.cancel();
      lap('hierarchical NUTS (${hf.passes} passes)');
      stdout.writeln(
        '  ${hf.divergences} divergences, '
        '${hf.draws.maxDepthHits(n.maxDepth)} at max depth',
      );
      File(
        '${out.path}/group_nuts.json',
      ).writeAsStringSync(jsonEncode(hf.toArviz()));
      final lines = [
        'parameter,group,mean,sd,q5,median,q95,rhat,ess_bulk,ess_tail',
      ];
      for (final name in names) {
        for (final g in shared.contains(name) ? ['shared'] : ['mu', 'sigma']) {
          final s = g == 'shared'
              ? hf.summary(name)
              : hf.summary(name, group: g);
          lines.add(
            _csvRow([
              name,
              g,
              s.mean,
              s.sd,
              s.q5,
              s.median,
              s.q95,
              s.rhat,
              s.essBulk,
              s.essTail,
            ]),
          );
          stdout.writeln(
            '  $name $g: ${s.median.toStringAsFixed(3)} '
            '[${s.q5.toStringAsFixed(3)}, ${s.q95.toStringAsFixed(3)}] '
            'R-hat ${s.rhat.toStringAsFixed(3)}, ESS ${s.essBulk.round()}',
          );
        }
      }
      File(
        '${out.path}/group_nuts_summary.csv',
      ).writeAsStringSync(lines.join('\n'));
      stdout.writeln('  ${hf.divergences} divergences');
      if (eb == null) {
        // Per participant: posterior means and sds (shared ones repeated).
        for (final (i, s) in subjects.indexed) {
          final sum = [
            for (final name in names)
              shared.contains(name)
                  ? hf.summary(name)
                  : hf.summary(name, subject: i),
          ];
          rows.add([
            s.id,
            for (final v in sum) v.mean,
            for (final v in sum) v.sd,
            double.nan,
            double.nan,
          ]);
        }
      }
    }
    if (recoverGroup > 0) {
      await recoverPopulation(
        workers,
        c,
        subjects,
        eb!,
        recoverGroup,
        math.Random(13),
        out,
        lap,
      );
    }
    for (final s in eb?.subjects ?? const <SubjectEstimate>[]) {
      final cov = s.covariance;
      rows.add([
        s.subject.id,
        for (var k = 0; k < names.length; k++) s.x[k],
        for (var k = 0; k < names.length; k++)
          cov == null ? double.nan : math.sqrt(cov[k * names.length + k]),
        s.negLogPosterior,
        s.logEvidence,
      ]);
    }
  } else {
    final fit = await workers.fitMap(
      hgf,
      subjects,
      restarts: 3,
      random: math.Random(1),
    );
    lap('MAP (${fit.passes} passes)');
    var map = fit;
    if (workers != pool) {
      // The GPU's f32 L-BFGS stops short on flat directions; finish in f64.
      map = await pool.fitMap(
        hgf,
        subjects,
        start: [for (final r in fit.results) r.x.toList()],
      );
      lap('MAP polished on the CPU (${map.passes} passes)');
    }
    final fit_ = map;
    final lap_ = await workers.laplace(hgf, fit_);
    lap('Laplace (log evidence ${lap_.logEvidence.toStringAsFixed(1)})');
    for (final (i, r) in fit_.results.indexed) {
      final iv = lap_.results[i];
      rows.add([
        r.subject.id,
        ...r.x,
        ...iv.standardErrors,
        r.negLogPosterior,
        iv.logEvidence,
      ]);
    }
    if (nuts case final n?) {
      final (progress, ticker) = _progress('NUTS');
      final post = await workers.sampleNuts(
        hgf,
        subjects,
        sampler: Nuts(maxTreeDepth: n.maxDepth),
        chains: n.chains,
        warmup: n.warmup,
        draws: n.draws,
        start: [for (final r in fit_.results) r.x.toList()],
        progress: progress,
      );
      ticker.cancel();
      lap('NUTS (${post.passes} passes)');
      _writeNuts(post, '${out.path}/nuts');
      for (final d in post.results) {
        stdout.writeln(
          '  ${d.subject?.id}: ${d.divergences} divergences, '
          '${d.maxDepthHits(n.maxDepth)} at max depth, '
          'max R-hat ${d.summary().map((s) => s.rhat).reduce(math.max).toStringAsFixed(3)}',
        );
      }
    }
    if (recoverK > 0) {
      await recover(
        workers,
        c,
        fit_.results,
        recoverK,
        math.Random(7),
        out,
        lap,
        nuts: nuts,
        polish: workers == pool ? null : pool,
      );
    }
  }
  File('${out.path}/estimates.csv').writeAsStringSync(
    [
      _csvRow([
        'participant_id',
        ...names,
        for (final n in names) '${n}_sd',
        'neg_log_posterior',
        'log_evidence',
      ]),
      for (final r in rows) _csvRow(r),
    ].join('\n'),
  );
  lap('estimates.csv');

  if (outputs) {
    final prepared = c.layout.prepared(merged.data);
    final byParticipant = c.layout.participantRows(prepared);
    final onsetCol = prepared.header.indexOf('onset');
    final sink = File('${out.path}/outputs.csv').openWrite();
    final outNames = [for (final o in doc.outputs) o.name];
    sink.writeln(_csvRow(['participant_id', 'onset', ...outNames]));
    for (final (i, s) in subjects.indexed) {
      final x = [
        for (var k = 0; k < names.length; k++) rows[i][1 + k]! as double,
      ];
      final o = c.outputs(c.filter(s, x));
      final t = s.timeSteps!;
      final at = byParticipant['${s.id}']!;
      for (var j = 0; j < t.length; j++) {
        sink.writeln(
          _csvRow([
            s.id,
            prepared.rows[at[j]][onsetCol],
            for (final n in outNames) o[n]![j],
          ]),
        );
      }
    }
    sink.close();
    lap('outputs.csv');
  }

  if (emit) {
    final dataFile = '${out.path}/data.csv';
    File(dataFile).writeAsStringSync(merged.data.toText());
    final spec = c.exportSpec(dataFile: dataFile);
    File('${out.path}/fit.dart').writeAsStringSync(DartExport(spec).script());
    File('${out.path}/fit.py').writeAsStringSync(PythonExport(spec).script());
    lap('data.csv, fit.dart, fit.py');
  }
  await pool.close();
  stdout.writeln('-> ${out.path}');
}

/// A [SamplingProgress] and a timer that prints it, with an ETA, every
/// [every]. The ETA assumes the remaining transitions cost what the done
/// ones did on average; warmup transitions are usually the dearer ones.
(SamplingProgress, Timer) _progress(
  String what, {
  Duration every = const Duration(minutes: 1),
}) {
  final progress = SamplingProgress();
  final clock = Stopwatch()..start();
  final timer = Timer.periodic(every, (_) {
    final f = progress.fraction;
    final s = clock.elapsed.inSeconds;
    final eta = f > 0 ? ((1 - f) / f * s / 60).round() : null;
    stdout.writeln(
      '  $what: ${progress.completed}/${progress.total} transitions '
      '(${(100 * f).toStringAsFixed(1)}%), ${s ~/ 60} min'
      '${eta == null ? '' : ', ~$eta min left'}',
    );
  });
  return (progress, timer);
}
