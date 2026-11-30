/// A model document whose `ExprReadout` reads covariates (data columns on
/// each trial): the subjects carry them, the CSV round-trips them, and the
/// Dart and Python scripts of every participant read them as hgf.dart does
/// (the Python ones need `tool/parity/.venv`).
@TestOn('vm')
library;

import 'dart:io';
import 'dart:math' as math;

import 'package:hgf/hgf.dart';
import 'package:hgf_fit/codegen.dart';
import 'package:hgf_fit/document.dart';
import 'package:hgf_fit/hgf_fit.dart';
import 'package:test/test.dart';

final String _python = File('../../tool/parity/.venv/bin/python').absolute.path;
final Directory _dir = Directory('.dart_tool/document_covariates_test');

/// A rating of a cue: a belief about the cue, the cue itself and a
/// condition code, read from the data (`cond`) and from a transform
/// (`cue_now`).
ModelDocument _doc({
  List<String> covariates = const ['cue_now', 'cond'],
}) => ModelDocument(
  name: 'rating',
  network: NetworkDocument(
    nodes: [
      ScalarNode('cue', kind: NodeKind.continuousState),
      ScalarNode(
        'cue_v',
        kind: NodeKind.continuousState,
        params: {NodeField.tonicVolatility: -2},
      ),
    ],
    edges: const [DocEdge(EdgeType.value, 'cue_v', 'cue')],
  ),
  inputs: [DocInput('cue', node: 'cue')],
  response: DocResponse(
    'rating',
    readout: {
      'type': 'ExprReadout',
      'kind': 'gaussian',
      'gaussian': {
        'mean':
            'a + w * mu + '
            '${covariates.contains('cue_now') ? 'c * cue_now' : 'c * cue_v.mean'}'
            ' + where(cond > 0.5, b, 0)',
        'precision': 'prec',
      },
      'beliefs': {
        'mu': {'node': 'cue_v', 'field': 'expected_mean'},
      },
      'parameters': {'a': 0.0, 'w': 1.0, 'c': 0.5, 'b': 0.0, 'prec': 4.0},
      'covariates': covariates,
    },
  ),
  parameters: [
    for (final (name, prior) in [
      ('a', const Normal(0, 1)),
      ('w', const Normal(0, 1)),
      ('c', const Normal(0, 1)),
      ('b', const Normal(0, 1)),
    ])
      {
        'name': name,
        'targets': [
          {'type': 'response', 'name': name},
        ],
        'prior': prior.toJson(),
        'transform': const IdentityTransform().toJson(),
      },
    {
      'name': 'prec',
      'targets': [
        {'type': 'response', 'name': 'prec'},
      ],
      'prior': const LogNormal(1, 1).toJson(),
      'transform': const LowerBoundTransform(0).toJson(),
    },
  ],
  transforms: [DocTransform('cue_now', 'fill(cue, 0)')],
  outputs: const [DocOutput('belief', node: 'cue_v', field: 'mean')],
  data: const DocData(participantColumn: 'participant', timeColumn: 't'),
);

/// Three participants: a drifting cue (missing now and then), a condition
/// code (empty on a trial without a rating) and ratings simulated from the
/// document.
String _data() {
  final rng = math.Random(9);
  final b = StringBuffer('participant,t,cue,cond,rating\n');
  for (var s = 0; s < 3; s++) {
    var x = 0.0;
    for (var t = 0; t < 60; t++) {
      x += 0.3 * (rng.nextDouble() - 0.5);
      final cue = t % 13 == 5 ? '' : '$x';
      final cond = t % 17 == 3 ? '' : '${(t ~/ 10).isEven ? 0 : 1}';
      b.writeln('p${s + 1},$t,$cue,$cond,');
    }
  }
  final c = _doc().compile();
  final subjects = c.subjects(CsvData.parse('$b'));
  final sim = c.simulate(
    subjects,
    math.Random(10),
    x: [
      for (var s = 0; s < 3; s++) [0.2 * s, 0.8, 0.5, -0.4, 6.0],
    ],
  );
  // The simulated ratings, missing where the condition is (no rating).
  final rows = '$b'.trim().split('\n');
  final out = StringBuffer('${rows.first}\n');
  for (final (k, s) in sim.indexed) {
    for (var t = 0; t < 60; t++) {
      final row = rows[1 + k * 60 + t];
      final cond = row.split(',')[3];
      out.writeln(cond.isEmpty ? row : '$row${s.responses![t]}');
    }
  }
  return '$out';
}

void main() {
  final csv = _data();
  final data = CsvData.parse(csv);

  test('subjects carry the covariates, from columns and transforms', () {
    final c = _doc().compile();
    final model = c.model!;
    expect(model.response.covariates, ['cue_now', 'cond']);
    final subjects = c.subjects(data);
    expect(subjects, hasLength(3));
    final s = subjects.first;
    expect(s.covariates, hasLength(60 * 2));
    // cue_now: the cue, 0 where it is missing; cond: NaN where empty.
    expect(s.covariates![5 * 2], 0.0);
    expect(s.covariates![2 * 2], closeTo(s.inputs[2], 1e-12));
    expect(s.covariates![3 * 2 + 1], isNaN);
    expect(s.covariates![11 * 2 + 1], 1.0);
    // A missing covariate on a trial without a response costs nothing.
    expect(s.responses![3], isNaN);
    final nlp = model.negLogPosteriorAt(s, model.start());
    expect(nlp.isFinite, isTrue);
  });

  test('a readout variable that is no column fails clearly', () {
    final c = _doc(covariates: ['cond', 'nope']).compile();
    expect(() => c.subjects(data), throwsA(isA<FormatException>()));
  });

  test('export data checks its covariates against the response', () {
    final c = _doc().compile();
    final s = c.subjects(data).first;
    final cov = s.covariates!;
    expect(
      () => ExportData(inputs: s.inputs, covariates: cov),
      throwsArgumentError,
      reason: 'covariates without names',
    );
    expect(
      () => ExportData(inputs: s.inputs, covariateNames: ['cue_now', 'cond']),
      throwsArgumentError,
      reason: 'names without covariates',
    );
    expect(
      () => ExportData(
        inputs: s.inputs,
        covariates: cov,
        // 120 values: not whole rows of 7.
        covariateNames: ['a', 'b', 'c', 'd', 'e', 'f', 'g'],
      ),
      throwsArgumentError,
      reason: 'not whole rows',
    );
    // The names must be the readout's, in its order.
    expect(
      () => c.exportSpec(
        data: ExportData(
          inputs: s.inputs,
          responses: s.responses,
          covariates: cov,
          covariateNames: ['cond', 'cue_now'],
        ),
      ),
      throwsArgumentError,
    );
    expect(
      () => c.exportSpec(
        data: ExportData(inputs: s.inputs, responses: s.responses),
      ),
      throwsArgumentError,
      reason: 'the readout reads covariates the data lacks',
    );
    final ok = ExportData(
      inputs: s.inputs,
      responses: s.responses,
      covariates: cov,
      covariateNames: ['cue_now', 'cond'],
    );
    final plan = NetworkPlan.fromJson(c.network.toJson());
    expect(
      ok.toCsv(plan).split('\n').first,
      'observation,response,cue_now,cond',
    );
    // A covariate may not share another column's name.
    expect(
      () => ExportData(
        inputs: s.inputs,
        covariates: cov,
        covariateNames: ['observation', 'cond'],
      ).toCsv(plan),
      throwsArgumentError,
    );
  });

  test('toCsv writes the covariates back', () {
    // Read back through a document whose covariates are raw columns.
    final c = _doc(covariates: ['cond']).compile();
    final subjects = c.subjects(data);
    final back = c.subjects(c.toCsv(subjects));
    for (var k = 0; k < subjects.length; k++) {
      expect(
        back[k].covariates!.map((v) => v.isNaN ? -1 : v),
        subjects[k].covariates!.map((v) => v.isNaN ? -1 : v),
      );
    }
  });

  test('the Dart script of every participant fits as hgf_fit does', () async {
    final c = _doc().compile();
    final model = c.model!;
    final subjects = c.subjects(data);
    final map = fitMap(model, subjects, restarts: 3, random: math.Random(1));
    final want = ParticipantEstimates.fromLaplace(
      laplace(model, map),
      participants: [for (final s in subjects) '${s.id}'],
    );
    _dir.createSync(recursive: true);
    File(
      '${_dir.path}/rating.dart',
    ).writeAsStringSync(DartExport(c.exportSpec(csv: csv)).script());
    final run = await Process.run(Platform.resolvedExecutable, [
      'run',
      'rating.dart',
    ], workingDirectory: _dir.path);
    expect(run.exitCode, 0, reason: '${run.stdout}\n${run.stderr}');
    expect(
      File('${_dir.path}/data_estimates.csv').readAsStringSync(),
      '${want.toCsv()}\n',
    );
  }, timeout: const Timeout(Duration(minutes: 3)));

  test(
    'the Python script of every participant fits as hgf_fit does',
    () async {
      final c = _doc().compile();
      final model = c.model!;
      final subjects = c.subjects(data);
      final map = fitMap(model, subjects, restarts: 3, random: math.Random(1));
      final want = ParticipantEstimates.fromLaplace(
        laplace(model, map),
        participants: [for (final s in subjects) '${s.id}'],
      );
      _dir.createSync(recursive: true);
      File(
        '${_dir.path}/rating.py',
      ).writeAsStringSync(PythonExport(c.exportSpec(csv: csv)).script());
      final run = await Process.run(_python, [
        '-I',
        'rating.py',
      ], workingDirectory: _dir.path);
      expect(run.exitCode, 0, reason: '${run.stdout}\n${run.stderr}');
      final got = CsvData.parse(
        File('${_dir.path}/data_estimates.csv').readAsStringSync(),
      );
      for (final (k, row) in got.rows.indexed) {
        expect(row.first, want.participants[k]);
        for (var i = 0; i < want.names.length; i++) {
          expect(
            double.parse(row[1 + 3 * i]),
            closeTo(want.estimate[k][i], 1e-3),
            reason: '${want.names[i]} of ${row.first}',
          );
        }
      }
    },
    skip: File(_python).existsSync()
        ? false
        : 'needs tool/parity/.venv (uv sync)',
    tags: ['pyhgf'],
    timeout: const Timeout(Duration(minutes: 5)),
  );
}
