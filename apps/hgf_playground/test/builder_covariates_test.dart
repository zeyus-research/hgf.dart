@TestOn('vm')
library;

import 'package:flutter_test/flutter_test.dart';
import 'package:hgf/hgf.dart';
import 'package:hgf_fit/document.dart';
import 'package:hgf_playground/src/builder/builder_fit.dart';
import 'package:hgf_playground/src/builder/builder_model.dart';
import 'package:hgf_playground/src/model/fit_config.dart';
import 'package:hgf_playground/src/model/fit_engine.dart';
import 'package:hgf_playground/src/model/presets.dart';

import 'wire_engine.dart';

/// A continuous HGF answering with a guess that reads the observation just
/// seen ([covariate], a data column) next to the belief.
BuilderModel _builder(String Function(String column) covariate) {
  final m = BuilderModel()..openPreset(presetById('continuous2'));
  m
    ..setTrials(80)
    ..addResponse()
    ..setSimParticipants(2);
  final column = m.compiled!.layout.inputs.first.columns.single;
  final r = m.document.response!;
  final name = covariate(column);
  m.update(
    m.document.withResponse(
      DocResponse(
        r.name,
        readout: {
          'type': 'ExprReadout',
          'kind': 'gaussian',
          'gaussian': {'mean': 'w * mu + c * $name', 'precision': 'prec'},
          'beliefs': {
            'mu': {'node': 'x1', 'field': 'expected_mean'},
          },
          'parameters': {'w': 1.0, 'c': 0.5, 'prec': 2.0},
          'covariates': [name],
        },
        columns: r.columns,
      ),
    ),
  );
  m.setFree(responseTarget('c'), true, current: 0.5);
  return m;
}

void main() {
  test('simulated participants read a covariate from their inputs', () {
    final m = _builder((column) => column);
    expect(m.issues.where((i) => i.isError), isEmpty, reason: '${m.issues}');
    final subs = m.allSubjects();
    expect(subs, hasLength(2));
    for (final s in subs) {
      // The covariate is the input's own column.
      expect(s.covariates, s.inputs);
      expect(s.responses!.every((v) => v.isFinite), isTrue);
    }
  });

  test('a covariate the simulation has no column for fails clearly', () {
    final m = _builder((_) => 'condition');
    expect(
      m.allSubjects,
      throwsA(
        isA<StateError>().having(
          (e) => e.message,
          'message',
          contains('condition'),
        ),
      ),
    );
  });

  test('fits with covariates through the wire', () async {
    final m = _builder((column) => column);
    final engine = WireEngine(LocalFitEngine());
    addTearDown(engine.close);
    final f = BuilderFitting(
      m,
      engine: engine,
      config: () =>
          const FitConfig(device: FitDevice.cpu, workers: 2, restarts: 1),
    );
    await f.fit();
    expect(f.error, isNull);
    final r = f.result!;
    expect(r.names, ['c']);
    for (final x in r.estimate) {
      expect(x.every((v) => v.isFinite), isTrue);
    }
  });
}
