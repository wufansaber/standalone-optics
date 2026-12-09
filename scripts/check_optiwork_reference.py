"""Check a shared-image OPDX contract in an Optiwork project/request JSON."""
import argparse
from itertools import groupby
import json
import math
from pathlib import Path


def _fields(project):
    fields = project.get('fieldDefinitions')
    if not fields:
        ys = project['fields']
        weights = project.get('fieldWeights', [1.] * len(ys))
        fields = [dict(x=0., y=y, weight=w) for y, w in zip(ys, weights, strict=True)]
    norm = project['meritFunction'].get('evaluationSettings', {}).get(
        'fieldNormalization', project.get('fieldNormalization', 'radial'))
    if norm == 'radial':
        sx = sy = max(math.hypot(f['x'], f['y']) for f in fields)
    elif norm == 'rectangular':
        sx, sy = (max(abs(f[a]) for f in fields) for a in ('x', 'y'))
    else:
        raise ValueError(f'Unsupported field normalization {norm!r}')
    return [(f['x']/sx if sx else 0., f['y']/sy if sy else 0.)
            for f in fields if f.get('weight', 1.) > 0]


def check_common_opdx(project, *, waves=None, fields=None, evaluation=None):
    """Require a positive, contiguous common group at each declared normalized field.

    Extra monochromatic diagnostic groups are allowed alongside a qualifying group.
    waves uses 1-based slots. Supply a subset only for an explicitly scoped band.
    The caller chooses this check for shared-image OPDX objectives.
    """
    spectrum = project['wavelengths']
    expected = set(waves if waves is not None else
                   (i for i,w in enumerate(spectrum,1) if w.get('weight',1.) > 0))
    if not expected or not all(isinstance(i,int) and 1 <= i <= len(spectrum) for i in expected):
        raise ValueError('Invalid active wavelength slots')
    if len(expected) == 1:
        return {'mode':'single_wavelength', 'waveSlots':sorted(expected)}
    primary = project['primaryWavelength'] + 1
    required = list(_fields(project) if fields is None else fields)
    if not required:
        raise ValueError('No requested active fields')
    rows = project['meritFunction']['operands']
    if evaluation is not None and (evaluation.get('status')!='evaluated' or len(evaluation['rows'])!=len(rows)):
        raise ValueError('Native evaluation incomplete or row count differs')

    def field_key(pair):
        row = pair[1]
        if row['code'].strip().upper() == 'OPDX':
            return tuple((list(row.get('parameters', [])) + [0]*4)[2:4])
        return None

    found = []
    for field, group in groupby(enumerate(rows), key=field_key):
        if field is None:
            continue
        block = list(group)
        wave_order = []
        positive = set()
        for index, row in block:
            params = row.get('parameters', [])
            wave = (params[1] if len(params)>1 else 0) or primary
            if wave != int(wave) or not 1 <= wave <= len(spectrum):
                raise ValueError(f'Invalid wavelength at row {index+1}')
            if not wave_order or wave_order[-1] != wave:
                if wave in wave_order:
                    raise ValueError(f'Noncontiguous wavelength block at row {index+1}')
                wave_order.append(wave)
            weight = row.get('weight')
            if weight is None or not math.isfinite(weight) or weight < 0:
                raise ValueError(f'Invalid OPDX weight at row {index+1}')
            if weight > 0:
                positive.add(wave)
        if positive != expected or set(wave_order) != expected:
            continue
        if evaluation is not None:
            for index,row in block:
                actual = evaluation['rows'][index]
                meta = actual.get('sampling') or {}
                if (actual.get('status')!='evaluated' or actual['code']!='OPDX' or
                    (list(actual['parameters'])+[0]*8)[:8] != (list(row['parameters'])+[0]*8)[:8] or
                    actual['weight']!=row['weight'] or set(meta.get('waveIndices',[]))!=expected or
                    meta.get('sampleRowRange')!=[block[0][0]+1,block[-1][0]+1] or
                    meta.get('referenceWave')!=primary or meta.get('referenceSphere')!='primary_wavelength_chief' or
                    meta.get('referenceDefinitionVersion')!=2 or meta.get('imagePlane')!='prescribed' or
                    meta.get('tilt')!='one_common_physical_linear_opd_fit_with_per_color_pistons'):
                    raise ValueError(f'Native OPDX metadata does not confirm the common reference at row {index+1}')
        found.append(field)
    missing = [field for field in required if not any(math.dist(field, seen)<1e-12 for seen in found)]
    if missing:
        raise ValueError(f'Missing positive common OPDX group for waves {sorted(expected)} at normalized fields {missing}')
    return dict(mode='native_verified' if evaluation is not None else 'structure_checked',
                waveSlots=sorted(expected), fields=required)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('--wave',type=int,action='append',help='Active 1-based slot, repeat per wavelength')
    parser.add_argument('--field',type=float,nargs=2,action='append',metavar=('HX','HY'))
    parser.add_argument('--evaluation',type=Path,help='Optiwork single evaluateMeritFunction response or its data object')
    args=parser.parse_args()
    try:
        load=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
        payload=load(args.project)
        project=payload.get('project',payload)
        result=None
        if args.evaluation:
            result=load(args.evaluation)
            result=result.get('result',result)
            result=result.get('data',result)
        print(json.dumps(check_common_opdx(project,waves=args.wave,fields=args.field,evaluation=result)))
    except (ValueError,KeyError,TypeError,OSError) as error:
        parser.exit(1,f'OPDX reference check failed: {error}\n')


if __name__=='__main__':
    main()
