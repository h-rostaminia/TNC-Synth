"""Reproduce the finite checks or audit one or more local workload files."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from controller import Model, require
from inputs import atlas, traces
from replay import Policies, evaluate, panel
from reserve import tables


def fixture():
    """Reach a global bonus at the first installation of a new class."""
    policies = Policies(Model([('Z', ('Z',)), ('B', tuple('BBCBBB'))]))
    words = ['Z'] * 99 + ['BBCC']
    audit = evaluate((s[0], tuple(s), policies) for s in words)
    require(audit['tasks'] == 100 and audit['calls'] == 103, 'Fixture population')
    require(audit['proper_core'] == 2 and audit['run_states'] == 42, 'Fixture coverage')
    require((audit['Dual_n'], audit['Dual_u']) == (100, 3), 'Fixture ranking')
    require((audit['DualEarly_n'], audit['DualEarly_u']) == (101, 0), 'Fixture tie rule')
    return audit


def verify(name, record, expected):
    for k, value in expected.items():
        require(record[k] == value, f'{name} {k} expected {value}, got {record[k]}')
    print(f"{name} | calls {record['calls']} | Dual {record['Dual_n']}/{record['Dual_u']}"
          f" | RunFull {record['RunFull_n']}/{record['RunFull_u']}"
          f" | checked {len(expected)} counters")


def run_atlas(path, expected):
    tasks = atlas(path)
    out = {}
    for key, kwargs in [('primary', {}), ('reverse', {'reverse': True}),
                        ('exact_tools', {'level': 'tool'})]:
        out[key] = panel(tasks, **kwargs)
        verify(key, out[key], expected[key])
    parts = [panel(tasks, index=i) for i in range(16)]
    require(Counter(x['Dual_different'] for x in parts) == {0: 14, 1: 2}, 'Refit differences')
    for x in parts:
        require(x['tasks'] == 496 and x['calls'] == 2403, 'Refit size')
        require(x['Dual_n'] == x['RunFull_n'], 'Refit update difference')
        require(x['RunFull_u'] - x['Dual_u'] == x['Dual_different'], 'Refit unused difference')
    require(max(x['max_probes'] for x in parts) == 2, 'Refit probe maximum')
    out['refits'] = parts
    print('16 refits | equal grants in 14 | one different grant in each of 2')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atlas', type=Path, help='path to the pinned MCP-Atlas.parquet')
    data = parser.add_mutually_exclusive_group()
    data.add_argument('--raw', type=Path, help='directory with the two original compressed samples')
    data.add_argument('--traces', type=Path, help='directory with pinned derived 2021/2022 JSONL files')
    parser.add_argument('--output', type=Path, help='write a new JSON file, refusing to overwrite')
    args = parser.parse_args()
    require(sys.version_info >= (3, 10), 'Python 3.10 or later is required')
    expected = json.loads(Path(__file__).with_name('expected.json').read_text(encoding='utf-8'))
    tree = tables()
    require(tree['oracle_depth'] == 5, 'Unexpected oracle depth')
    print('51 local tables | max probes 5 | maximum witness 3 | worst-case query depth 5')
    report = {'version': '2.0.0', 'tables': tree, 'synthetic': fixture(), 'datasets_run': []}
    print('Synthetic example | 100 workflows | 103 calls | 42 conditional checks passed')
    if args.atlas:
        report['atlas'] = run_atlas(args.atlas, expected)
        report['datasets_run'].append('MCP-Atlas')
    if args.traces or args.raw:
        for year in ('2021', '2022'):
            record = traces(args.raw or args.traces, year, raw=bool(args.raw))
            verify(year, record, expected[year])
            report[year] = record
            report['datasets_run'].append('Alibaba ' + year)
    if not report['datasets_run']:
        print('No empirical inputs selected. Only finite and synthetic checks ran.')
    if args.output:
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write('\n')
    print('All requested checks passed.')


if __name__ == '__main__':
    main()
