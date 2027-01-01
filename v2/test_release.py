"""Small independent regression checks. Run with python3 -B -m unittest -v."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from controller import Model, Scoped, Solver, point_stream
from inputs import Task, atlas, parse, traces
from replay import panel, split
from reserve import tables
from run import fixture


class TestRelease(unittest.TestCase):
    def test_local_query_bounds(self):
        z = tables()
        self.assertEqual([z[str(i)] for i in (1, 2, 3)], [4, 42, 5])
        self.assertEqual([z['max_probes'], z['max_depth'], z['oracle_depth']], [5, 3, 5])

    def test_bonus_and_core(self):
        c = fixture()
        self.assertEqual((c['last_options_before'], c['last_options_after']), (20, 16))

    def test_single_read_per_call(self):
        reads = []
        def feed():
            for x in 'BBD':
                reads.append(x)
                yield x
        m = Model([('B', tuple('BCB'))])
        for i, p in enumerate(point_stream(m, 'B', feed())):
            self.assertEqual(len(reads), i + 1)
            self.assertIn(p.x, p.grant)
        self.assertEqual(p.grant, {'D'})

    def test_enabled_scope(self):
        m = Scoped(Model([('B', tuple('BCBC'))]), frozenset('B'))
        for p in point_stream(m, 'B', iter('BBB')):
            self.assertEqual(p.grant, {'B'})

    def test_screened_planner(self):
        m = Model([('B', tuple(w)) for w in ('BAAB', 'BCD', 'BDDB', 'BCDC', 'BABAA')])
        plain = Solver(m, 3, screen=False)
        for v in m.nodes:
            for b in range(4):
                for prior in ('', v.x, 'AB', 'ACD'):
                    a = frozenset(prior)
                    self.assertEqual(plain.value(v, a, b), m.solver.value(v, a, b))

    def test_tasks_and_folds(self):
        tasks = [Task(str(i), (f'a_{i}', c+'_op'), frozenset({f'a_{i}', c+'_op'}), False)
                 for i, c in enumerate('bcdefghijklmb')]
        a, b = split(tasks, None)
        self.assertTrue(set(x.route for x in a).isdisjoint(x.route for x in b))
        for config in ({}, {'reverse': True}, {'level': 'tool'}, {'index': 0}):
            self.assertEqual(panel(tasks, **config)['calls'], 26)

    def test_reader(self):
        names = ['s_a', 't_b']
        batch = [{'role': 'assistant', 'tool_calls': [{'function': {'name': x}} for x in names]}]
        self.assertEqual(parse(json.dumps(names), json.dumps(batch)),
                         (tuple(names), frozenset(names), True))
        batch[0]['role'] = 'tool'
        with self.assertRaises(ValueError):
            parse(json.dumps(names), json.dumps(batch))

    def test_input_mismatch(self):
        with TemporaryDirectory() as d:
            f = Path(d) / '2021.jsonl'
            f.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                traces(Path(d), '2021')
            with self.assertRaises(ValueError):
                atlas(f)


if __name__ == '__main__':
    unittest.main()
