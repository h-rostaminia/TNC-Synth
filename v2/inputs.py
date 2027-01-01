"""Read only pinned public data. No tool execution or network access."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from controller import Model, require as ensure
from replay import Policies, evaluate

PARQUET = "2d7bc052f14cbcb3b8294293481053f7111d256f9c9deaa96f3ff632d19958d0"
DERIVED = {"2021":"aee6cd9514e1153feb618b77e682e8064ae7af3625fddd018cd3e7b78cbfb020",
           "2022":"836aa4b737c5db036bb8237f328d6aac2924e26a9dc5273c62b5a276349d3a24"}

@dataclass(frozen=True)
class Task:
    key:str
    tools:tuple
    enabled:frozenset
    batched:bool

    @property
    def route(self):
        return tuple(prefix(x) for x in self.tools)

    @property
    def caller(self):
        return self.route[0]

    def project(self,level):
        ensure(level in ('prefix','tool'),'invalid projection')
        if level=='tool':
            return self.tools,self.enabled
        return self.route,frozenset(prefix(x) for x in self.enabled)


def prefix(name):
    ensure(type(name) is str and name and name.strip()==name and len(name)<=512,'bad tool label')
    head,sep,tail=name.partition('_')
    ensure(head and sep and tail,'missing tool prefix')
    return head


def parse(enabled,trajectory):
    entries=json.loads(enabled)
    ensure(type(entries) is list, "Invalid descriptor list")
    names=[]
    for item in entries:
        if type(item) is dict:
            ensure(set(item) <= {"name","optionalParams","requiredParams","description","inputSchema","parameters"},"Descriptor fields")
            item=item["name"]
        names.append(item)
    messages=json.loads(trajectory)
    ensure(type(names) is list and type(messages) is list,'expected arrays')
    for name in names:
        prefix(name)
    calls=[]
    multi=False
    for m in messages:
        ensure(type(m) is dict,'malformed message')
        batch=m.get('tool_calls')
        if batch is None:
            continue
        ensure(type(batch) is list,'malformed tool_calls array')
        if batch:
            ensure(m.get('role')=='assistant','ambiguous call author')
        multi |= len(batch)>1
        for c in batch:
            name=c['function']['name']
            prefix(name)
            calls.append(name)
    return tuple(calls),frozenset(names),multi


def atlas(path):
    ensure(sha256(path.read_bytes()).hexdigest() == PARQUET, 'Unexpected public sample')
    try:
        import duckdb
    except ImportError:
        raise ValueError('Install the optional DuckDB dependency for the Parquet reader') from None
    con = duckdb.connect(':memory:',config={'threads':'1','memory_limit':'512MB',
                         'autoinstall_known_extensions':'false','autoload_known_extensions':'false'})
    try:
        con.execute('LOAD parquet')
        con.execute('SELECT "TASK", "ENABLED_TOOLS", "TRAJECTORY" FROM read_parquet(?)',[str(path)])
        rows = con.fetchall()
    finally:
        con.close()
    tasks = []
    excluded = 0
    ensure(len(rows) == len({row[0] for row in rows}) == 500, 'Wrong task population')
    for key, enabled, trajectory in rows:
        calls, scope, batch = parse(enabled, trajectory)
        ensure(calls and isinstance(key, str) and key, 'Missing key or calls')
        if set(calls) <= scope:
            tasks.append(Task(key,calls,scope,batch))
        else:
            excluded += 1
    ensure(len(tasks) == 496 and excluded == 4 and sum(len(t.tools) for t in tasks)==2403, 'Unexpected task membership')
    return tasks


def traces(directory, year, raw=False):
    with TemporaryDirectory() as td:
        if raw:
            import extract
            extract.make(year, directory, Path(td))
            directory = Path(td)
        data = (directory / (year+'.jsonl')).read_bytes()
    ensure(sha256(data).hexdigest()==DERIVED[year], 'Unexpected derived input '+year)
    train, test = [], []
    validation_groups = 0
    test_traces = set()
    splits = {}
    for d in map(json.loads, data.splitlines()):
        ensure(splits.setdefault(d['tid'], d['split']) == d['split'], 'Split leakage')
        if d['serial'] and d['split'] == 'validation':
            validation_groups += 1
        if d['serial'] and d['split'] == 'test':
            test_traces.add(d['tid'])
        if d['serial'] and d['split'] in ('train','test'):
            pair = (d['q'], tuple(x for x,_ in d['seq']))
            (train if d['split']=='train' else test).append(pair)
    policy = Policies(Model(train))
    result = evaluate((c,word,policy) for c,word in test)
    catalog = policy.ref.model.pool
    result.update(training_groups=len(train), validation_groups=validation_groups,
                  test_traces=len(test_traces))
    for c, word in test:
        missing = sum(x not in catalog.get(c, ()) for x in word)
        result['new_pair_calls'] += missing
        result['new_pair_groups'] += int(missing > 0)
        result['new_caller_groups'] += int(c not in catalog)
    return result
