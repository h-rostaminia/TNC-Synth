"""Conservative, local sibling sequences. Input frames are unmodified compressed samples."""
import csv, gzip, json, collections, re, math, hashlib
from controller import require
C = collections.Counter
PINS = {'2021': '2fb48b4b44e875acc2a318ff4f8e54c075b18c10ce693853f98662b645abdab5', '2022': '199d31bb429e9e763f1cfbc0fb39e3bee5d6ed645ca2db65d929f19b566d9b4f'}
BLOBS = {'2021': 'f170aedbc3a0d7f054d81c223ab84a32fd91f802', '2022': '04c006ca0bf11503f0a9a1737430db3a74b50d9e'}

def h(key):
    return hashlib.sha256(key.encode()).hexdigest()[:20]

def make(year, root, out):
    f = root / (year + '-shuffled-sample-traces-large.csv.gz')
    raw = f.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINS[year], 'Unexpected input digest')
    require(hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\x00' + raw).hexdigest() == BLOBS[year], 'Git blob mismatch')
    ids = re.compile('[0-9a-f]{64}' if year == '2021' else 'MS_[0-9]+')
    traces = collections.defaultdict(list)
    start = {}
    end = {}
    types = C()
    with gzip.open(f, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        for line in reader:
            if year == '2021':
                tid, ts, rid, src, typ, dst, iface, rt = line
            else:
                ts, tid, service, rid, typ, src, instance, iface, dst, di, rt = line
            ts = int(ts)
            start[tid] = min(start.get(tid, ts), ts)
            end[tid] = max(end.get(tid, ts), ts)
            try:
                rt = float(rt)
            except ValueError:
                rt = None
            traces[tid].append((rid, src, dst, typ, ts, rt))
            types[typ if typ in ('http', 'rpc', 'db', 'mc', 'mq') else 'other'] += 1
    starts = sorted(start.values())
    cuts = [starts[len(starts) * p // 5] for p in (3, 4)]

    def split(ts):
        return 'train' if ts < cuts[0] else 'validation' if ts < cuts[1] else 'test'
    counts = C()
    sections = C()
    dest = out / (year + '.jsonl')

    def edge(z):
        s, d, t = z[0][1:4]
        if not ids.fullmatch(s) or not ids.fullmatch(d) or s == d:
            return 'invalid_or_self'
        if t not in ('http', 'rpc', 'db', 'mc'):
            return 'unsupported_type'
        if len(z) > (2 if t in ('http', 'rpc') else 1) or any((row[1:4] != (s, d, t) for row in z)):
            return 'ambiguous_id'
        if any((row[5] is None or not math.isfinite(row[5]) for row in z)):
            return 'bad_timing'
        times = {(ts, rt) for *_, ts, rt in z if rt >= 0}
        positive = {(ts, rt) for ts, rt in times if rt > 0}
        if len(positive) == 1:
            ts, rt = next(iter(positive))
        elif len(times) == 1:
            ts, rt = next(iter(times))
        else:
            return 'no_unique_caller_time'
        return (s, d, t, ts, rt)
    with dest.open('x', encoding='utf-8', newline='\n') as stream:
        for tid in sorted(traces, key=lambda t: (start[t], t)):
            lines = traces.pop(tid)
            part = split(start[tid])
            if part != split(end[tid]):
                sections['boundary'] += 1
                continue
            sections[part] += 1
            children = collections.defaultdict(set)
            group = collections.defaultdict(list)
            for l in lines:
                rid = l[0]
                group[rid].append(l)
                if '.' in rid:
                    children[rid.rsplit('.', 1)[0]].add(rid)
            for parent, links in sorted(children.items()):
                if len(links) < 2:
                    counts['fewer_than_two'] += 1
                    continue
                links = sorted(links)
                if parent not in group:
                    counts['missing_parent'] += 1
                    continue
                pars = group[parent]
                if len(pars) > 2 or len({r[2] for r in pars}) != 1:
                    counts['ambiguous_parent'] += 1
                    continue
                calls = [edge(group[l]) for l in links]
                fail = next((x for x in calls if isinstance(x, str)), None)
                if fail:
                    counts[fail] += 1
                    continue
                if any((x[0] != pars[0][2] for x in calls)):
                    counts['parent_mismatch'] += 1
                    continue
                if len({x[3] for x in calls}) != len(calls):
                    counts['time_tie'] += 1
                    continue
                calls.sort(key=lambda x: x[3])
                serial = all((a[3] + a[4] <= b[3] for a, b in zip(calls, calls[1:])))
                counts['retained'] += 1
                record = dict(tid=h(year + ':' + tid), pid=h(year + ':' + tid + ':' + parent), q=h(pars[0][2]), split=part, seq=[[h(x[1]), x[2]] for x in calls], serial=serial)
                stream.write(json.dumps(record, separators=(',', ':')) + '\n')
