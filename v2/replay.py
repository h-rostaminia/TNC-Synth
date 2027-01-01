"""Serial service-set replay. Only reference points enter the decision functions."""
from collections import Counter, deque
from hashlib import sha256
import json

from controller import Engine, Whole, Model, Scoped, Selector, point_stream, require
from reserve import Compact, bounded, states


ARMS = ('Strict', 'StrictRunFull', 'Dual', 'RunFull', 'DualEarly')
TRACK = ARMS + ('PlanHold', 'Current')


def witness(engine, prefix):
    """Breadth-first check from the visible prefix, independent of Engine.next_point."""
    model = engine.model
    p = prefix[-1]
    c = p.caller
    w = tuple(z.x for z in prefix)
    def rebuild(word):
        return tuple(point_stream(model, c, iter(word)))
    require(tuple(prefix) == rebuild(w), 'Prefix reconstruction differs')
    def key(q):
        return min(q.i, model.limit.get(c, 0)), q.x, q.rest
    seen = {key(p)}
    frontier = deque([(p, ())])
    shortest = {p.x: 0}
    while frontier and len(shortest) < len(p.grant):
        q, suffix = frontier.popleft()
        for y in sorted(q.grant):
            path = suffix + (y,)
            nxt = rebuild(w + path)[-1]
            if nxt.grant == p.grant:
                shortest.setdefault(y, len(path))
                if key(nxt) not in seen:
                    seen.add(key(nxt))
                    frontier.append((nxt, path))
    return shortest


class Policies:
    """One cache per masked task, or per fixed training catalog for serial traces."""
    def __init__(self, model):
        self.ref = Engine(model)
        self.fast = Compact(model)
        self.full = Whole(model)
        self.old = Selector(self.ref, 'Run', 4)
        self.new = Selector(self.fast, 'Run', 4)
        self.conservative = Selector(self.full, 'Run', 4)
        self.early = Selector(self.ref, 'Early', 0)
        self.seen = set()

    def action(self, mode, point, previous, capacity):
        if mode == 'DualEarly':
            return self.early.choose(point, previous, capacity)
        if mode.endswith('Full'):
            return self.conservative.choose(point, previous, capacity)
        a = self.new.choose(point, previous, capacity)
        require(a == self.old.choose(point, previous, capacity), 'Different grant')
        return a

    def audit(self, prefix, counts):
        p = prefix[-1]
        k, probes = bounded(p, self.ref.next_point)
        require(k == self.ref.core(p) == self.fast.core(p), 'Core disagreement')
        counts['max_probes'] = max(counts['max_probes'], probes)
        counts['probes'] += probes
        if len(p.grant) == 1:
            return
        counts['multi'] += 1
        counts['proper_core'] += int(k != p.grant)
        depths = witness(self.ref, prefix)
        require(k == frozenset(depths), 'Missing or spurious label')
        h = max(depths.values())
        require(h <= 3, 'Unexpected first hit')
        counts['delayed'] += int(h > 1)
        counts['max_first_hit'] = max(counts['max_first_hit'], h)
        if p not in self.seen:
            states(self.ref, self.fast, p, self.old, self.new, counts)
            self.seen.add(p)


def evaluate(rows):
    n = Counter()
    r = 0
    ref_class = Counter()
    spent_class = Counter()
    empty = frozenset()
    for c, word, policies in rows:
        n['tasks'] += 1
        previous = {k: empty for k in TRACK}
        seq = {k: [] for k in TRACK}
        prefix = []
        for p in point_stream(policies.ref.model, c, iter(word)):
            n['calls'] += 1
            g = p.grant
            if prefix:
                require(p == policies.ref.next_point(prefix[-1], p.x), 'Reference changed')
            prefix.append(p)
            inc = int(g != previous['PlanHold'])
            r += inc
            ref_class[c] += inc
            ri = ref_class[c]
            require(p.x in g and len(g) <= 3 and p.caller == c, 'Invalid reference')
            for arm in TRACK:
                old = previous[arm]
                if arm in ARMS:
                    local = ri + (ri + (0 if arm.startswith('Strict') else 99)) // 100
                    free = min(r + r//100 - n[arm+'_n'], local - spent_class[c, arm])
                    a = policies.action(arm, p, old, free)
                    core = g if arm.endswith('Full') else policies.ref.core(p)
                    require(int(a != old) + int(not core <= a) <= free, 'Prefix violation')
                elif arm == 'Current':
                    a = frozenset([p.x])
                else:
                    a = g
                require(p.x in a <= g, 'Request or scope violation')
                spent_class[c, arm] += int(old != a)
                n[arm+'_n'] += int(old != a)
                previous[arm] = a
                seq[arm].append(a)
            policies.audit(prefix, n)
        require(len(prefix) == len(word) > 0, 'Truncated workflow')
        # Accounting is deliberately delayed until the decisions are complete.
        losses = {}
        for arm, path in seq.items():
            u = sum(len(a - set(word[i:i+2])) for i, a in enumerate(path))
            require(0 <= u <= 3, 'Unused budget exceeded')
            n[arm+'_u'] += u
            n[arm+'_o'] += sum(len(a)-1 for a in path)
            losses[arm] = u
        for left, right in [('Dual','RunFull'), ('Strict','StrictRunFull')]:
            changes = sum(a != b for a,b in zip(seq[left], seq[right], strict=True))
            n[left+'_different'] += changes
            n[left+'_different_tasks'] += int(changes > 0)
            gain = losses[right] - losses[left]
            n[left+'_saved'] += max(gain, 0)
            n[left+'_added'] += max(-gain, 0)
            n[left+'_better_tasks'] += int(gain > 0)
            n[left+'_worse_tasks'] += int(gain < 0)
    require(r == n['PlanHold_n'] == sum(ref_class.values()), 'Ledger error')
    return n


def digest_key(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).digest()


def split(tasks, index):
    parts = [[], []]
    for task in sorted(tasks, key=lambda x:(digest_key(['tnc23/order/v1', x.key]), x.key)):
        key = ['tnc23/group/v1', task.route] if index is None else ['tnc24/split/v1', index, task.route]
        parts[digest_key(key)[0] % 2].append(task)
    require(all(parts) and {t.route for t in parts[0]}.isdisjoint(t.route for t in parts[1]), 'Fold error')
    return parts


def panel(tasks, level='prefix', reverse=False, index=None):
    parts = split(tasks, index)
    result = Counter()
    for j in (0, 1):
        train, test = parts[1-j], parts[j]
        if reverse:
            test = test[::-1]
        model = Model((t.caller,t.project(level)[0]) for t in train)
        def rows():
            for task in test:
                word, scope = task.project(level)
                require(set(word) <= scope, 'Ineligible label')
                yield task.caller, word, Policies(Scoped(model,scope))
        fold = evaluate(rows())
        peaks = {k:max(fold[k], result[k]) for k in ('max_first_hit','max_probes')}
        result.update(fold)
        result.update({k:0 for k in peaks})
        for k, v in peaks.items():
            result[k] = v
    return result
