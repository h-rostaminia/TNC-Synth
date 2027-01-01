"""Fitted Plan+Hold reference, continuation guard, and exact conditional selector."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

B = 3
PRICE = 8
ZERO = Fraction(0)
EMPTY = frozenset()


def require(ok, message):
    if not ok:
        raise ValueError(message)


check = require


class Node:
    def __init__(self, x, labels, counts):
        self.x, self.labels, self.k = x, labels, 3
        total = sum(counts.values())
        self.edges = tuple((w, Fraction(n, total)) for w, n in counts.items() if w is not None)


class Model:
    """Group by class, position and current destination. Count stops explicitly."""
    cap = 3

    def __init__(self, training):
        levels = defaultdict(Counter)
        vocab = defaultdict(set)
        self.limit = {}
        self.tree, self.nodes = {}, []
        for c, word in training:
            require(word, "Empty training workflow")
            vocab[c].update(word)
            self.limit[c] = max(len(word), self.limit.get(c, 0))
            for j, x in enumerate(word):
                y = word[j+1] if j+1 < len(word) else None
                levels[c, j, x][y] += 1
        self.pool = {c: frozenset(s) for c,s in vocab.items()}
        for c, j, x in sorted(levels, key=lambda a: (-a[1],a[0],a[2])):
            hist = levels[c,j,x]
            edges = {self.tree[c,j+1,y] if y is not None else None:n for y,n in hist.items()}
            v = Node(x, self.pool[c], edges)
            self.tree[c,j,x] = v
            self.nodes.append(v)
        self.solver = Solver(self, B)


class Scoped:
    """Intersect the proposed set with the enabled labels on every transition."""
    def __init__(self, model, scope):
        self.model, self.scope = model, scope
        self.pool, self.tree, self.limit = model.pool, model.tree, model.limit
        self.solver = self

    def act(self, v, previous, b, method):
        require(v.x in self.scope and previous <= self.scope, "Invalid scope")
        return self.model.solver.act(v, previous, b, method) & self.scope


def refund(x,grant,y):
    return int(y!=x and y in grant)


def choices(pool,x,k):
    rest = sorted(pool-{x})
    for j in range(min(k,len(pool))):
        for extra in combinations(rest,j):
            yield frozenset((x,*extra))


class Solver:
    """One graph for all budgets. Every paid choice uses only reachable labels."""
    def __init__(self,graph,limit,screen=True):
        check(type(limit) is int and 0<=limit<=16,"invalid budget")
        check(1<=graph.cap<=3,"invalid service cap")
        self.graph = graph
        self.limit = limit
        self.reach = {}
        self.fresh = {}
        self.base = {}
        self.cache = {}
        self.candidates = 0
        self.reachable = 0
        self.full = 0
        self.screen = screen
        self.weights = {}
        for v in graph.nodes:
            pool = frozenset([v.x]).union(*(self.reach[w] for w,p in v.edges))
            self.reach[v] = pool
            self.base[v] = [sum((p*self.fresh[w][b][0] for w,p in v.edges),ZERO)
                            for b in range(limit+1)]

            self.fresh[v] = []
            for b in range(limit+1):
                opts = tuple(self.generate(v,b))
                best = min((self.keep(v,s,b),len(s),tuple(sorted(s)),s) for s in opts)
                self.fresh[v].append((PRICE+best[0],best[-1]))
                self.candidates += len(opts)
                self.reachable += self.size(len(pool),min(b,v.k-1))
                self.full += self.size(len(v.labels),min(b,v.k-1))

    @staticmethod
    def size(n,j):
        return 1+(n-1 if j>=1 else 0)+((n-1)*(n-2)//2 if j>=2 else 0)

    def first(self,v,horizon,reward):
        # Upper bound, aggregated over first occurrences. A branch which
        # terminates contributes nothing to later hits.
        key = (v,horizon,reward)
        if key in self.weights:
            return self.weights[key]
        out = {}
        for w,p in v.edges:
            out[w.x] = out.get(w.x,ZERO)+p*reward
            if horizon>1:
                for x,score in self.first(w,horizon-1,reward-1).items():
                    if x!=w.x:
                        out[x] = out.get(x,ZERO)+p*score
        self.weights[key] = out
        return out

    def generate(self,v,b):
        if not self.screen:
            yield from choices(self.reach[v],v.x,min(b+1,v.k))
            return
        yield frozenset([v.x])
        for j in range(1,min(b+1,v.k)):
            # Paid sets only. With j extras each further hold spends at
            # least j-1. For pairs, before the first other request all
            # preceding hits repeat x so none of those hits give a refund.
            h = min(PRICE,b if j==1 else (b-j)//(j-1))
            if h<1:
                continue
            weights = self.first(v,h,PRICE)
            labels = sorted(y for y,w in weights.items() if y!=v.x and w>1)
            for extra in combinations(labels,j):
                yield frozenset((v.x,*extra))

    def keep(self,v,s,b):
        rest = b-(len(s)-1)
        check(rest>=0 and v.x in s and len(s)<=v.k,"invalid Bellman action")
        key = (v,s,b)
        if key in self.cache:
            return self.cache[key]
        total = len(s)-1+self.base[v][rest]
        for w,p in v.edges:
            if w.x in s:
                available = rest+refund(v.x,s,w.x)
                total += p*(self.value(w,s,available)[0]-self.fresh[w][rest][0])
        self.cache[key] = total
        return total

    def value(self,v,previous,b):
        check(type(b) is int and 0<=b<=self.limit,"invalid balance")
        cost,action = self.fresh[v][b]
        if v.x in previous and len(previous)<=min(v.k,b+1):
            hold = self.keep(v,previous,b)
            if hold<=cost:
                return hold,previous
        return cost,action

    def act(self, v, previous, b, method="Plan"):
        require(method=="Plan", "Unexpected reference")
        return self.value(v, previous, b)[1]


@dataclass(frozen=True)
class Point:
    caller: str
    i: int
    x: str
    grant: frozenset
    rest: int

class Engine:
    """One frozen reference. The deployed state cannot influence its transitions."""
    def __init__(self, model, method='Plan'):
        require(method=='Plan', 'unknown reference')
        self.model, self.method = model, method
        self.closures, self.children, self.probs, self.transitions = {}, {}, {}, {}

    def next_point(self, p, y):
        key = (p,y)
        if key in self.transitions:
            return self.transitions[key]
        c = p.caller
        v = self.model.tree.get((c, p.i+1, y))
        funds = p.rest + int(y != p.x and y in p.grant)
        if v:
            a = self.model.solver.act(v, p.grant, funds, self.method)
        elif y in p.grant and len(p.grant)-1 <= funds and p.grant <= self.model.pool.get(c, EMPTY):
            a = p.grant
        else:
            a = frozenset([y])
        q = Point(c,p.i+1,y,a,funds-(len(a)-1))
        self.transitions[key] = q
        return q

    def core(self,p):
        """Union of all requests reachable before a reference replacement.
        Explore every possible hit, including unobserved, zero-mass edges.
        """
        if len(p.grant)==1:
            return p.grant
        if p in self.closures:
            return self.closures[p]
        reach = {p.x}
        # After the fitted horizon, Hold can cover any different member
        # iff the balance plus the one-step refund covers the set.
        if p.i+1 >= self.model.limit.get(p.caller,0):
            if p.rest + 1 >= len(p.grant)-1:
                reach.update(p.grant)
        else:
            for y in sorted(p.grant):
                q = self.next_point(p,y)
                if q.grant == p.grant:
                    reach.update(self.core(q))
                if len(reach)==len(p.grant):
                    break
        self.closures[p] = frozenset(reach)
        return self.closures[p]

    def fitted(self,p):
        """Return probabilities including exits for exposure and only hits for recursion."""
        if p not in self.probs:
            v = self.model.tree.get((p.caller,p.i,p.x))
            probs = {} if v is None else {w.x:mass for w,mass in v.edges}
            require(sum(probs.values()) <= 1, 'invalid transition probabilities')
            self.probs[p] = probs
            hold = []
            for y, mass in probs.items():
                if y in p.grant:
                    q = self.next_point(p,y)
                    if q.grant == p.grant:
                        hold.append((q,mass))
            self.children[p] = tuple(hold)
        return self.probs[p], self.children[p]

    def choices(self,p,previous,available):
        """If the last credit is spent, every possible unchanged hit must fit."""
        for a in choices(p.grant, p.x, len(p.grant)):
            left = available-int(a!=previous)
            if left>0 or (left==0 and self.core(p)<=a):
                yield a,left


class Selector:
    """Exact conditional recursion up to the end of the current reference run.
    The price trades expected unused grants against changes within that run.
    The stream's hard ceiling applies regardless of the model or the price.
    """
    def __init__(self,engine,mode,price=0):
        require(mode in ('Early','Two','Run') and type(price) is int and price>=0,
                'bad selector')
        self.e, self.mode, self.price = engine, mode, price
        self.memo = {}

    def solve(self,p,previous,available,depth):
        # Until the reference changes there are no new credits. More than
        # one per remaining fitted decision plus one reserve cannot help.
        h = max(1,self.e.model.limit.get(p.caller,0)-p.i)
        h = min(h,depth) if depth else h
        available = min(available, h+1)
        key = p, previous, available, depth
        if key in self.memo:
            return self.memo[key]
        probs, holds = self.e.fitted(p)
        options = []
        for a,left in self.e.choices(p,previous,available):
            updates = Fraction(int(a!=previous))
            extras = Fraction(len(a)-1)
            unused = extras - sum(probs.get(y,0) for y in a if y!=p.x)
            if depth != 1:
                for q,mass in holds:
                    _,u,j,k = self.solve(q,a,left,depth-1 if depth else 0)
                    unused += mass*u
                    extras += mass*j
                    updates += mass*k
            rank = (unused + self.price*updates, unused, extras, updates,
                    a!=previous,len(a),tuple(sorted(a)))
            options.append((rank,(a,unused,extras,updates)))
        require(options,'no feasible subset')
        ans = min(options, key=lambda x:x[0])[1]
        self.memo[key]=ans
        return ans

    def choose(self,p,previous,available):
        if len(p.grant)==1:
            require(previous==p.grant or available>0,'unfunded singleton')
            return p.grant
        if self.mode=='Early':
            return min((a for a,_ in self.e.choices(p,previous,available)),
                       key=lambda a:(len(a),a!=previous,tuple(sorted(a))))
        return self.solve(p,previous,available,2 if self.mode=='Two' else 0)[0]

def matched(model, c, requests, method, use_hold, initial=EMPTY):
    """Match the fallback and budget on both methods. An initial lab singleton receives no refund."""
    require(method in ('Plan','SafeNext') and type(use_hold) is bool, 'invalid comparator')
    require(isinstance(initial, frozenset) and len(initial)<=1 and initial <= model.pool.get(c, EMPTY),
            'invalid initial state')
    old, last, closed = initial, None, 0
    for i, x in enumerate(requests):
        require(isinstance(x, str) and x, 'invalid request')
        if i:
            closed += len(old - {last, x})
        available = B - closed
        v = model.tree.get((c, i, x))
        if v:
            a = model.solver.act(v, old, available, method)
        elif use_hold and x in old and old <= model.pool.get(c, EMPTY) and len(old)-1 <= available:
            a = old
        else:
            a = frozenset([x])
        require(x in a and len(a) <= 3 and a-{x} <= model.pool.get(c, EMPTY), 'invalid action')
        remaining = available - (len(a)-1)
        require(0 <= remaining <= B, 'budget violation')
        yield a, remaining
        old, last = a, x

def point_stream(model, caller, requests):
    """Advance the reference using a single visible request per decision."""
    visible = []
    def feed():
        for x in requests:
            visible.append(x)
            yield x
    for i, (s, r) in enumerate(matched(model, caller, feed(), "Plan", True)):
        require(len(visible)==1, "Reference read ahead")
        yield Point(caller, i, visible.pop(), s, r)


class Whole(Engine):
    def core(self,p):
        return p.grant
