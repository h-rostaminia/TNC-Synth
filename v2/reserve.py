"""Exact bounded core, last-credit reduction and finite checks."""
from collections import Counter
from itertools import product, combinations
from functools import lru_cache
from types import SimpleNamespace
from controller import Engine, require as need

def bounded(p,advance):
    """Return (exact core, number of hypothetical reference transitions).
    The argument advance takes a reference state and a proposed request.
    No fitted transition probabilities or future requests are read here.
    """
    s,x,r=p.grant,p.x,p.rest
    m=len(s)
    need(x in s and m<=3 and type(r) is int and 0<=r<=4-m,'Unsupported reference state')
    if m==1:
        return s,0
    one=frozenset([x])
    if m==3:
        if not r:
            return one,0
        # A hold spends at least one. After the first hold none can follow.
        return one.union(y for y in sorted(s-one) if advance(p,y).grant==s),2
    # Until the first occurrence of y, every hold must be a repeat of x.
    y,=s-one
    calls=0
    for j in range(r+1):
        calls+=1
        if advance(p,y).grant==s:
            return s,calls
        if j==r:
            break
        calls+=1
        p=advance(p,x)
        if p.grant!=s:
            break
        need(p.rest==r-j-1 and p.x==x,'Unexpected repeat charge')
    return one,calls

class Compact(Engine):
    def core(self,p):
        if p not in self.closures:
            k,m=bounded(p,self.next_point)
            need(m<=5,'Bound exceeded')
            self.closures[p]=k
        return self.closures[p]
    def choices(self,p,previous,available):
        if available!=1:
            yield from super().choices(p,previous,available)
            return
        # At the last credit, any replacement has to contain the core.
        # The tie rule on total extras makes every strict enlargement redundant.
        if p.x in previous and previous<=p.grant:
            yield previous,1
        k=self.core(p)
        if k!=previous:
            yield k,0



def tree_depth(rows):
    """Exact minimax depth when one query returns one binary hold flag."""
    @lru_cache(None)
    def solve(part):
        if len({answer for bits,answer in part})==1:
            return 0
        costs=[]
        for i in range(len(part[0][0])):
            a=tuple(z for z in part if z[0][i])
            b=tuple(z for z in part if not z[0][i])
            if a and b:
                costs.append(1+max(solve(a),solve(b)))
        return min(costs)
    return solve(tuple(rows))

def tables():
    """Enumerate all relevant binary hold/replace tables, up to renaming.
    Compare with explicit graph search over potential first occurrences.
    Every unknown branch exits. One state has one current label 'a'.
    """
    tests=Counter()
    for m in (1,2,3):
        s=frozenset('abc'[:m])
        for r in range(5-m):
            start=SimpleNamespace(x='a',rest=r,grant=s)
            if m==2:
                keys=[(i,y) for i in range(r+1) for y in 'ab' if i or y=='b']
            elif m==3 and r:
                keys=[(r,y) for y in 'bc']
            else:
                keys=[]
            rows=[]
            for bits in product([0,1],repeat=len(keys)):
                flags=dict(zip(keys,bits))
                def step(p,y):
                    rem=p.rest+int(y!=p.x)-(len(s)-1)
                    hold=rem>=0 and flags.get((p.rest,y),0)
                    return SimpleNamespace(x=y,rest=rem,grant=s if hold else frozenset([y]))
                k,n=bounded(start,step)
                # Independent search starts with every possible request.
                todo=[(r,0)]
                labels={'a'}
                depth=0
                while todo:
                    balance,d=todo.pop()
                    for y in sorted(s):
                        cost=m-1-int(y!='a')
                        if balance>=cost and flags.get((balance,y),0):
                            labels.add(y)
                            if y!='a':
                                depth=max(depth,d+1)
                            else:
                                todo.append((balance-cost,d+1))
                need(k==labels and n<=5,'Transition table mismatch')
                rows.append((bits,tuple(sorted(labels))))
                tests[str(m)]+=1
                tests['max_probes']=max(tests['max_probes'],n)
                tests['max_depth']=max(tests['max_depth'],depth)
            depth=tree_depth(rows)
            need(depth==len(keys),'Incorrect decision tree depth')
            tests['oracle_depth']=max(tests['oracle_depth'],depth)
    need([tests[str(k)] for k in (1,2,3)]==[4,42,5] and
         tests['max_probes']==5 and tests['max_depth']==3,'Missing table')
    return dict(tests)

def subsets(s):
    for k in range(len(s)+1):
        yield from map(frozenset,combinations(sorted(s),k))

def states(e,fast,point,old,new,z):
    # Compare exact expected tuples, including all tie-breaking fields returned
    # by the original solver. Distinct states use the original fitted model.
    need(e.core(point)==fast.core(point),'Core at a hypothetical state')
    if len(point.grant)==1:
        return
    z['distinct_multi']+=1
    for prev in subsets(point.grant):
        # All invalid previous sets are equivalent to empty at this node.
        if prev and point.x not in prev:
            continue
        a=list(e.choices(point,prev,1))
        b=list(fast.choices(point,prev,1))
        need(set(b)<=set(a) and 1<=len(b)<=2,'Invalid candidate reduction')
        z['last_options_before']+=len(a)
        z['last_options_after']+=len(b)
        for f in (0,1,2,3):
            if f==0 and not e.core(point)<=prev:
                continue
            lhs=old.solve(point,prev,f,0)
            rhs=new.solve(point,prev,f,0)
            need(lhs==rhs,'Conditional Run score or winning set differs')
            z['run_states']+=1

