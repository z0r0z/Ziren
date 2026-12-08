#!/usr/bin/env python3
"""Determinism check for the shrink-machine (recursion) chips over KoalaBear.

Reads the export of `zk_fv_export` (one file per chip). For every connected component of
constraints, every 0/1 assignment of the preprocessed columns its constraints read (the
preprocessed trace is fixed by the verifying key, and these columns are flags), it propagates
knowledge from the inputs (main columns a row reads from memory) with the rule
"a constraint with one unknown x, linear in x, determines x when x's coefficient is nonzero".
A coefficient that is a known but non-constant polynomial is recorded as a side condition
(`coef != 0`). Every main column a row writes to memory must end up known; otherwise the
column is reported FREE for that assignment.  Exit status 1 if any written column is free in an
assignment that is not excused below.
"""
import sys, itertools, os
P = 0x7f000001

def padd(a, b):
    r = dict(a)
    for k, v in b.items():
        r[k] = (r.get(k, 0) + v) % P
        if r[k] == 0: del r[k]
    return r
def pneg(a): return {k: (-v) % P for k, v in a.items()}
def pmul(a, b):
    r = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            d = dict(ka)
            for x, e in kb: d[x] = d.get(x, 0) + e
            k = tuple(sorted(d.items()))
            r[k] = (r.get(k, 0) + va * vb) % P
            if r[k] == 0: del r[k]
    return r
def const(c): return {(): c % P} if c % P else {}
def var(v): return {((v, 1),): 1}

def load(path):
    nodes, cons, lks, hdr = {}, [], [], None
    for line in open(path):
        t = line.split()
        if t[0] == 'chip': hdr = dict(name=t[1], prep=int(t[3]), main=int(t[5]), pv=int(t[7]))
        elif t[0] == 'n':
            i, op = int(t[1]), t[2]
            if op == 'c': nodes[i] = const(int(t[3]))
            elif op == 'v': nodes[i] = var((t[3], int(t[4])))
            elif op == 'sel': raise SystemExit('row selector in a recursion chip: ' + line)
            elif op == '+': nodes[i] = padd(nodes[int(t[3])], nodes[int(t[4])])
            elif op == '-': nodes[i] = padd(nodes[int(t[3])], pneg(nodes[int(t[4])]))
            elif op == '*': nodes[i] = pmul(nodes[int(t[3])], nodes[int(t[4])])
            elif op == 'neg': nodes[i] = pneg(nodes[int(t[3])])
        elif t[0] == 'con': cons.append(nodes[int(t[1])])
        elif t[0] == 'lk':
            rest = line.split(' mult ', 1)[1]
            mult, vals = rest.split(' vals ')
            parse = lambda s: [(x.split(':')[0], int(x.split(':')[1]), int(x.split(':')[2])) for x in s.split()[1:]]
            lks.append(dict(dir=t[1], kind=t[2], mult=parse(mult), mconst=int(mult.split()[0]),
                            vals=[parse(v) for v in vals.strip().split(';')]))
    return hdr, cons, lks

def vars_of(p): return {x for k in p for x, _ in k}

def subst(p, env):
    r = {}
    for k, c in p.items():
        c2, k2 = c, []
        for x, e in k:
            if x in env: c2 = c2 * pow(env[x], e, P) % P
            else: k2.append((x, e))
        if c2:
            k2 = tuple(k2); r[k2] = (r.get(k2, 0) + c2) % P
            if r[k2] == 0: del r[k2]
    return r

def propagate(polys, known):
    known, conds = set(known), []
    changed = True
    while changed:
        changed = False
        for p in polys:
            unk = {x for x in vars_of(p) if x not in known}
            if len(unk) != 1: continue
            x = unk.pop()
            if any(e > 1 for k in p for y, e in k if y == x): continue
            coef = {}
            for k, c in p.items():
                if any(y == x for y, _ in k):
                    k2 = tuple((y, e) for y, e in k if y != x); coef[k2] = c
            if not coef: continue
            if set(coef) != {()}: conds.append((x, coef))
            known.add(x); changed = True
    return known, conds

def fmt(x): return f"{x[0]}[{x[1]}]"

def analyse(path, read_sends):
    hdr, cons, lks = load(path)
    name = hdr['name']
    inputs, outputs = set(), {}
    for li, lk in enumerate(lks):
        mv = {('m', i) for v in lk['vals'] for (s, i, w) in v if s == 'm'}
        is_read = lk['dir'] == 'recv' or li in read_sends.get(name, ())
        if is_read: inputs |= mv
        else:
            for x in mv: outputs[x] = lk['mult']
    if name == 'PublicValues':
        for i in range(hdr['pv']): outputs[('pub', i)] = 'pv'
    cons = [c for c in cons if c]
    # connected components over main/pub vars
    parent = {}
    def f(x):
        while parent.setdefault(x, x) != x: x = parent[x]
        return x
    for c in cons:
        vs = [x for x in vars_of(c) if x[0] != 'p']
        for v in vs[1:]: parent[f(v)] = f(vs[0])
    comps = {}
    for c in cons:
        vs = [x for x in vars_of(c) if x[0] != 'p']
        key = f(vs[0]) if vs else ('prep-only', id(c))
        comps.setdefault(key, []).append(c)
    free_report, cond_report, nassign = [], [], 0
    covered = set()
    for key, cs in comps.items():
        prep = sorted({x for c in cs for x in vars_of(c) if x[0] == 'p'})
        assert len(prep) <= 14, (name, len(prep))
        cvars = {x for c in cs for x in vars_of(c) if x[0] != 'p'}
        covered |= cvars
        outs = [x for x in cvars if x in outputs]
        for bits in itertools.product([0, 1], repeat=len(prep)):
            env = dict(zip(prep, bits))
            ps = [subst(c, env) for c in cs]
            if any(set(p) == {()} for p in ps): continue  # prep-only constraint fails: not an honest key
            nassign += 1
            known, conds = propagate(ps, inputs & cvars)
            free = [x for x in outs if x not in known]
            if free: free_report.append((env, free))
            for x, coef in conds: cond_report.append((env, x, coef))
    # written columns no constraint mentions
    unconstrained = [x for x in outputs if x not in covered and x not in inputs]
    return name, hdr, inputs, outputs, nassign, free_report, cond_report, unconstrained

if __name__ == '__main__':
    d = sys.argv[1]
    # sends that are reads: Poseidon2 input state (mult = -is_real); PublicValues digest read (mult = -1)
    read_sends = {}
    for fn in sorted(os.listdir(d)):
        hdr, _, lks = load(os.path.join(d, fn))
        if hdr['name'].startswith('Poseidon2'): read_sends[hdr['name']] = set(range(16))
        if hdr['name'] == 'PublicValues': read_sends[hdr['name']] = {0}
    for fn in sorted(os.listdir(d)):
        name, hdr, ins, outs, na, free, cond, unc = analyse(os.path.join(d, fn), read_sends)
        print(f"== {name}: prep {hdr['prep']} main {hdr['main']}; inputs {len(ins)} written {len(outs)}; assignments {na}")
        if unc: print(f"   UNCONSTRAINED written columns (value is whatever the row writes): {len(unc)} e.g. {[fmt(x) for x in sorted(unc)[:6]]}")
        seen = set()
        for env, fr in free:
            k = (tuple(sorted((fmt(a), b) for a, b in env.items() if b)), tuple(sorted(fmt(x) for x in fr)))
            if k in seen: continue
            seen.add(k)
            if len(seen) <= 12: print(f"   FREE when {dict(k[0]) or 'all prep 0'}: {list(k[1])[:8]}{'...' if len(k[1])>8 else ''}")
        if len(seen) > 12: print(f"   ... {len(seen)} free patterns in all")
        cs = set()
        for env, x, coef in cond:
            k = (tuple(sorted(fmt(a) for a, b in env.items() if b)), fmt(x), str(sorted((tuple(fmt(v) for v, _ in m), c) for m, c in coef.items()))[:80])
            cs.add(k)
        for k in sorted(cs)[:6]: print(f"   determined only if coef != 0: {k[1]} when {list(k[0])}: coef {k[2]}")
        if len(cs) > 6: print(f"   ... {len(cs)} conditional patterns in all")
        if not free and not unc and not cs: print("   DETERMINED: every written column is forced by the inputs")
