#!/usr/bin/env python3
"""Mutation run over the step-4 statement binding (`machine/zk_rec.rs`): each mutant drops or
swaps one line, rebuilds, runs the `zk_statement` tests, and records killed / survived.
Usage: mutate_statement.py <src-root> <log-dir>   (needs the cargo env of the caller)."""
import subprocess, sys, os, shutil
src, logdir = sys.argv[1], sys.argv[2]
f = os.path.join(src, 'crates/recursion/circuit/src/machine/zk_rec.rs')
orig = open(f).read()
M = [
 ('drop is_complete==1', 'builder.assert_felt_eq(pv.is_complete, C::F::ONE);', ''),
 ('drop contains_execution_shard==1', 'builder.assert_felt_eq(pv.contains_execution_shard, C::F::ONE);', ''),
 ('drop digest compare', 'builder.assert_felt_eq(*a, *b);', ''),
 ('drop every-slot compare', 'builder.assert_felt_eq(r, *c);', ''),
 ('drop both compares', None, None),
 ('no committed_value_digest copy', 'statement.committed_value_digest = pv.committed_value_digest;', ''),
 ('no zkm_vk_digest copy', 'statement.zkm_vk_digest = pv.zkm_vk_digest;', ''),
 ('no vk_root copy', 'statement.vk_root = pv.vk_root;', ''),
 ('no exit_code copy', 'statement.exit_code = pv.exit_code;', ''),
 ('is_complete = zero', 'statement.is_complete = one;', 'statement.is_complete = zero;'),
 ('trust child digest', 'statement.digest = root_public_values_digest::<C, H>(builder, &statement);', 'statement.digest = pv.digest;'),
 ('vk_digest from vk_root', 'statement.zkm_vk_digest = pv.zkm_vk_digest;', 'statement.zkm_vk_digest = pv.vk_root;'),
 ('drop vk_root pin', 'builder.assert_felt_eq(*v, e);', ''),
 ('drop exit pin', 'builder.assert_felt_eq(statement.exit_code, C::F::ZERO);', ''),
 ('exit pin to one', 'builder.assert_felt_eq(statement.exit_code, C::F::ZERO);', 'builder.assert_felt_eq(statement.exit_code, C::F::ONE);'),
 ('drop pins and every-slot compare', None, None),
]
res = []
try:
    for i, (name, a, b) in enumerate(M):
        s = orig
        if name == 'drop both compares':
            s = s.replace('builder.assert_felt_eq(*a, *b);', '').replace('builder.assert_felt_eq(r, *c);', '')
        elif name == 'drop pins and every-slot compare':
            s = s.replace('builder.assert_felt_eq(*v, e);', '').replace('builder.assert_felt_eq(r, *c);', '')
        else:
            assert s.count(a) == 1, name
            s = s.replace(a, b)
        open(f, 'w').write(s)
        log = os.path.join(logdir, f'mut{i:02d}.log')
        r = subprocess.run(f"nice -n 15 cargo test --release -p zkm-recursion-circuit --lib zk_statement -- --test-threads 4 > {log} 2>&1", shell=True, cwd=src)
        txt = open(log).read()
        if 'could not compile' in txt or 'error[' in txt: verdict = 'BUILD-FAIL'
        elif r.returncode == 0: verdict = 'SURVIVED'
        else: verdict = 'KILLED'
        res.append((name, verdict)); print(f'{i:02d} {verdict:10} {name}', flush=True)
finally:
    open(f, 'w').write(orig)
print('killed', sum(v == 'KILLED' for _, v in res), 'survived', sum(v == 'SURVIVED' for _, v in res), 'of', len(res))
