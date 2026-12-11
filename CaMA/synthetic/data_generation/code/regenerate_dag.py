"""Recompute one generated DAG exactly from its provenance.json and verify it.

generate_data.py writes dag_<k>/provenance.json with the exact command line, the base and per-DAG seeds, the
generator code version, library versions, BLAS thread settings and a sha256 for every file. This script reruns
that command for DAG k only (--dag-start k --dag-end k --force) into a scratch folder, with the recorded thread
settings, and compares every regenerated file against the recorded hashes. That covers the graph (DAG.npy), the
mechanisms (generator.pkl) and all data, including raw arrays that were pruned after conversion
(turn_into_enco_data.py --prune-raw).

Usage:
  python regenerate_dag.py <run>/dag_<k>              # regenerate into a scratch folder and verify (then delete it)
  python regenerate_dag.py <run>/dag_<k> --restore    # ... and put the pruned raw arrays back into dag_<k>
  python regenerate_dag.py <run>/dag_<k> --keep DIR   # ... and keep the regenerated copy in DIR

New data from the same causal model (graph + mechanisms + noise, from dag_<k>/generator.pkl) instead of an exact
recomputation: generate_data.py --load-from <run> with the original run's mechanism / noise / --standardize flags
(the new data is standardized with the original observational statistics, so it is in the same units). Each call
writes dag_<k>/data_interv_load<N>.npy + intervention_load<N>.csv + regime_load<N>.csv (+ args_load<N>.json):
  more observational data      --intervention --obs-data --nb-interventions 0 --nb-points 50000 --seed 11
  multi-node interventions     --intervention --nb-interventions 100 --min-nb-target 2 --max-nb-target 3
                               --nb-points 50000 --seed 12   (--struct-interv-distr normal for N(0, 1) targets)
Use a different --seed per call (the same seed draws the same samples again); --dag-start/--dag-end pick DAGs.

Exit code 0 iff every recorded file was reproduced bit for bit.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from generate_data import (PROVENANCE_FILE, _code_version, _library_versions, load_provenance,  # noqa: E402
                           sha256_file)

# regenerated in the scratch run but expected to differ: args.json records the scratch run's own
# --folder/--dag-start/--dag-end/--force
NOT_COMPARED = {'args.json'}


def _numeric_leaves(obj, path='', seen=None, out=None):
    """Every number / array / tensor reachable from obj, keyed by attribute path (cycles followed once)."""
    import numpy as np
    import torch
    out = {} if out is None else out
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        out[path] = obj.detach().cpu().numpy()
    elif isinstance(obj, np.ndarray):
        out[path] = obj
    elif isinstance(obj, (bool, int, float, str, np.number)) or obj is None:
        out[path] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numeric_leaves(v, f'{path}.{k}', seen, out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _numeric_leaves(v, f'{path}[{i}]', seen, out)
    elif hasattr(obj, '__dict__') and not isinstance(obj, type):
        _numeric_leaves(vars(obj), path, seen, out)
    return out


def same_generator(path_a, path_b):
    """generator.pkl files are compared by content: torch writes its tensors' memory addresses into the pickle
    as storage keys, so two identical generators are not byte-identical. Same graph, mechanisms (weights, GP
    fits) and noise parameters <=> every numeric leaf is equal."""
    import pickle
    import numpy as np
    with open(path_a, 'rb') as f:
        a = _numeric_leaves(pickle.load(f))
    with open(path_b, 'rb') as f:
        b = _numeric_leaves(pickle.load(f))
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.shape == y.shape
                    and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True)):
                return False
        elif x != y and not (x != x and y != y):   # NaN == NaN
            return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dag_folder', help='the dag_<k> folder to recompute')
    p.add_argument('--restore', action='store_true',
                   help='after a successful check, move the pruned raw arrays back into dag_<k>')
    p.add_argument('--keep', metavar='DIR', help='keep the regenerated run folder in DIR (default: delete it)')
    a = p.parse_args()

    dag_folder = os.path.abspath(a.dag_folder.rstrip('/'))
    prov = load_provenance(dag_folder)
    if prov is None:
        sys.exit(f'{dag_folder}: no {PROVENANCE_FILE} (generated before provenance was recorded)')
    k = prov['dag']
    run_name = os.path.basename(os.path.dirname(dag_folder))

    # --- warn about anything in the environment that differs from the original run ---
    code, versions = _code_version(), _library_versions()
    orig_code = prov['code']
    if orig_code.get('git_commit') != code['git_commit']:
        print(f"[WARN] generator code is at {code['git_commit']}, the data was made at {orig_code.get('git_commit')}"
              f" (check out that commit for an exact recomputation)")
    for name, files in (('original', orig_code.get('git_dirty_files')), ('current', code['git_dirty_files'])):
        if files:
            print(f"[WARN] the {name} generator checkout had uncommitted changes: {files}")
    for lib, ver in prov['versions'].items():
        if versions.get(lib) != ver:
            print(f'[WARN] {lib} {versions.get(lib)} here, {ver} in the original run')
    # BLAS results (the ANM's GP kernel products) depend on the thread count, which is reapplied below, and can
    # depend on the CPU's instruction set: regenerate on the original machine (or the same CPU type) when possible.
    import platform
    if platform.node() != prov.get('host'):
        print(f"[WARN] running on {platform.node()}, the data was made on {prov.get('host')}: ANM data may differ "
              f"in the last bits on a different CPU type")
    if not any(prov['threads'].values()):
        print('[WARN] the original run did not pin the BLAS thread count; ANM data may not reproduce exactly')

    # --- rerun the exact command for DAG k only, into a scratch folder on the same disk ---
    scratch = a.keep or tempfile.mkdtemp(prefix=f'.regen_{run_name}_dag{k}_', dir=os.path.dirname(os.path.dirname(dag_folder)))
    os.makedirs(scratch, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, 'generate_data.py'), *prov['command'][1:],
           '--folder', run_name, '--dag-start', str(k), '--dag-end', str(k), '--force']
    env = dict(os.environ)
    env.update({t: v for t, v in prov['threads'].items() if v is not None})
    print(f'Regenerating dag_{k} (seed {prov["seed"]["dag_seed"]}) in {scratch}')
    print(' '.join(cmd))
    r = subprocess.run(cmd, cwd=scratch, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        sys.exit('generate_data.py failed')
    new_folder = os.path.join(scratch, run_name, f'dag_{k}')

    # --- compare every recorded file ---
    mismatched = []
    for fn, rec in sorted(prov['files'].items()):
        if fn in NOT_COMPARED:
            continue
        path = os.path.join(new_folder, fn)
        same = os.path.exists(path) and sha256_file(path) == rec['sha256']
        how = ''
        if not same and fn == 'generator.pkl' and os.path.exists(path) and os.path.exists(os.path.join(dag_folder, fn)):
            same, how = same_generator(path, os.path.join(dag_folder, fn)), ' (same content; compared by value)'
        print(f"  {'identical' if same else 'DIFFERENT'}  {fn}{how if same else ''}")
        if not same:
            mismatched.append(fn)

    if mismatched:
        print(f'{len(mismatched)} file(s) not reproduced: {mismatched}')
    else:
        print(f'dag_{k} reproduced exactly ({len(prov["files"]) - len(NOT_COMPARED & set(prov["files"]))} files)')
        if a.restore and prov.get('raw_pruned'):
            for fn in prov['raw_pruned']:
                shutil.move(os.path.join(new_folder, fn), os.path.join(dag_folder, fn))
            prov['raw_pruned'] = []
            tmp = os.path.join(dag_folder, PROVENANCE_FILE + '.tmp')
            with open(tmp, 'w') as f:
                json.dump(prov, f, indent=2)
            os.replace(tmp, os.path.join(dag_folder, PROVENANCE_FILE))
            print(f'Restored the raw arrays into {dag_folder}')
    if not a.keep:
        shutil.rmtree(scratch, ignore_errors=True)
    sys.exit(1 if mismatched else 0)


if __name__ == '__main__':
    main()
