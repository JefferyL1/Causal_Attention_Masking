import argparse
import hashlib
import json
import os
import glob
import numpy as np
import pandas as pd
import re


def turn_into_enco_data(path_to_dag, path_to_obs, path_to_int, path_to_int_description,
                        path_to_obs_context=None, path_to_int_context=None,
                        context_dag_paths=None, path_to_endogenous=None,
                        path_output=None, path_output_context_edges=None,
                        path_to_standardization=None, float32=False):
    """Turns raw dataset files into an ENCO npz object.

    Supports three modes detected from optional arguments:
      - Exogenous context: pass path_to_obs_context, path_to_int_context, context_dag_paths
      - Endogenous context: pass path_to_endogenous
      - No context: omit all optional args

    path_to_standardization: the dag folder's standardization.npz (written by generate_data.py --standardize).
    If given, its per-variable statistics are stored in the output as 'standardization_mean' and
    'standardization_std', so the data can be mapped back to the generator's units:
        raw = data * standardization_std + standardization_mean   (for data_obs and data_int alike)

    float32: store data_obs / data_int as float32 (half the size; the model casts to float32 on load anyway).
    The graph and the standardization statistics stay in their original dtype.
    """
    adj_matrix = np.load(path_to_dag)
    data_obs = np.load(path_to_obs)
    data_int = np.load(path_to_int)
    int_info = pd.read_csv(path_to_int_description, header=None)

    # Pre-compute per-node boolean masks (shared by data and context bucketing)
    n_nodes = adj_matrix.shape[0]
    node_masks = []
    for i in range(n_nodes):
        mask = (int_info[0] == i).values
        padded = np.zeros(len(data_int), dtype=bool)
        padded[:len(mask)] = mask
        node_masks.append(padded)

    # Build interventional dataset of shape (node, sample, feature). Not every node is
    # guaranteed to have interventional samples (e.g. Sachs only intervenes on a subset
    # of proteins) -- pad short/empty nodes with NaN out to the longest node's sample
    # count instead of truncating everyone down to the shortest (which would zero out
    # data_int entirely if even one node has no interventional data).
    data_by_node_int = [data_int[m] for m in node_masks]
    max_len = max(arr.shape[0] for arr in data_by_node_int)
    n_features = data_int.shape[1]
    int_data_stacked = np.full((n_nodes, max_len, n_features), np.nan)
    for i, arr in enumerate(data_by_node_int):
        int_data_stacked[i, :arr.shape[0]] = arr

    save_kwargs = dict(adj_matrix=adj_matrix, data_obs=data_obs, data_int=int_data_stacked)

    if path_to_obs_context is not None and path_to_int_context is not None:
        obs_context = pd.read_csv(path_to_obs_context, header=None)
        int_context = pd.read_csv(path_to_int_context, header=None)

        # Bucket int context labels the same way as int data; pad with -1 (the
        # no-context sentinel used elsewhere) instead of truncating to the shortest node.
        int_context_by_node = [int_context.iloc[m, 0].values for m in node_masks]
        int_context_stacked = np.full((n_nodes, max_len), -1, dtype=int)
        for i, arr in enumerate(int_context_by_node):
            int_context_stacked[i, :len(arr)] = arr

        save_kwargs['data_obs_context'] = obs_context.iloc[:, 0].values
        save_kwargs['data_int_context'] = int_context_stacked

        if context_dag_paths:
            context_dags_arr = np.stack([np.load(p) for p in context_dag_paths], axis=0)
            save_kwargs['context_dags'] = context_dags_arr

            # Context-dependent edges: present in some contexts but not all
            any_present = context_dags_arr.any(axis=0)
            all_present = context_dags_arr.all(axis=0)
            variable_mask = any_present & ~all_present
            rows = []
            for (src, tgt) in np.argwhere(variable_mask):
                contexts = [int(ctx_idx) + 1 for ctx_idx in np.where(context_dags_arr[:, src, tgt])[0]]
                rows.append((int(src), int(tgt), contexts))
            ctx_edge_df = pd.DataFrame(rows, columns=['source', 'target', 'context'])
            if path_output_context_edges is not None:
                ctx_edge_df.to_csv(path_output_context_edges, index=False)

    if path_to_endogenous is not None:
        endo_df = pd.read_csv(path_to_endogenous)
        save_kwargs['endogenous_edges'] = endo_df[['parent', 'child', 'gate_node', 'threshold', 'edge_exists_above']].values

    if path_to_standardization is not None:
        with np.load(path_to_standardization) as st:
            save_kwargs['standardization_mean'] = st['mean']
            save_kwargs['standardization_std'] = st['std']

    if float32:
        for k in ('data_obs', 'data_int'):
            save_kwargs[k] = save_kwargs[k].astype(np.float32)

    np.savez(path_output, **save_kwargs)
    print(f"Saved to {path_output}")


def _discover_dag_folders(input_dir):
    """Find dag_i/ subfolders under input_dir, sorted by index."""
    pattern = re.compile(r"dag_(\d+)$")
    found = []
    for name in os.listdir(input_dir):
        full = os.path.join(input_dir, name)
        m = pattern.fullmatch(name)
        if m and os.path.isdir(full):
            found.append((int(m.group(1)), full))
    return sorted(found)


def _discover_interv_tags(dag_folder):
    """Find every data_interv*.npy variant in a dag folder. Returns a list of tags:
    '' for the untagged file (plain run), or e.g. 'single'/'multi'/'load1'/'load1_single'
    for --intervene-all and/or --load-from generated variants."""
    tags = []
    for f in sorted(glob.glob(os.path.join(dag_folder, "data_interv*.npy"))):
        m = re.fullmatch(r"data_interv(?:_(.+))?\.npy", os.path.basename(f))
        if m:
            tags.append(m.group(1) or '')
    return tags


PROVENANCE_FILE = "provenance.json"   # written by code/generate_data.py


def _sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _is_raw_array(fn):
    return fn.endswith(".npy") and (fn == "data.npy" or fn.startswith("data_interv"))


def _record_and_prune(dag_folder, outputs, float32, prune_raw):
    """Record the converted npz files in the dag folder's provenance.json and, with prune_raw, delete the raw
    arrays (data.npy, data_interv*.npy). Pruning needs a provenance.json whose sha256 for each raw array matches
    the file on disk, so the array can be regenerated and verified exactly (code/regenerate_dag.py)."""
    prov_path = os.path.join(dag_folder, PROVENANCE_FILE)
    if not os.path.exists(prov_path):
        if prune_raw:
            print(f"Not pruning {dag_folder}: no {PROVENANCE_FILE} (could not regenerate the raw arrays)")
        return
    with open(prov_path) as f:
        prov = json.load(f)
    prov["enco_npz"] = {os.path.basename(p): {"sha256": _sha256(p), "bytes": os.path.getsize(p),
                                              "float32": bool(float32)} for p in outputs}
    if prune_raw:
        raw = sorted(fn for fn in os.listdir(dag_folder) if _is_raw_array(fn))
        bad = [fn for fn in raw if prov["files"].get(fn, {}).get("sha256") != _sha256(os.path.join(dag_folder, fn))]
        if bad:
            print(f"Not pruning {dag_folder}: {bad} not recorded in {PROVENANCE_FILE} or changed since")
        else:
            for fn in raw:
                os.remove(os.path.join(dag_folder, fn))
            prov["raw_pruned"] = sorted(set(prov.get("raw_pruned", [])) | set(raw))
            print(f"Pruned {raw} from {dag_folder} (regenerate with code/regenerate_dag.py {dag_folder})")
    tmp = prov_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(prov, f, indent=2)
    os.replace(tmp, prov_path)


def main():
    parser = argparse.ArgumentParser(description="Convert data to ENCO npz format")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Path to a run directory containing dag_1/, dag_2/, ... subfolders")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to output directory")
    parser.add_argument("--float32", action="store_true",
                        help="Store data_obs/data_int as float32 (half the size).")
    parser.add_argument("--dag", type=int, action="append", default=None, metavar="K",
                        help="Only convert dag_<K> (repeatable). Default: every dag_* folder. Lets several jobs "
                             "that each generate one DAG of the same run convert their own DAG concurrently.")
    parser.add_argument("--name", action="append", default=[], metavar="TAG=NAME",
                        help="Name the output for an interventional tag dag_<k>_<NAME>.npz instead of "
                             "dag_<k>[_<TAG>]_data.npz; the untagged (primary) data is TAG ''. Repeatable, e.g. "
                             "--name =shifted --name normal=knockout.")
    parser.add_argument("--prune-raw", action="store_true",
                        help="After a DAG converts successfully, delete its raw arrays (data.npy, "
                             "data_interv*.npy). Requires the provenance.json written by generate_data.py; "
                             "code/regenerate_dag.py recomputes them exactly.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    names = {}
    for item in args.name:
        tag, sep, name = item.partition("=")
        if not sep or not name:
            parser.error(f"--name expects TAG=NAME (TAG may be empty), got {item!r}")
        names[tag] = name

    dag_dirs = _discover_dag_folders(args.input_dir)
    if args.dag is not None:
        dag_dirs = [(i, d) for i, d in dag_dirs if i in set(args.dag)]
    if not dag_dirs:
        print(f"No dag_* folders found in {args.input_dir}")
        return

    print(f"Found {len(dag_dirs)} datasets: indices {[i for i, _ in dag_dirs]}")

    for i, dag_folder in dag_dirs:
        dag_path      = os.path.join(dag_folder, "DAG.npy")
        obs_data_path = os.path.join(dag_folder, "data.npy")

        if not os.path.exists(dag_path) or not os.path.exists(obs_data_path):
            print(f"Skipping dag_{i}, missing DAG.npy/data.npy in {dag_folder}")
            continue

        # Detect context/endogenous type from optional files (shared across all interventional tags)
        obs_ctx_path = os.path.join(dag_folder, "context_obs.csv")
        endo_path    = os.path.join(dag_folder, "endogenous.csv")
        endogenous   = os.path.exists(endo_path)
        std_path     = os.path.join(dag_folder, "standardization.npz")   # generate_data.py --standardize
        std_path     = std_path if os.path.exists(std_path) else None

        ctx_dag_files = sorted(glob.glob(os.path.join(dag_folder, "DAG_context*.npy")),
                               key=lambda p: int(re.search(r"context(\d+)", p).group(1)))

        tags = _discover_interv_tags(dag_folder)
        if not tags:
            print(f"Skipping dag_{i}, no data_interv*.npy found in {dag_folder}")
            continue

        outputs, ok = [], True
        for tag in tags:
            suf = f"_{tag}" if tag else ""
            int_data_path = os.path.join(dag_folder, f"data_interv{suf}.npy")
            int_metadata  = os.path.join(dag_folder, f"intervention{suf}.csv")
            int_ctx_path  = os.path.join(dag_folder, f"context_interv{suf}.csv")

            if not os.path.exists(int_metadata):
                print(f"Skipping dag_{i} tag '{tag}', missing {int_metadata}")
                ok = False
                continue

            exogenous = os.path.exists(obs_ctx_path) and os.path.exists(int_ctx_path)
            context_dag_paths = ctx_dag_files if (exogenous and ctx_dag_files) else None

            label = f"dag_{i}" + (f" [{tag}]" if tag else "")
            if exogenous:
                print(f"Processing {label} (exogenous context, {len(context_dag_paths or [])} context DAGs)...")
            elif endogenous:
                print(f"Processing {label} (endogenous context)...")
            else:
                print(f"Processing {label} (no context)...")

            out_name = f"dag_{i}_{names[tag]}.npz" if tag in names else f"dag_{i}{suf}_data.npz"
            output_path = os.path.join(args.output_dir, out_name)
            ctx_edges_path = (os.path.join(args.output_dir, f"dag_{i}{suf}_context_edges.csv")
                              if exogenous else None)

            try:
                turn_into_enco_data(
                    dag_path, obs_data_path, int_data_path, int_metadata,
                    path_to_obs_context=obs_ctx_path if exogenous else None,
                    path_to_int_context=int_ctx_path if exogenous else None,
                    context_dag_paths=context_dag_paths,
                    path_to_endogenous=endo_path if endogenous else None,
                    path_output=output_path,
                    path_output_context_edges=ctx_edges_path,
                    path_to_standardization=std_path,
                    float32=args.float32,
                )
                outputs.append(output_path)
            except Exception as e:
                print(f"Failed to convert {label}: {e}")
                ok = False

        if ok:
            _record_and_prune(dag_folder, outputs, args.float32, args.prune_raw)
        elif args.prune_raw:
            print(f"Not pruning {dag_folder}: a conversion failed")


if __name__ == "__main__":
    main()
