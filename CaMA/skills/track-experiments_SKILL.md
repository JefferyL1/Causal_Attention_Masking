---
name: tracking-experiments
description: Keeps track of previous runs of experiments across all four clusters (uhler8, uhler10, uhler11, uhler12). Saves the status, output directories, data input directories, time run, and natural language description of the purpose of the experiment. Use when the run-jobs-on-gpu skill hands over a launch, when asked to update / refresh RUNS.md or the list of runs, or to answer "what did we run", "where are the results of X", or "what was this run for". Covers CaMA runs only, not the baselines.
---

# Tracking Experiments

## Goal
Keep `CaMA/synthetic/RUNS.md` an accurate record of every CaMA run on the four clusters: what it tested
and why, where its data and outputs are, when it ran, and its status. This is the only
skill that edits `RUNS.md`. It edits only that record: it never starts, stops, moves, copies or deletes
runs or results.

## Before you start:
- Inputs: one of
  - **a hand-off from run-jobs-on-gpu**: purpose, what was launched (data, λ, number of runs), host and GPUs,
    output folder, launcher log, start time, ETA; or
  - **a refresh request** ("update RUNS.md", "what's the state of all runs?"): check every host; or
  - **a question** about past runs: answer from `RUNS.md`, checking on the machines if it may be stale.
- Read `CaMA/synthetic/RUNS.md` first: its snapshot date, the **CaMA runs** section (below) and the
  existing entries, so you update an entry instead of adding a duplicate.
- The purpose of a run is the one thing the machines cannot tell you. Take it from the hand-off or the
  user. If it is missing, ask; never invent one.

## The record
One entry per launch, in the **CaMA runs** section of `RUNS.md` (create the section if it does not
exist; leave the other sections unchanged). The section has two headings, `### Running` and
`### History`; running entries go under Running, finished, failed or stopped ones under History, newest
first. `CaMA/synthetic/RUNS.md` in this repo is a worked example of the format.

```markdown
#### <short name, e.g. NN rerun at λ 0.03, 10–100 nodes>
- **Purpose:** <one or two sentences: the question this run answers, e.g. "rerun NN at the λ picked
  by the λ sweep, reusing the main sweep's Phase 1">
- **Status:** running | done | failed | stopped — <done>/<total> done, <failed> failed (as of <time, host clock>)
- **Host · GPUs:** <host> · <GPUs>
- **Launcher:** `<script>` with <settings that differ from its defaults>; log `<launcher log path>`
- **Data:** `<data root>` (<graphs>, <noise types>, <node sizes>, shifted/knockout, % intervened)
- **Output:** `<output root>` (Phase 2 folder `<graph_learning…>`; Phase 1 reused from `<P1_BASE>` if set)
- **Time:** started <start>; finished <end> (<total runtime>), or ETA <time>
- **Copies:** <other hosts/paths holding these results, or none>
```

Write full paths with the host named (`uhler8 /data/...`), or `<root>` from the paths table at the top of
`RUNS.md`. Give times on the host's own clock, with the host.

## Steps

### 1. Collect the facts from the run itself
Use the hand-off where it has them, but check each against the run's own records. Read-only SSH, one call
per host, all in parallel (`-o BatchMode=yes -o ConnectTimeout=10`).
- **`code_version.txt`** in each output root: `run_common.sh` adds one line per launch with the start
  time, host, K, shifted/knockout, data root and node sizes (it also holds code details, which this
  record does not use). This is the main source for Data and the start time.
- **Launcher log header:** output root per graph (`<graph>: data … out …`), `N job(s) to run, M already
  done, W waiting for data` (total = N + M). For a running launcher, the log path is
  `readlink /proc/<launcher pid>/fd/1`.
- **Progress:** done / failed / running counts as in step 2 of the checking-status-of-jobs skill (non-empty
  `metrics_log.json` in this run's Phase 2 folder; `timing.json` with `phase1_failed` or `phase2_failed`).
- **End time and runtime:** the last `end` and the summed `total_seconds` in `job_times.csv` at the output
  root.

### 2. Find runs that are not recorded (refresh only)
On each host, list CaMA output roots: folders that hold a `code_version.txt` under `<root>`
(`find <root> -maxdepth 6 -name code_version.txt`), plus any live `train_then_discover.py` process.
- An output root or a running process with no entry in `RUNS.md`: add an entry with everything step 1
  gives, and mark its purpose as unknown. List it in the report and ask the user what it was for.
- An entry whose output root no longer exists on that host: do not delete the entry. Mark it
  "output not found on <host> (<date>)" and ask the user.

### 3. Write the entries
- New launch: add an entry under **Running**. A relaunch of the same launcher with the same settings and
  output root (resuming an interrupted run) is not a new run: update its existing entry and add the
  relaunch time, and move it back to **Running** if it was under History. `code_version.txt` gets a
  new line for each relaunch, so do not count its lines as separate runs.
- Status changed: update counts and the "as of" time. When done / failed / stopped, fill in the end
  time and runtime and move the entry to **History**. A launcher with no live process and jobs left is
  **stopped**, not done.
- Copies made by the user (e.g. finished runs copied to uhler8): add them under **Copies**.
- Update the snapshot date at the top of `RUNS.md`.
- Never remove an entry or rewrite another entry's purpose without asking. Change only what the
  machines show has changed.

### 4. Report
Tell the user, in a few lines: entries added, entries updated (old → new status), runs found with no
entry or no purpose, entries whose outputs are missing, and anything you could not reach.

## Rules
- Only edit `CaMA/synthetic/RUNS.md`, and only its CaMA runs section and snapshot date. Leave the other
  sections (paths, selected λ) as they are.
- Read-only on the hosts: never start, kill, move, copy or delete runs or results. If something should be
  done (e.g. copy results to uhler8), recommend it and leave it to the user.
- Facts come from the machines; the purpose comes from the user. When they disagree with the hand-off,
  record what the machines show and say so.
- Do not commit `RUNS.md` unless the user asks.
