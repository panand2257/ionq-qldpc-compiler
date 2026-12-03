"""Batch runner: routing v2 over QASMBench large-size, gridsynth (gridtrans) PBC lineage.

Runs notebooks/make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py once per
circuit in

    benchmark_circuits/benchmarks/qasmbench/clifford-t-pbc-gridtrans/large-size/

i.e. the gridsynth-transpiled, PBC-compatible large tier (the same folder the
main gridtrans large generator reads; the Solovay-Kitaev lineage lives in
clifford-t-pbc/ and is not touched).  Circuits run smallest QASM file first, a
failure is logged and the batch continues, and at the end the per-circuit JSONs
are aggregated into a summary table.  Same as the small-tier runner except for
TIER and EXCLUDE: the three largest files (qft_n63, qugan_n395, QV_n32) have
no result from the main gridtrans large pipeline and are not in the paper's
benchmark table, so they are skipped here too, leaving the paper's 28.

Usage (from the repo root):
    python -X utf8 -B notebooks/run_routing_v2_qasmbench_large_gridtrans.py              # run all
    python -X utf8 -B notebooks/run_routing_v2_qasmbench_large_gridtrans.py --list       # list circuits only
    python -X utf8 -B notebooks/run_routing_v2_qasmbench_large_gridtrans.py --skip-done  # resume
    python -X utf8 -B notebooks/run_routing_v2_qasmbench_large_gridtrans.py --summary    # table only

Outputs:
    final-report/routing-v2-gridtrans-v6-beta16-new/large/routing_<circuit>.json, .html  (written by the generator)
    final-report/routing-v2-gridtrans-v6-beta16-new/large/summary_qasmbench_large.csv, .md
    notebooks-v6-beta16-new/routing-v2-gridtrans/large/*.ipynb                           (written by the generator)
    notebooks/run_routing_v2_qasmbench_large_gridtrans_v6_beta16_new.log
"""
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
GENERATOR = ROOT / "notebooks" / "make_qldpc_pipeline_dp_asap_gridtrans_routing_v2_parallel.py"
LINEAGE = "clifford-t-pbc-gridtrans"      # gridsynth, PBC-compatible basis
TIER = "large"
VERSION = "v6-beta16-new"
QASM_DIR = (ROOT
            / "benchmarks" / "qasmbench" / LINEAGE / f"{TIER}-size")
SUBDIR = "routing-v2-gridtrans"            # output: final-report/<SUBDIR>-<VERSION>/<TIER>/
OUT_DIR = ROOT / "final-report" / f"{SUBDIR}-{VERSION}" / TIER
LOG = ROOT / "notebooks" / f"run_routing_v2_qasmbench_{TIER}_gridtrans_v6_beta16_new.log"
SUMMARY = OUT_DIR / f"summary_qasmbench_{TIER}"
# No main-pipeline result for these (run_all_large_gridtrans_v5.py produced no
# report), so they are absent from the paper's benchmark table.
EXCLUDE = {"qft_n63", "qugan_n395", "QV_n32"}


def check_target():
    """Fail fast unless the generator and this runner both point at gridsynth large-size."""
    src = GENERATOR.read_text(encoding="utf-8")
    assert f'"{LINEAGE}"' in src, f"generator does not read the {LINEAGE} lineage"
    assert '"small-size"' in src and "f\"{_tier}-size\"" in src, \
        "generator does not select the QASM size tier from --tier"
    assert 'f"{_subdir}-{_version}" / _tier' in src, \
        "generator does not write into a per-tier output folder"
    assert QASM_DIR.is_dir(), f"QASM directory not found: {QASM_DIR}"


def circuits():
    files = sorted(QASM_DIR.glob("*.qasm"), key=lambda f: (f.stat().st_size, f.name))
    missing = EXCLUDE - {f.stem for f in files}
    assert not missing, f"EXCLUDE names not found in {QASM_DIR}: {sorted(missing)}"
    return [f.stem for f in files if f.stem not in EXCLUDE]


def run_one(name):
    env = dict(os.environ, PYTHONUTF8="1")
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"=== {name} start {time.strftime('%H:%M:%S')} ===\n")
        fh.flush()
        rc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(GENERATOR), name,
             f"--tier={TIER}", f"--version={VERSION}", f"--subdir={SUBDIR}"],
            cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT,
        ).returncode
        dt = time.time() - t0
        fh.write(f"=== {name} done {time.strftime('%H:%M:%S')} rc={rc} ({dt:.0f}s) ===\n")
    return rc, dt


LAM_BASE, LAM_REPORT = "0", "10"           # dS and dT: lambda = LAM_REPORT relative to LAM_BASE
BETA_REPORT = "16"                         # must equal BETA in the generator
BETA_BASE = "1"                            # must equal BETA_BASE in the generator (dS baseline)


def pct(new, old):
    return None if old == 0 else 100.0 * (new - old) / old


def fmt_pct(v):
    return "n/a" if v is None else f"{v:+.1f}%"


def is_done(name):
    """A result counts as done only if it was produced at BETA_REPORT with the BETA_BASE baseline."""
    j = OUT_DIR / f"routing_{name}.json"
    if not j.exists():
        return False
    d = json.loads(j.read_text())
    return str(d["config"].get("beta")) == BETA_REPORT and BETA_BASE in d["grid"]


def summarize(names, status):
    rows = []
    for name in names:
        st, dt = status.get(name, ("not run in this batch", None))
        jpath = OUT_DIR / f"routing_{name}.json"
        row = dict(circuit=name, status=st, seconds="" if dt is None else f"{dt:.0f}")
        if st.startswith("FAILED") or not jpath.exists():
            if not jpath.exists() and not st.startswith("FAILED"):
                row["status"] = "no result"
            rows.append(row)
            continue
        d = json.loads(jpath.read_text())
        cfg = d["config"]
        # only results produced at BETA_REPORT that also hold the BETA_BASE baseline enter the table
        b = str(cfg.get("beta", "multi-beta"))
        if b != BETA_REPORT or BETA_BASE not in d["grid"]:
            row["status"] = (f"skipped: result has beta {b}, grid betas {sorted(d['grid'])}; "
                             f"expected {BETA_REPORT} with baseline {BETA_BASE}")
            rows.append(row)
            continue
        base = d["grid"][BETA_BASE][LAM_BASE]     # beta = 1,  lambda = 0  (unmodified pipeline)
        blind = d["grid"][b][LAM_BASE]            # beta = 16, lambda = 0  (routing-blind)
        aware = d["grid"][b][LAM_REPORT]          # beta = 16, lambda = 10 (routing-aware)
        row.update(qubits=d["num_qubits"], T_pprs=d["N_T_simplified"],
                   sub_batches=d["n_subbatches"], tiers=" ".join(map(str, d["tiers"])), beta=b,
                   S_base=base["S"], S_aware=aware["S"], dS_pct=pct(aware["S"], base["S"]),
                   T_blind=blind["makespan_post"], T_aware=aware["makespan_post"],
                   dT_pct=pct(aware["makespan_post"], blind["makespan_post"]),
                   L_blind=blind["L"], L_aware=aware["L"])
        rows.append(row)

    cols = ["circuit", "qubits", "T_pprs", "sub_batches", "tiers", "beta",
            "S_base", "S_aware", "dS_pct", "T_blind", "T_aware", "dT_pct", "L_blind", "L_aware",
            "status", "seconds"]
    with open(SUMMARY.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in cols})

    bs = BETA_REPORT
    head = (f"| circuit | qubits | T-PPRs | sub-batches | ΣS_τ (β={BETA_BASE}, λ={LAM_BASE}) | ΔS | "
            f"T_post (β={bs}, λ={LAM_BASE}) | ΔT | status |")
    lines = [f"# Routing v2: QASMBench {TIER}-size, gridsynth ({LINEAGE})", "",
             f"F = 10, p = 100, d = 8; cost S_τ + λ·S_0·(R_meas + 2R_circ), λ = link price as a fraction "
             f"of the clique's initial space S_0.  ΔS = ΣS_τ(β={bs}, λ={LAM_REPORT}) / "
             f"ΣS_τ(β={BETA_BASE}, λ={LAM_BASE}) − 1, relative to the unmodified pipeline; "
             f"ΔT = T_post(β={bs}, λ={LAM_REPORT}) / T_post(β={bs}, λ={LAM_BASE}) − 1, relative to "
             f"routing-blind selection at β = {bs}; T_post is the post-canon makespan.",
             "", head, "|" + "---|" * 9]
    for row in rows:
        if "S_base" not in row:
            lines.append("| " + " | ".join([row["circuit"]] + [""] * 7 + [row["status"]]) + " |")
            continue
        lines.append(
            f"| {row['circuit']} | {row['qubits']} | {row['T_pprs']} | {row['sub_batches']} | "
            f"{row['S_base']:.1f} | {fmt_pct(row['dS_pct'])} | {row['T_blind']} | "
            f"{fmt_pct(row['dT_pct'])} | {row['status']} |")
    SUMMARY.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSummary: {SUMMARY.with_suffix('.csv')}\n         {SUMMARY.with_suffix('.md')}")


def main():
    check_target()
    names = circuits()
    print(f"QASMBench {TIER}-size, {LINEAGE}: {len(names)} circuits in {QASM_DIR}")

    if "--list" in sys.argv:
        for name in names:
            print(f"  {name}")
        return 0
    if "--summary" in sys.argv:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        summarize(names, {})
        return 0

    skip_done = "--skip-done" in sys.argv
    status = {}
    LOG.write_text(f"routing v2 batch: {TIER}-size {LINEAGE}, {len(names)} circuits, "
                   f"started {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")
    t_all = time.time()
    for i, name in enumerate(names, 1):
        if skip_done and is_done(name):
            print(f"[{i}/{len(names)}] {name}: skipped (result exists)")
            status[name] = ("previous run", None)
            continue
        print(f"[{i}/{len(names)}] {name} ...", flush=True)
        rc, dt = run_one(name)
        status[name] = ("ok" if rc == 0 else f"FAILED rc={rc}", dt)
        print(f"[{i}/{len(names)}] {name}: {status[name][0]} in {dt:.0f}s", flush=True)
    print(f"\nBatch finished in {time.time() - t_all:.0f}s; log {LOG}\n")
    summarize(names, status)
    return 0 if all(s[0] in ("ok", "previous run") for s in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
