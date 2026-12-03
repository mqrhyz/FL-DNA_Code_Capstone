"""Spot re-run: train one federation with DNA mutation and one with Gaussian DP, run one record through TabLeak and the
two aware decoders, and redo every ratio recovery with the thesis code, then compare with the stored
result. Outputs go to a temporary folder; the stored artifacts are not touched.

Usage (from Capstone_Code, after tools/prepare_data.py):
    python tools/reproduce_check.py            # PaySim, p = 0.35 and DP eps 5000, seed 321000, record 9
    python tools/reproduce_check.py --seed 321004 --target 7 --arm dnamut_r3_p0.50
Takes about 6-8 minutes (the data must be prepared first) on a laptop CPU.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def child(kind, arm, seed, target, out):
    """Runs in a fresh interpreter: the project's `models` package and TabLeak's `models` cannot share a process."""
    sys.path.insert(0, str(ROOT))
    from experiments import step01_paysim_core as ms
    from experiments.step04_range_followup import C_MED
    if kind in ("aware", "bayes"):
        from experiments import step05_aware_recovery as fin
        fin.fu.tableak_dir = lambda dataset: Path(out) / "tableak"   # aware/bayes jobs write under tableak_dir
        (fin.aware_job if kind == "aware" else fin.bayes_job)(arm, target, "paysim")
        return
    if kind == "ratio":
        from experiments import step07_robustness as rb
        from experiments import step04_range_followup as fu
        fu.RANGE_OUT = Path(out)                # ratio writes ratio_followup_<dataset>.json under RANGE_OUT
        rb.ratio()
        return
    if kind == "dp":
        ms.train_job("dp", int(arm.split("eps")[1]), seed, out, C_MED["paysim"], "paysim", 3)
        return
    p = float(arm.split("_p")[1])
    if kind == "utility":
        ms.train_job("mutr3", p, seed, out, C_MED["paysim"], "paysim", 3)
    else:
        ms.OUT = Path(out)                      # tableak_job writes under OUT/tableak/<arm>/
        ms.tableak_job(arm, target, "paysim", C_MED["paysim"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="dnamut_r3_p0.35")
    ap.add_argument("--dp", default="dp_eps5000")
    ap.add_argument("--seed", type=int, default=321000)
    ap.add_argument("--target", type=int, default=9)   # record 9: plain, JS and Bayes all differ
    ap.add_argument("--child", nargs=4)
    a = ap.parse_args()
    if a.child:
        kind, arm, seed, rest = a.child
        child(kind, arm, int(seed), int(rest.split("|")[0]), rest.split("|")[1])
        return
    A = ROOT / "results/thesis_runs"
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        util_out = str(Path(tmp) / "utility.json")
        subprocess.run([sys.executable, __file__, "--child", "utility", a.arm, str(a.seed), f"0|{util_out}"], check=True)
        new = json.loads(Path(util_out).read_text())["test"]["f1"]
        old = json.loads((A / "range/utility" / a.arm / f"{a.seed}.json").read_text())["test"]["f1"]
        same = abs(new - old) < 1e-9
        ok &= same
        print(f"{'OK      ' if same else 'DIFFERENT'} F1 {a.arm} seed {a.seed}: stored {old:.6f}, re-run {new:.6f}")

        dp_out = str(Path(tmp) / "dp.json")
        subprocess.run([sys.executable, __file__, "--child", "dp", a.dp, str(a.seed), f"0|{dp_out}"], check=True)
        new = json.loads(Path(dp_out).read_text())["test"]["f1"]
        old = json.loads((A / "range/utility" / a.dp / f"{a.seed}.json").read_text())["test"]["f1"]
        same = abs(new - old) < 1e-9
        ok &= same
        print(f"{'OK      ' if same else 'DIFFERENT'} F1 {a.dp} seed {a.seed}: stored {old:.6f}, re-run {new:.6f}")

        subprocess.run([sys.executable, __file__, "--child", "tableak", a.arm, "0", f"{a.target}|{tmp}"], check=True)
        new = json.loads((Path(tmp) / "tableak" / a.arm / f"target_{a.target:03d}.json").read_text())["accuracy"]
        old = json.loads((A / "tableak" / a.arm / f"target_{a.target:03d}.json").read_text())["accuracy"]
        same = abs(new - old) < 1e-9
        ok &= same
        print(f"{'OK      ' if same else 'DIFFERENT'} TabLeak {a.arm} record {a.target}: stored {old:.2f}%, re-run {new:.2f}%")
        for kind, sub in (("aware", "aware"), ("bayes", "aware_bayes")):
            subprocess.run([sys.executable, __file__, "--child", kind, a.arm, "0", f"{a.target}|{tmp}"], check=True)
            new = json.loads((Path(tmp) / "tableak" / sub / a.arm / f"target_{a.target:03d}.json").read_text())["accuracy"]
            old = json.loads((A / "tableak" / sub / a.arm / f"target_{a.target:03d}.json").read_text())["accuracy"]
            same = abs(new - old) < 1e-9
            ok &= same
            print(f"{'OK      ' if same else 'DIFFERENT'} Aware ({sub}) {a.arm} record {a.target}: stored {old:.2f}%, re-run {new:.2f}%")

        ratio_dir = Path(tmp) / "ratio"
        ratio_dir.mkdir()
        subprocess.run([sys.executable, __file__, "--child", "ratio", "-", "0", f"0|{ratio_dir}"], check=True,
                       stdout=subprocess.DEVNULL)
        for d in ("paysim", "baf", "ieee_cis"):
            new = json.loads((ratio_dir / f"ratio_followup_{d}.json").read_text())
            old = json.loads((A / f"range/ratio_followup_{d}.json").read_text())
            same = new == old
            ok &= same
            print(f"{'OK      ' if same else 'DIFFERENT'} Ratio, all {len(old)} settings x 39 records, {d}: "
                  f"{'identical' if same else 'differs'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
