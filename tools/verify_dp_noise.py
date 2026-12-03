"""Recompute the Gaussian DP noise level of every epsilon used in the thesis from the zCDP formula and compare it with
the value stored in the experiment code (DP_SD, noise SD for C = 0.01).

Usage (from Capstone_Code):  python tools/verify_dp_noise.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.privacy.zcdp_accountant import account          # noqa: E402
from experiments.step01_paysim_core import DP_SD          # noqa: E402

bad = 0
print(f"{'epsilon':>9}  {'sigma':>9}  {'noise SD (C=0.01)':>18}  {'in code':>12}  certified eps")
for eps in sorted(DP_SD):
    a = account(eps)
    rel = abs(a["noise_sd"] - DP_SD[eps]) / a["noise_sd"]
    ok = rel < 5e-4                                        # eps 1 and 3 are stored rounded to 4 digits
    bad += not ok
    print(f"{eps:>9}  {a['sigma']:>9.4f}  {a['noise_sd']:>18.10f}  {DP_SD[eps]:>12.10f}  {a['certified_epsilon']:.6g}"
          f"  {'OK' if ok else 'MISMATCH'}")
print(f"\n{len(DP_SD) - bad} / {len(DP_SD)} noise levels match the zCDP formula.")
sys.exit(1 if bad else 0)
