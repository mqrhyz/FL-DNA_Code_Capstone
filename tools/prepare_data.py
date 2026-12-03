"""Rebuild the prepared arrays (about 1 GB, not stored in this folder) from the raw Kaggle files and check that they
are byte-identical to the ones used in the thesis.

The raw files must be at (relative to Capstone_Code):
    datasets/creditcard.csv                                   PaySim (Kaggle "ealaxi/paysim1", file renamed)
    datasets/baf/Base.csv                                     Bank Account Fraud (Kaggle "sgpjesus/bank-account-fraud-dataset-neurips-2022")
    datasets/ieee-fraud-detection/train_transaction.csv       IEEE-CIS (Kaggle competition "ieee-fraud-detection")
    datasets/ieee-fraud-detection/train_identity.csv
A symbolic link `datasets -> ../FL-DNA/datasets` is enough when the original project folder is present.

Usage:  python tools/prepare_data.py [paysim baf ieee_cis]
The stored audit.json of each dataset holds the SHA-256 of every raw and prepared file. This script checks the raw
files first, runs core/data_prep_and_fedavg.prepare_dataset (the code that produced the thesis data) and
compares every new file with the stored hash. The stored audit.json is restored afterwards.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import data_prep_and_fedavg as p  # noqa: E402


def main(names):
    ok = True
    for d in names:
        folder = p.OUT / "prepared" / d
        audit = folder / "audit.json"
        expected = json.loads(audit.read_text())
        for rel, h in expected["raw_sha256"].items():
            path = ROOT / rel
            if not path.exists():
                sys.exit(f"{d}: missing raw file {rel}")
            if p.sha(path) != h:
                sys.exit(f"{d}: raw file {rel} differs from the one used in the thesis (SHA-256 mismatch)")
        print(f"{d}: raw files match, preparing ...", flush=True)
        backup = folder / "audit.thesis.json"
        shutil.copy2(audit, backup)
        audit.unlink()
        try:
            p.prepare_dataset(d)
        finally:
            shutil.copy2(backup, audit)
            backup.unlink()
        for rel, h in expected["prepared_sha256"].items():
            same = p.sha(folder / rel) == h
            ok &= same
            print(f"  {'OK      ' if same else 'MISMATCH'} {rel}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1:] or list(p.DATASETS))
