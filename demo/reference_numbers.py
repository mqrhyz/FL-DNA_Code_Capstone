"""Reference results and dataset checks, read from the thesis artifacts when the backend starts.

Nothing here is typed in by hand: every value is computed from a result file, and each row records the file,
the field it came from and the value printed in the thesis (main_capstone.tex) so a reviewer can check it.
"""
import hashlib
import json
import statistics
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # Capstone_Code/
ART = ROOT / "results/thesis_runs/range"
PREP = ROOT / "results/prepared_data/prepared/paysim"
FRESH_ARMS = {"unprotected": "noclip", "dna": "dnamut_r3_p0.35", "dp": "dp_eps5000", "local": "local_only"}
NAMES = {"unprotected": "Không bảo vệ", "dna": "Đột biến DNA (p = 0,35)", "dp": "Gaussian DP (ε = 5000)", "local": "Huấn luyện cục bộ"}
THESIS_F1 = {"unprotected": "không in; Bảng RQ1 in 0,778 (seed chọn lọc, có cắt C)", "dna": "Bảng RQ2: 0,744",
             "dp": "Bảng RQ2: 0,618", "local": "không in; chú thích Bảng RQ2 in 0,774 (seed chọn lọc)"}


def rel(path):
    return str(Path(path).relative_to(ROOT))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def vi(x, d):
    return f"{x:.{d}f}".replace(".", ",")


@lru_cache(None)
def load():
    rows = []      # what the "Nguồn số liệu" table shows

    # F1: mean test F1 of the 3 organizations per seed, then mean over the 11 fresh seeds (321100-321110)
    f1, seeds = {}, {}
    for key, arm in FRESH_ARMS.items():
        files = sorted((ART / "fresh" / arm).glob("*.json"))
        per_seed = [statistics.mean(c["test"]["f1"] for c in _json(f)["clients"]) for f in files]
        f1[key], seeds[key] = statistics.mean(per_seed), len(per_seed)
        rows.append({"metric": f"F1 · {NAMES[key]}", "value": vi(f1[key], 3),
                     "file": f"{rel(ART / 'fresh' / arm)}/*.json ({len(files)} file)",
                     "field": "clients[].test.f1: TB 3 tổ chức, rồi TB các seed", "thesis": THESIS_F1[key]})

    # Recovery (feature accuracy, 39 fixed records, batch 1): plain TabLeak and mechanism-aware maximum
    final = _json(ART / "final/final_summary.json")["rq1"]["paysim"]
    grid = _json(ART / "ptune/ptune_summary.json")["datasets"]["paysim"]["grid"]["dnamut_r3_p0.35"]
    dp = _json(ART / "dpfine/dpfine_summary.json")["datasets"]["paysim"]["dp"]["dp_eps5000"]
    recovery = {"unprotected": {"plain": final["unprotected"]["tableak"], "aware": None},
                "dna": {"plain": grid["tableak"], "aware": grid["tableak_aware"]},
                "dp": {"plain": dp["tableak"], "aware": dp["tableak_aware"]}}
    guess = float(final["guess"][1])
    for label, value, path, field, thesis in (
            ("Khôi phục TabLeak · Không bảo vệ", recovery["unprotected"]["plain"], ART / "final/final_summary.json",
             "rq1.paysim.unprotected.tableak", "Bảng RQ1: 100"),
            ("Khôi phục TabLeak · Đột biến DNA", recovery["dna"]["plain"], ART / "ptune/ptune_summary.json",
             "datasets.paysim.grid.dnamut_r3_p0.35.tableak", "Bảng RQ1: 63,0"),
            ("Khôi phục aware · Đột biến DNA", recovery["dna"]["aware"], ART / "ptune/ptune_summary.json",
             "datasets.paysim.grid.dnamut_r3_p0.35.tableak_aware", "Bảng RQ1 và RQ2: 65,0"),
            ("Khôi phục TabLeak · Gaussian DP", recovery["dp"]["plain"], ART / "dpfine/dpfine_summary.json",
             "datasets.paysim.dp.dp_eps5000.tableak", "không in"),
            ("Khôi phục aware · Gaussian DP", recovery["dp"]["aware"], ART / "dpfine/dpfine_summary.json",
             "datasets.paysim.dp.dp_eps5000.tableak_aware", "Bảng RQ2: 61,0"),
            ("Mốc đoán cố định (bản ghi TB/mode tập train)", guess, ART / "final/final_summary.json",
             "rq1.paysim.guess", "Mục phương pháp: 66,7")):
        rows.append({"metric": label, "value": vi(value, 1) + "%", "file": rel(path), "field": field, "thesis": thesis})

    # Dataset: re-hash every prepared file against the audit written when the split was made
    audit = _json(PREP / "audit.json")
    ok = sum(sha256(PREP / name) == digest for name, digest in audit["prepared_sha256"].items())
    total = len(audit["prepared_sha256"])
    parts = audit["selected_partitions"]
    dataset = {"ok": ok, "total": total, "rows_raw": audit["row_count"], "fraud_rate": audit["fraud_rate"],
               "split": audit["split_contract"], "parts": {k: v["rows"] for k, v in parts.items()},
               "overlap": sum(audit["source_overlap"].values())}
    rows.append({"metric": "Toàn vẹn tập dữ liệu (SHA-256)", "value": f"{ok}/{total} file khớp", "file": rel(PREP / "audit.json"),
                 "field": "prepared_sha256, băm lại lúc khởi động", "thesis": ""})
    rows.append({"metric": "Chia tập train / validation / test", "value":
                 f"{parts['train']['rows']:,} / {parts['validation']['rows']:,} / {parts['test']['rows']:,}".replace(",", "."),
                 "file": rel(PREP / "audit.json"),
                 "field": f"selected_partitions; {audit['split_contract']}; trùng lặp {dataset['overlap']}", "thesis": ""})
    return {"f1": f1, "seeds": seeds, "recovery": recovery, "guess": guess, "threshold": guess + 5, "dataset": dataset,
            "rows": rows, "names": NAMES}


PHRASES_EN = [   # longest first; the rows above are built only from these pieces, numbers and file paths
    ("không in; chú thích Bảng RQ2 in", "not printed; Table RQ2 caption prints"), ("không in; Bảng RQ1 in", "not printed; Table RQ1 prints"),
    ("(seed chọn lọc, có cắt C)", "(selected seeds, with clipping C)"), ("(seed chọn lọc)", "(selected seeds)"),
    ("clients[].test.f1: TB 3 tổ chức, rồi TB các seed", "clients[].test.f1: mean of 3 organisations, then mean over seeds"),
    ("Mốc đoán cố định (bản ghi TB/mode tập train)", "Fixed-guess baseline (train mean/mode record)"),
    ("Mục phương pháp", "Methods section"), ("Bảng RQ1 và RQ2", "Tables RQ1 and RQ2"), ("Bảng RQ1", "Table RQ1"), ("Bảng RQ2", "Table RQ2"),
    ("Toàn vẹn tập dữ liệu (SHA-256)", "Dataset integrity (SHA-256)"), ("file khớp", "files match"),
    ("prepared_sha256, băm lại lúc khởi động", "prepared_sha256, re-hashed at start-up"),
    ("Chia tập train / validation / test", "Train / validation / test split"), ("trùng lặp", "overlap"),
    ("Khôi phục", "Recovery"), ("Đột biến DNA", "DNA mutation"), ("Không bảo vệ", "Unprotected"),
    ("Huấn luyện cục bộ", "Local training"), ("không in", "not printed"), ("file)", "files)"),
]


def english(text):
    """English version of a Data sources cell: phrase table, then Vietnamese number style (1.234,5) to English (1,234.5)."""
    import re
    for vi_, en_ in PHRASES_EN:
        text = text.replace(vi_, en_)
    text = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "\x00", text)   # thousands dot -> placeholder
    text = re.sub(r"(?<=\d),(?=\d)", ".", text).replace("\x00", ",")
    if any(ord(c) > 127 and c not in "·ε–" for c in text):
        raise ValueError(f"no English for: {text!r}")
    return text

if __name__ == "__main__":
    for r in load()["rows"]:
        print(f"{r['metric']:48s} {r['value']:>16s}  {r['file']}  [{r['field']}]  luận văn: {r['thesis']}")
