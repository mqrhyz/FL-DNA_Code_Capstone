"""Prometheus metrics for FL-DNA (served at /metrics, scraped by Prometheus, shown in Grafana).

Three sources:
- the Flower federation: events posted by the server and organization processes (flctl.Federation), including the server's
  check of every update it received (tensor shapes, dtype, extra fields);
- a fraud-screening service: replays the whole held-out test set (100,000 transactions, natural fraud rate, file
  order) through the organization-1 model from the last Flower run, or the saved thesis DNA model if there is none;
- reference results read from the thesis artifacts at startup (reference_numbers.py), each with its source file.
"""
import threading
import time

import demo_core as core
import reference_numbers as references

RATE, TICK = 50, 0.1      # transactions per second, scoring step in seconds


class Screening:
    """Scores the test set row by row, in file order. Counters restart when the model changes or a pass ends."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model, self.mtime, self.probs, self.thr = None, None, None, None
        self.labels, self.passes = None, 0
        self._reset()
        threading.Thread(target=self._run, daemon=True).start()

    def _reset(self):
        self.counts = {(d, t): 0 for d in ("block", "pass") for t in ("fraud", "legit")}
        self.pos, self.last_risk = 0, 0.0

    def _load(self):
        path = core.DEMO / "runtime/models/organization1.json"
        m = path.stat().st_mtime if path.exists() else None
        if self.model is not None and m == self.mtime:
            return
        fl = core.fl_scores() if m else None
        if fl:
            meta, probs = fl
            model, probs, thr = f"flower_{meta['mode']}", probs, meta["threshold"]
        else:
            net, meta = core.models()["dna"]
            model, probs, thr = "thesis_dna", core.test_scores()["dna"], meta["client0"]["threshold"]
        with self.lock:
            self.model, self.probs, self.thr, self.mtime = model, probs, thr, m
            self.passes = 0
            self._reset()

    def _run(self):
        step = max(1, int(RATE * TICK))
        while True:
            try:
                if self.labels is None:
                    self.labels = core.test_labels()
                self._load()
                n = len(self.labels)
                with self.lock:
                    if self.pos >= n:
                        self.passes += 1
                        self._reset()
                    lo, hi = self.pos, min(self.pos + step, n)
                    for i in range(lo, hi):
                        p = float(self.probs[i])
                        self.counts[("block" if p >= self.thr else "pass", "fraud" if self.labels[i] else "legit")] += 1
                        self.last_risk = p
                    self.pos = hi
            except Exception:  # noqa: BLE001  (models still loading)
                time.sleep(2)
            time.sleep(TICK)


def _line(out, name, value, help_=None, kind="gauge", **labels):
    if help_:
        out.append(f"# HELP {name} {help_}")
        out.append(f"# TYPE {name} {kind}")
    if value is None:
        return
    lab = ",".join(f'{k}="{v}"' for k, v in labels.items())
    out.append(f"{name}{{{lab}}} {float(value)}" if lab else f"{name} {float(value)}")


def render(fed, screening, recovery=None):
    s = fed.state(0, None)   # full event list of the current run
    out, cfg = [], s["config"] or {}
    organizations = {b: {"bytes": 0, "updates": 0, "changed": 0, "letters": 0} for b in (1, 2, 3)}
    server = {"round": 0, "round_seconds": None}
    packets = {"ok": 0, "invalid": 0, "values": None, "model_values": None, "bytes": None}
    for e in s["events"]:
        n = e.get("node", "")
        if n.startswith("organization"):
            b = organizations[int(n[4:])]
            if e["kind"] == "online":
                b.update(rows=e["rows"], frauds=e["frauds"])
            elif e["kind"] == "sent":
                b["bytes"] += e["bytes"]; b["updates"] += 1; b["loss"] = e["loss"]; b["train_seconds"] = e["seconds"]
                b["changed"] += e.get("changed", 0); b["letters"] += e.get("letters", 0)
                if e.get("letters"):
                    b["mut_last"] = e["changed"] / e["letters"]
            elif e["kind"] == "evaluated":
                b.update(f1=e["f1"], tp=e["tp"], fp=e["fp"], frauds_test=e["frauds"])
        elif n == "server" and e["kind"] == "evaluated":
            server.update(round=e["round"], round_seconds=e["seconds"], mean_f1=e["mean_f1"])
        elif n == "server" and e["kind"] == "aggregated":
            for c in (e.get("checks") or {}).values():
                packets["ok" if c["ok"] else "invalid"] += 1
                packets.update(values=c["values"], model_values=c["model_values"], bytes=c["bytes"])

    _line(out, "fldna_node_up", None, "Tiến trình Flower đang chạy (1) hay tắt (0)")
    for node in ("server", "organization1", "organization2", "organization3"):
        _line(out, "fldna_node_up", 1 if s["alive"].get(node) else 0, node=node)
    _line(out, "fldna_node_status", None, "0 chưa chạy, 1 đang chạy, 2 hoàn tất, 3 đã dừng hoặc lỗi")
    for node in ("server", "organization1", "organization2", "organization3"):
        _line(out, "fldna_node_status", s["status"][node], node=node)
    _line(out, "fldna_federation_running", 1 if s["running"] else 0, "Liên kết đang huấn luyện")
    _line(out, "fldna_round", server["round"], "Vòng đã hoàn tất")
    _line(out, "fldna_rounds_planned", cfg.get("rounds", 0), "Số vòng của phiên")
    _line(out, "fldna_round_duration_seconds", server["round_seconds"], "Thời gian vòng gần nhất")
    _line(out, "fldna_mean_f1", server.get("mean_f1"), "F1 trung bình 3 tổ chức (tập kiểm tra)")
    _line(out, "fldna_protection_info", None, "Cơ chế bảo vệ của phiên")
    if cfg:
        name = {"dna": f"Đột biến DNA, p = {cfg['p']:.2f}".replace(".", ","), "dp": "Gaussian DP",
                "unprotected": "Không bảo vệ"}[cfg["mode"]]
        name_en = {"dna": f"DNA mutation, p = {cfg['p']:.2f}", "dp": "Gaussian DP", "unprotected": "Unprotected"}[cfg["mode"]]
        _line(out, "fldna_protection_info", 1, mode=cfg["mode"], p=cfg["p"] if cfg["mode"] == "dna" else 0, label=name,
              label_en=name_en)
    _line(out, "fldna_run_id", s["run"] if cfg else None, "Số thứ tự lượt chạy hiện tại")
    _line(out, "fldna_run_elapsed_seconds", round(s["elapsed"]) if cfg and s["elapsed"] is not None else None, "Thời gian từ lúc khởi chạy lượt hiện tại")
    _line(out, "fldna_run_mean_f1", None, "F1 trung bình 3 tổ chức, tách theo từng lượt chạy")
    if cfg and server.get("mean_f1") is not None:
        _line(out, "fldna_run_mean_f1", server["mean_f1"], run=str(s["run"]), label=f"Lượt {s['run']} · {name}",
              label_en=f"Run {s['run']} · {name_en}")
    _line(out, "fldna_server_packets_total", None, "Bản cập nhật máy chủ nhận, đã kiểm tra: ok = chỉ gồm tensor tham số "
          "đúng hình dạng float32 và 2 trường organization, loss", "counter")
    for k in ("ok", "invalid"):
        _line(out, "fldna_server_packets_total", packets[k], result=k)
    _line(out, "fldna_server_packet_values", packets["values"], "Số giá trị float32 trong gói gần nhất")
    _line(out, "fldna_model_parameters", packets["model_values"], "Số tham số chia sẻ của mô hình")
    _line(out, "fldna_server_packet_bytes", packets["bytes"], "Dung lượng tensor của gói gần nhất (byte)")
    metrics = [("fldna_organization_rows", "rows", "Số giao dịch huấn luyện tại tổ chức", "gauge"),
               ("fldna_organization_f1", "f1", "F1 của tổ chức trên tập kiểm tra sau vòng gần nhất", "gauge"),
               ("fldna_organization_frauds_caught", "tp", "Số vụ gian lận bắt được trên tập kiểm tra", "gauge"),
               ("fldna_organization_false_alarms", "fp", "Số giao dịch hợp lệ bị gắn cờ trên tập kiểm tra", "gauge"),
               ("fldna_organization_test_frauds", "frauds_test", "Số vụ gian lận trong tập kiểm tra", "gauge"),
               ("fldna_organization_loss", "loss", "Loss huấn luyện vòng gần nhất", "gauge"),
               ("fldna_organization_train_seconds", "train_seconds", "Thời gian học vòng gần nhất", "gauge"),
               ("fldna_organization_update_bytes_total", "bytes", "Dung lượng bản cập nhật đã gửi", "counter"),
               ("fldna_organization_updates_total", "updates", "Số bản cập nhật đã gửi", "counter"),
               ("fldna_organization_mutated_ratio", "mut_last", "Tỉ lệ chữ A/T/G/C bị đột biến trong gói gần nhất", "gauge")]
    for name, key, help_, kind in metrics:
        _line(out, name, None, help_, kind)
        for b, v in organizations.items():
            if v.get(key) is not None:
                _line(out, name, v[key], organization=str(b))

    ref = references.load()
    _line(out, "fldna_ref_recovery_percent", None, "Tỉ lệ khôi phục thuộc tính trong luận văn, TB 39 giao dịch (đọc từ artifact)")
    for k, v in ref["recovery"].items():
        for kind in ("plain", "aware"):
            if v[kind] is not None:
                _line(out, "fldna_ref_recovery_percent", v[kind], method=k, variant=kind)
    _line(out, "fldna_ref_guess_percent", ref["guess"], "Mốc bản ghi cố định (TB/mode tập train), không dùng bản cập nhật")
    _line(out, "fldna_ref_f1", None, "F1 kiểm tra trong luận văn, TB 3 tổ chức và 11 seed (đọc từ artifact)")
    for k, v in ref["f1"].items():
        _line(out, "fldna_ref_f1", v, method=k)
    _line(out, "fldna_reference_info", None, "Nguồn của từng số tham chiếu")
    for i, r in enumerate(ref["rows"]):
        lab = {k: str(v).replace("\\", "/").replace('"', "'") for k, v in r.items()}
        en = {k: references.english(v) for k, v in lab.items()}
        _line(out, "fldna_reference_info", 1, idx=f"{i:02d}", metric=lab["metric"], shown=lab["value"], file=lab["file"], field=lab["field"],
              thesis=lab["thesis"], metric_en=en["metric"], shown_en=en["value"], field_en=en["field"], thesis_en=en["thesis"])
    d = ref["dataset"]
    _line(out, "fldna_dataset_files_verified", d["ok"], "File dữ liệu đã chuẩn bị có SHA-256 khớp audit.json")
    _line(out, "fldna_dataset_files_total", d["total"], "Số file dữ liệu ghi trong audit.json")
    _line(out, "fldna_dataset_check_info", 1, "Kết quả kiểm tra SHA-256 dạng chữ", label=f"{d['ok']}/{d['total']}")

    with screening.lock:
        counts, model, risk = dict(screening.counts), screening.model, screening.last_risk
        pos, passes, total = screening.pos, screening.passes, len(screening.labels) if screening.labels is not None else None
    _line(out, "fldna_screened_transactions_total", None, "Giao dịch đã chấm bởi dịch vụ giám sát", "counter")
    for (d, t), v in counts.items():
        _line(out, "fldna_screened_transactions_total", v, decision=d, truth=t)
    _line(out, "fldna_screening_position", pos, "Số giao dịch đã chấm trong lượt phát lại hiện tại")
    _line(out, "fldna_screening_rows", total, "Số giao dịch của tập kiểm tra được phát lại")
    _line(out, "fldna_screening_passes", passes, "Số lượt phát lại đã hoàn tất với mô hình hiện tại")
    _line(out, "fldna_screening_last_risk", risk, "Điểm rủi ro giao dịch gần nhất")
    _line(out, "fldna_screening_model_info", None, "Mô hình dịch vụ giám sát đang dùng")
    if model:
        _line(out, "fldna_screening_model_info", 1, model=model)
    _line(out, "fldna_recovery_live_percent", None, "Lượt khôi phục trực tiếp gần nhất: tỉ lệ thuộc tính đúng của một giao dịch")
    st = recovery.status() if recovery is not None else {}
    if st.get("phase") == "done":
        c = st["config"]
        for k, v in st["steps"].items():
            if v.get("score") is not None:
                _line(out, "fldna_recovery_live_percent", v["score"], method=k, mode=c["mode"], record=str(c["index"] + 1))
    return "\n".join(out) + "\n"
