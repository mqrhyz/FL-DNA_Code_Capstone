"""Writes the Grafana dashboard demo/monitoring/grafana/dashboards/fldna.json (run after editing this file).

Layout follows ordinary operations dashboards: a control panel, then Grafana rows (federation, detection
performance, privacy evaluation, transaction monitoring, technical details). Panel titles are short metric
names; explanations live in each panel's description (the (i) icon).
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "fldna-prom"}
OUT = Path(__file__).resolve().parent / "grafana/dashboards/fldna.json"
panels, pid = [], [0]
GREEN, RED, AMBER, BLUE, PURPLE, GREY = "#1A7F4B", "#D10E5C", "#B35A00", "#3D71D9", "#7B4FBF", "#8E959C"
TEXT = "#24292E"


def nid():
    pid[0] += 1
    return pid[0]


def target(expr, legend="", instant=False, ref="A", fmt="time_series"):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "instant": instant, "range": not instant,
            "format": fmt}


def panel(kind, title, x, y, w, h, targets, desc="", into=None, **extra):
    p = {"id": nid(), "type": kind, "title": title, "description": desc, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets}
    p.update(extra)
    (panels if into is None else into).append(p)
    return p


def stat(title, x, y, w, h, targets, unit="none", decimals=None, color=TEXT, mappings=None, desc="", text="value",
         mode="value", into=None, overrides=None):
    d = {"unit": unit, "noValue": "–", "color": {"mode": "thresholds"}, "mappings": mappings or [],
         "thresholds": {"mode": "absolute", "steps": [{"color": color, "value": None}]}}
    if decimals is not None:
        d["decimals"] = decimals
    return panel("stat", title, x, y, w, h, targets, desc, into, fieldConfig={"defaults": d, "overrides": overrides or []},
                 options={"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}, "colorMode": mode,
                          "graphMode": "none", "justifyMode": "auto", "textMode": text, "orientation": "auto",
                          "wideLayout": True, "showPercentChange": False})


def series(title, x, y, w, h, targets, unit="none", desc="", colors=None, minv=None, maxv=None, fill=0, bars=False,
           stack=False, into=None, dashed=(), width=2):
    ov = [{"matcher": {"id": "byName", "options": n}, "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
          for n, c in (colors or {}).items()]
    ov += [{"matcher": {"id": "byName", "options": n},
            "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [6, 6]}}, {"id": "custom.lineWidth", "value": 1}]}
           for n in dashed]
    d = {"unit": unit, "custom": {"lineWidth": width, "fillOpacity": fill, "showPoints": "never", "spanNulls": False,
                                  "drawStyle": "bars" if bars else "line",
                                  "stacking": {"mode": "normal" if stack else "none", "group": "A"}},
         "color": {"mode": "palette-classic"}}
    if minv is not None:
        d["min"] = minv
    if maxv is not None:
        d["max"] = maxv
    return panel("timeseries", title, x, y, w, h, targets, desc, into, fieldConfig={"defaults": d, "overrides": ov},
                 options={"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                          "tooltip": {"mode": "multi"}})


def row(title, y, collapsed=False, children=None):
    panels.append({"id": nid(), "type": "row", "title": title, "collapsed": collapsed,
                   "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": children or []})


def rename(pairs):
    return [{"matcher": {"id": "byName", "options": n}, "properties": [{"id": "displayName", "value": d}]} for n, d in pairs]


STATUS = [{"type": "value", "options": {"0": {"text": "Chưa chạy", "color": GREY}, "1": {"text": "Đang chạy", "color": GREEN},
                                        "2": {"text": "Hoàn tất", "color": BLUE}, "3": {"text": "Đã dừng", "color": AMBER}}}]
METHOD_NAMES = {"unprotected": "Không bảo vệ", "dna": "Đột biến DNA (p = 0,35)", "dp": "Gaussian DP", "local": "Huấn luyện cục bộ"}
SC = "fldna_screened_transactions_total"
REF_DNA, REF_LOCAL = "Tham chiếu: đột biến DNA", "Tham chiếu: huấn luyện cục bộ"

# ---------------------------------------------------------------- control (embedded page served by the backend)
y = 0
panels.append({"id": nid(), "type": "text", "title": "Điều khiển phiên huấn luyện",
               "description": "Khởi chạy hoặc dừng liên minh Flower (1 máy chủ, 3 tổ chức, gRPC 127.0.0.1:8080). "
                              "p là xác suất mỗi chữ A/T/G/C của bản cập nhật bị đột biến trước khi gửi; chỉ áp dụng cho đột biến DNA.",
               "gridPos": {"x": 0, "y": y, "w": 24, "h": 5}, "options": {"mode": "html", "content":
               '<iframe src="http://localhost:8501/control" style="width:100%;height:100%;border:0;display:block" '
               'title="Điều khiển phiên huấn luyện"></iframe>'}})
y += 5

# ---------------------------------------------------------------- federation
row("Liên minh huấn luyện · dữ liệu thô không rời tổ chức, chỉ gửi bản cập nhật mô hình", y)
y += 1
stat("Trạng thái node", 0, y, 7, 4, [target("fldna_node_status", "{{node}}", True)], mappings=STATUS, text="value_and_name",
     mode="background", overrides=rename((("server", "server"), ("organization1", "tổ chức 1"), ("organization2", "tổ chức 2"), ("organization3", "tổ chức 3"))),
     desc="Máy chủ Flower và 3 client tổ chức, mỗi node là một tiến trình riêng. Node tự kết thúc sau khi hoàn tất số vòng.")
stat("Lượt", 7, y, 2, 4, [target("fldna_run_id", "", True)], unit="none", decimals=0)
stat("Vòng", 9, y, 3, 4, [target("fldna_round", "", True)], decimals=0, color=BLUE)
stat("Thời gian", 12, y, 3, 4, [target("fldna_run_elapsed_seconds", "", True)], unit="dthms")
stat("Gói tin", 15, y, 3, 4, [target('fldna_server_packets_total{result="ok"}', "", True, "A"),
                                  target("sum(fldna_server_packets_total)", "", True, "B")],
     decimals=0, color=GREEN, text="value_and_name",
     overrides=[{"matcher": {"id": "byFrameRefID", "options": "B"}, "properties": [{"id": "displayName", "value": "đã nhận"}]},
                {"matcher": {"id": "byFrameRefID", "options": "A"}, "properties": [{"id": "displayName", "value": "hợp lệ"}]}],
     desc="Máy chủ kiểm tra từng bản cập nhật nhận được: chỉ gồm 12.161 giá trị float32 đúng hình dạng các tensor của mô hình "
          "(48.644 byte) và 2 trường phụ là mã tổ chức và loss, cùng số giao dịch dùng để lấy trọng số FedAvg. "
          "Không có trường nào chứa giao dịch. Gói không khớp được đếm là không hợp lệ.")
stat("Cập nhật", 18, y, 3, 4, [target("sum(fldna_organization_updates_total)", "", True)], decimals=0,
     desc="Tổng số bản cập nhật máy chủ đã nhận (3 tổ chức × số vòng).")
stat("Cơ chế", 21, y, 3, 4,
     [target("fldna_protection_info and (timestamp(fldna_protection_info) > time() - 6)", "{{label}}", True)], text="name")
y += 4

# ---------------------------------------------------------------- detection performance
row("Hiệu năng phát hiện · tập kiểm tra 100.000 giao dịch, 129 gian lận", y)
y += 1
stat("Recall", 0, y, 4, 7, [target("sum(fldna_organization_frauds_caught) / sum(fldna_organization_test_frauds)", "", True)],
     unit="percentunit", decimals=1, color=GREEN, desc="Tỉ lệ giao dịch gian lận được phát hiện (TP / 129), trung bình 3 tổ chức.")
stat("Báo động giả (FP)", 4, y, 4, 7, [target("avg(fldna_organization_false_alarms)", "", True)], decimals=0, color=AMBER,
     desc="Số giao dịch hợp lệ bị gắn cờ gian lận trên 99.871 giao dịch hợp lệ, trung bình 3 tổ chức.")
stat("F1-score", 8, y, 4, 7, [target("fldna_mean_f1", "", True)], decimals=3, color=BLUE,
     desc="Trung bình điều hoà của precision và recall, trung bình 3 tổ chức, đánh giá sau mỗi vòng.")
series("F1-score theo thời gian", 12, y, 12, 7, [
    target("fldna_run_mean_f1", "{{label}}", ref="A"),
    target('fldna_ref_f1{method="dna"}', REF_DNA, ref="B"),
    target('fldna_ref_f1{method="local"}', REF_LOCAL, ref="C")],
    minv=0.4, maxv=0.85, dashed=(REF_DNA, REF_LOCAL), colors={REF_DNA: GREEN, REF_LOCAL: GREY},
    desc="Mỗi lượt chạy là một chuỗi riêng. Đường nét đứt: F1 kiểm tra trung bình 3 tổ chức và 11 seed mới (321100 đến 321110), "
         "đọc từ results/thesis_runs/range/fresh. DNA 0,744 (Bảng RQ2); huấn luyện cục bộ 0,771 "
         "(luận văn in 0,774 trên seed chọn lọc). Một lượt demo là một lần chạy nên có thể lệch vài phần nghìn.")
y += 7

# ---------------------------------------------------------------- privacy evaluation
row("Đánh giá quyền riêng tư · TabLeak, 39 giao dịch kiểm thử (kết quả luận văn)", y)
y += 1
BASE = "Bản ghi cố định"
REC = "fldna_ref_recovery_percent"
NAMES_BAR = (("unprotected plain", "Không bảo vệ", RED), ("dna plain", "Đột biến DNA · TabLeak", GREEN),
             ("dna aware", "Đột biến DNA · aware", GREEN), ("dp plain", "Gaussian DP · TabLeak", PURPLE),
             ("dp aware", "Gaussian DP · aware", PURPLE), (BASE, "Bản ghi cố định", GREY))
panel("bargauge", "Tỉ lệ khôi phục thuộc tính (↓ tốt hơn)", 0, y, 12, 9,
      [target(REC, "{{method}} {{variant}}", True, "A"), target("fldna_ref_guess_percent", BASE, True, "B")],
      "Tỉ lệ thuộc tính máy chủ khôi phục đúng từ một bản cập nhật, trung bình 39 giao dịch cố định (batch 1). "
      "TabLeak: phương pháp gốc. Aware: phiên bản biết cơ chế bảo vệ, lấy mức cao nhất; luận văn so sánh chính thức bằng số này "
      "(DNA 65,0 và DP 61,0). Bản ghi cố định: một bản ghi trung bình/mode của tập train, không dùng bản cập nhật (66,7). "
      "Đột biến DNA ở p = 0,35, không đổi khi chỉnh p. Số đọc từ file kết quả, xem mục Nguồn số liệu.",
      fieldConfig={"defaults": {"unit": "percent", "min": 0, "max": 100, "decimals": 1, "color": {"mode": "fixed", "fixedColor": BLUE}},
                   "overrides": [{"matcher": {"id": "byName", "options": n},
                                  "properties": [{"id": "displayName", "value": d}, {"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
                                 for n, d, c in NAMES_BAR]},
      options={"orientation": "horizontal", "displayMode": "basic", "showUnfilled": True, "valueMode": "color", "namePlacement": "left",
               "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}})
panel("table", "So sánh phương pháp", 12, y, 12, 9,
      [target("fldna_ref_f1", "", True, "A", "table"), target(f'{REC}{{variant="plain"}}', "", True, "B", "table"),
       target(f'{REC}{{variant="aware"}}', "", True, "C", "table")],
      "PaySim, 3 tổ chức. F1: trung bình 3 tổ chức và 11 seed mới. Khôi phục: trung bình 39 giao dịch. "
      "Huấn luyện cục bộ không gửi cập nhật nên không có số khôi phục. Luận văn chưa in số TabLeak thường của DP. "
      "Bảo vệ của đột biến DNA là đo thực nghiệm, không phải bảo đảm hình thức như DP.",
      transformations=[
          {"id": "joinByField", "options": {"byField": "method", "mode": "outer"}},
          {"id": "organize", "options": {
              "excludeByName": {f"{k}{i}": True for k in ("Time", "__name__", "instance", "job", "variant", "system")
                                for i in ("", " 1", " 2", " 3")},
              "indexByName": {"method": 0, "Value #A": 1, "Value #B": 2, "Value #C": 3},
              "renameByName": {"method": "Phương pháp", "Value #A": "F1 (11 seed)", "Value #B": "TabLeak (%)", "Value #C": "Aware (%)"}}}],
      fieldConfig={"defaults": {"custom": {"align": "auto", "minWidth": 80, "cellOptions": {"type": "auto"}}, "noValue": "–"},
                   "overrides": [
                       {"matcher": {"id": "byName", "options": "Phương pháp"},
                        "properties": [{"id": "mappings", "value": [{"type": "value", "options": {k: {"text": v} for k, v in METHOD_NAMES.items()}}]},
                                       {"id": "custom.width", "value": 190}]},
                       {"matcher": {"id": "byName", "options": "F1 (11 seed)"}, "properties": [{"id": "decimals", "value": 3}]},
                       {"matcher": {"id": "byRegexp", "options": ".*\\(%\\)"},
                        "properties": [{"id": "decimals", "value": 1},
                                       {"id": "mappings", "value": [{"type": "special", "options": {"match": "null", "result": {"text": "–"}}}]}]}]},
      options={"showHeader": True, "cellHeight": "md", "footer": {"show": False}})
y += 9

# ---------------------------------------------------------------- trade-off on all three datasets (embedded page)
row("Đánh đổi bảo vệ và hiệu năng · cả 3 bộ dữ liệu, mọi mức p và ε (kết quả luận văn)", y)
y += 1
panels.append({"id": nid(), "type": "text", "title": "Chọn mức bảo vệ và so sánh với Gaussian DP",
               "description": "Mỗi điểm là một mức p của đột biến DNA hoặc một mức ε của Gaussian DP, đo trên 39 giao dịch cố định "
                              "và F1 của các seed chọn tham số. p được chọn là mức nhỏ nhất qua cả bốn ngưỡng khôi phục (đoán mò + 5). "
                              "So sánh chính thức với DP chạy lại trên 11 seed mới (Bảng RQ2) và kiểm tra lại trên test 2. "
                              "Số đọc từ ptune_summary.json, dpfine_summary.json, final_summary.json và results/test2/rerun/summary.json.",
               "gridPos": {"x": 0, "y": y, "w": 24, "h": 21}, "options": {"mode": "html", "content":
               '<iframe src="http://localhost:8501/tradeoff" style="width:100%;height:100%;border:0;display:block" '
               'title="Đánh đổi bảo vệ và hiệu năng"></iframe>'}})
y += 21

# ---------------------------------------------------------------- datasets (embedded page)
row("Tập dữ liệu · train, validation, test của luận văn và test 2 mới", y)
y += 1
panels.append({"id": nid(), "type": "text", "title": "Cách chia dữ liệu và mẫu giao dịch gốc",
               "description": "Số dòng và số gian lận tính từ đúng các ID dòng mà luận văn đã lưu. Test 2 là phần còn lại của khối "
                              "test gốc mà luận văn không lấy mẫu, chưa từng dùng để huấn luyện, chọn ngưỡng hay chọn tham số. "
                              "Bấm vào một thẻ để xem mẫu giao dịch gốc của tập đó. Nút Chạy: chấm trực tiếp bằng 4 mô hình demo (PaySim) "
                              "hoặc phát lại 11 seed từ điểm rủi ro đã lưu. Nút English/Tiếng Việt đổi ngôn ngữ toàn bộ dashboard. Bảng kết quả: 11 seed mới, cùng mã huấn luyện "
                              "của luận văn (experiments/extra_test2_rerun.py).",
               "gridPos": {"x": 0, "y": y, "w": 24, "h": 48}, "options": {"mode": "html", "content":
               '<iframe src="http://localhost:8501/data" style="width:100%;height:100%;border:0;display:block" '
               'title="Tập dữ liệu"></iframe>'}})
y += 48

# ---------------------------------------------------------------- random transactions (embedded page)
row("Thử giao dịch ngẫu nhiên · rút bất kỳ từ test 2, mô hình chấm trực tiếp", y)
y += 1
panels.append({"id": nid(), "type": "text", "title": "Rút giao dịch ngẫu nhiên cho mô hình chấm",
               "description": "Rút đều ngẫu nhiên từ test 2 của PaySim (1.172.525 giao dịch chưa từng dùng), không ép tỷ lệ gian lận, "
                              "hoặc chấm một giao dịch theo số dòng trong file gốc. Bốn mô hình demo chấm ngay lúc bấm, mỗi mô hình "
                              "dùng ngưỡng đã chọn trên tập validation. Nhãn thật chỉ hiện khi bật Hiện đáp án.",
               "gridPos": {"x": 0, "y": y, "w": 24, "h": 18}, "options": {"mode": "html", "content":
               '<iframe src="http://localhost:8501/quiz" style="width:100%;height:100%;border:0;display:block" '
               'title="Giao dịch ngẫu nhiên"></iframe>'}})
y += 18

# ---------------------------------------------------------------- live record recovery (embedded page)
row("Thử khôi phục dữ liệu · một giao dịch, chạy trực tiếp bằng mã của luận văn", y)
y += 1
panels.append({"id": nid(), "type": "text", "title": "Khôi phục một giao dịch từ bản cập nhật",
               "description": "Máy chủ nhận bản cập nhật tính từ đúng 1 giao dịch (batch 1, biết nhãn, khởi tạo có seed), là điều kiện "
                              "dễ khôi phục nhất. Ratio: chia gradient lớp đầu, cột là ước lượng chuẩn như luận văn, ước lượng bình phương tối thiểu ghi ở tiêu đề. "
                              "TabLeak: tìm giao dịch có gradient giống nhất, cùng seed như luận văn. Aware: máy chủ biết cơ chế bảo vệ, "
                              "lấy mức cao nhất của TabLeak thường, co nhiễu James–Stein và giải mã hậu nghiệm cho đột biến DNA. "
                              "Cột Đoán mò là trung bình train chấm cùng tiêu chí; chỉ ô xanh đậm (đúng ở chỗ đoán mò sai) mới là khôi phục thật. "
                              "Một giao dịch dao động mạnh; số trong hàng Đánh giá quyền riêng tư là trung bình 39 giao dịch.",
               "gridPos": {"x": 0, "y": y, "w": 24, "h": 17}, "options": {"mode": "html", "content":
               '<iframe src="http://localhost:8501/recovery" style="width:100%;height:100%;border:0;display:block" '
               'title="Khôi phục một giao dịch"></iframe>'}})
y += 17

# ---------------------------------------------------------------- transaction monitoring
row("Giám sát giao dịch · mô hình tổ chức 1", y)
y += 1
MON = ("Phát lại toàn bộ tập kiểm tra (100.000 giao dịch, 129 gian lận, không dùng khi huấn luyện) theo đúng thứ tự file, "
       "khoảng 50 giao dịch/giây, qua mô hình tổ chức 1 của lượt Flower gần nhất với ngưỡng chọn trên tập validation. "
       "Bộ đếm về 0 khi đổi mô hình hoặc hết một lượt phát lại.")
panel("gauge", "Tiến độ phát lại", 0, y, 4, 6, [target("fldna_screening_position / fldna_screening_rows", "", True)], MON,
      fieldConfig={"defaults": {"unit": "percentunit", "min": 0, "max": 1, "decimals": 1,
                                "thresholds": {"mode": "absolute", "steps": [{"color": BLUE, "value": None}]}}, "overrides": []},
      options={"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}, "showThresholdMarkers": False,
               "showThresholdLabels": False})
stat("Chặn đúng (TP)", 4, y, 4, 6, [target(f'sum({SC}{{decision="block",truth="fraud"}})', "", True)], decimals=0, color=GREEN, desc=MON)
stat("Bỏ sót (FN)", 8, y, 4, 6, [target(f'sum({SC}{{decision="pass",truth="fraud"}})', "", True)], decimals=0, color=AMBER, desc=MON)
stat("Chặn nhầm (FP)", 12, y, 4, 6, [target(f'sum({SC}{{decision="block",truth="legit"}})', "", True)], decimals=0, color=RED, desc=MON)
series("Quyết định / phút", 16, y, 8, 6, [
    target(f'sum(increase({SC}{{decision="block",truth="fraud"}}[1m]))', "TP", ref="A"),
    target(f'sum(increase({SC}{{decision="pass",truth="fraud"}}[1m]))', "FN", ref="B"),
    target(f'sum(increase({SC}{{decision="block",truth="legit"}}[1m]))', "FP", ref="C")],
    colors={"TP": GREEN, "FN": AMBER, "FP": RED}, fill=10, minv=0, desc=MON)
y += 6

# ---------------------------------------------------------------- sources (collapsed)
src, sy = [], y + 1
stat("SHA-256 dữ liệu", 0, sy, 4, 9,
     [target("fldna_dataset_check_info and (timestamp(fldna_dataset_check_info) > time() - 6)", "{{label}}", True)],
     color=GREEN, text="name", into=src,
     desc="Lúc khởi động, backend băm lại SHA-256 của 11 file đã chuẩn bị (train/validation/test, bộ chuẩn hoá) và so với "
          "results/prepared_data/prepared/paysim/audit.json. PaySim 6.362.620 giao dịch, gian lận 0,129%; "
          "chia phân tầng 65/15/20 rồi lấy 500.000; bộ chuẩn hoá chỉ học trên tập train; không trùng giao dịch giữa các tập.")
panel("table", "Nguồn số liệu", 4, sy, 20, 9, [target("fldna_reference_info", "", True, "A", "table")],
      "Mỗi số tham chiếu trên dashboard được backend đọc và tính lại từ file kết quả lúc khởi động, không nhập tay. "
      "Cột Luận văn là số in trong main_capstone.tex để đối chiếu.",
      into=src,
      transformations=[{"id": "sortBy", "options": {"sort": [{"field": "idx"}]}}, {"id": "organize", "options": {
          "excludeByName": {k: True for k in ("Time", "__name__", "instance", "job", "Value", "idx", "system")},
          "indexByName": {"metric": 0, "shown": 1, "thesis": 2, "file": 3, "field": 4},
          "renameByName": {"metric": "Số liệu", "shown": "Giá trị", "thesis": "Luận văn", "file": "File", "field": "Trường"}}}],
      fieldConfig={"defaults": {"custom": {"align": "auto", "cellOptions": {"type": "auto"}, "inspect": True}, "noValue": "–"},
                   "overrides": [{"matcher": {"id": "byName", "options": "Số liệu"}, "properties": [{"id": "custom.width", "value": 270}]},
                                 {"matcher": {"id": "byName", "options": "Giá trị"}, "properties": [{"id": "custom.width", "value": 150}]},
                                 {"matcher": {"id": "byName", "options": "Luận văn"}, "properties": [{"id": "custom.width", "value": 260}]}]},
      options={"showHeader": True, "cellHeight": "sm", "footer": {"show": False}})
row("Nguồn số liệu", y, collapsed=True, children=src)
y += 1

# ---------------------------------------------------------------- technical details (collapsed)
tech, ty = [], y + 1
series("F1-score theo tổ chức", 0, ty, 8, 7, [target("fldna_organization_f1", "tổ chức {{organization}}")], minv=0.4, maxv=0.85, into=tech,
       colors={"tổ chức 1": GREEN, "tổ chức 2": BLUE, "tổ chức 3": PURPLE})
series("Tỉ lệ nucleotide bị đột biến", 8, ty, 8, 7, [target("fldna_organization_mutated_ratio", "tổ chức {{organization}}")],
       unit="percentunit", minv=0, maxv=0.75, into=tech, desc="Đo trên từng bản cập nhật gửi đi. Bằng 0 với Gaussian DP và không bảo vệ.")
series("Training loss", 16, ty, 8, 7, [target("fldna_organization_loss", "tổ chức {{organization}}")], into=tech)
series("Băng thông uplink", 0, ty + 7, 8, 7, [target("rate(fldna_organization_update_bytes_total[20s])", "tổ chức {{organization}}")],
       unit="Bps", stack=True, fill=15, into=tech)
series("Thời gian mỗi vòng", 8, ty + 7, 8, 7, [target("fldna_round_duration_seconds", "round")], unit="s", into=tech)
series("Điểm rủi ro giao dịch", 16, ty + 7, 8, 7, [target("fldna_screening_last_risk", "risk")],
       unit="percentunit", minv=0, maxv=1, bars=True, into=tech)
row("Chi tiết kỹ thuật", y, collapsed=True, children=tech)

annotations = {"list": [
    {"builtIn": 1, "datasource": {"type": "grafana", "uid": "-- Grafana --"}, "enable": True, "hide": True,
     "iconColor": "rgba(0, 211, 255, 1)", "name": "Annotations & Alerts", "type": "dashboard"},
    {"datasource": DS, "enable": True, "name": "Bắt đầu lượt", "iconColor": "#8E959C", "step": "2s",
     "expr": "changes(fldna_run_id[4s]) > 0", "titleFormat": "Bắt đầu lượt mới", "textFormat": ""}]}
REF_COLS = ("metric", "shown", "field", "thesis")
for p in [q for r in panels for q in [r] + r.get("panels", [])]:
    for t in p.get("transformations", []):   # the Data sources table: the Vietnamese dashboard hides the *_en labels
        if t["id"] == "organize" and "metric" in t["options"]["indexByName"]:
            t["options"]["excludeByName"].update({f"{k}_en": True for k in REF_COLS})


def link(uid, title):
    return [{"title": title, "type": "link", "url": f"/d/{uid}", "keepTime": True, "includeVars": False,
             "targetBlank": False, "icon": "doc", "tooltip": "Đổi ngôn ngữ / Switch language", "asDropdown": False, "tags": []}]


def dashboard(uid, title, body, links):
    return {"uid": uid, "title": title, "tags": ["fl-dna", "flower", "federated-learning"],
            "timezone": "browser", "refresh": "2s", "timepicker": {"refresh_intervals": ["2s", "5s", "10s", "30s"]},
            "time": {"from": "now-5m", "to": "now"}, "schemaVersion": 39, "version": 1, "editable": True,
            "graphTooltip": 1, "panels": body["panels"], "annotations": body["annotations"], "links": links}


EN = json.loads((OUT.parent.parent.parent / "i18n_en.json").read_text(encoding="utf-8"))
LABELS_EN = {"{{label}}": "{{label_en}}"}


def english(o, key=None):
    """English copy of the dashboard: every Vietnamese string through i18n_en.json (exact match, so renames and the
    matchers that point at them stay consistent), Prometheus labels with a Vietnamese value switched to their _en twin,
    embedded pages opened with ?lang=en. Fails on any Vietnamese string without a translation."""
    if isinstance(o, dict):
        out = {k: english(v, k) for k, v in o.items()}
        if out.get("id") == "organize" and "metric" in out["options"]["indexByName"]:
            opt = out["options"]
            opt["excludeByName"] = {k: v for k, v in opt["excludeByName"].items() if not k.endswith("_en")}
            opt["excludeByName"].update({k: True for k in REF_COLS})
            opt["indexByName"] = {(f"{k}_en" if k in REF_COLS else k): i for k, i in opt["indexByName"].items()}
            opt["renameByName"] = {(f"{k}_en" if k in REF_COLS else k): v for k, v in opt["renameByName"].items()}
        return out
    if isinstance(o, list):
        return [english(v, key) for v in o]
    if not isinstance(o, str):
        return o
    if key == "legendFormat" and o in LABELS_EN:
        return LABELS_EN[o]
    if "<iframe" in o:
        src, title = o.split('src="')[1].split('"')[0], o.split('title="')[1].split('"')[0]
        return o.replace(src, src.replace("?lang=vi", "?lang=en")).replace(title, EN[title])
    if any(ord(c) > 127 for c in o) and o != "–":
        if o not in EN:
            raise SystemExit(f"missing English translation in monitoring/i18n_en.json: {o!r}")
        return EN[o]
    return o


for p in panels:   # embedded pages get the language explicitly
    c = p.get("options", {}).get("content", "")
    if "<iframe" in c:
        src = c.split('src="')[1].split('"')[0]
        p["options"]["content"] = c.replace(src, src + "?lang=vi")
body = {"panels": panels, "annotations": annotations}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(dashboard("fldna-main", "FL-DNA", body, link("fldna-main-en", "English")), ensure_ascii=False, indent=1))
OUT_EN = OUT.with_name("fldna_en.json")
OUT_EN.write_text(json.dumps(dashboard("fldna-main-en", "FL-DNA (English)", english(body), link("fldna-main", "Tiếng Việt")),
                             ensure_ascii=False, indent=1))
print("wrote", OUT, "and", OUT_EN, len(panels), "panels")
