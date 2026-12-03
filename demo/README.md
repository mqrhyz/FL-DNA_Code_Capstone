# FL-DNA demo trên Grafana

Giao diện duy nhất là **Grafana** (`http://localhost:3000`). Phía sau là một liên kết học thật chạy bằng **Flower 1.23**: 1 máy chủ Flower và 3 tổ chức là 4 tiến trình riêng, trao đổi với nhau qua gRPC tại 127.0.0.1:8080. Mỗi tổ chức chỉ nạp phần dữ liệu của mình (`runtime/organizations/organization{n}.npz`), học 1 epoch mỗi vòng, bảo vệ bản cập nhật (đột biến DNA, Gaussian DP hoặc không) rồi gửi lên. Máy chủ chỉ thấy bản cập nhật và lấy trung bình FedAvg theo số giao dịch.

## Chạy

Từ thư mục `Capstone_Code/`:

```bash
sh demo/run_demo.sh
```

Mở `http://localhost:3000`. Xem không cần đăng nhập; tài khoản quản trị là `admin` / `fldna-demo`. Ctrl + C tắt tất cả.

| Dịch vụ | Địa chỉ | Vai trò |
|---|---|---|
| Grafana 13.3 | `http://localhost:3000` | giao diện |
| Prometheus 3.16 | `http://localhost:9090` | lấy số liệu mỗi 2 giây, lưu ở `runtime/prometheus` |
| Backend (`server.py`) | `127.0.0.1:8501` | chạy Flower, nhận sự kiện từ các nút, xuất `/metrics`; mở `/` sẽ chuyển sang Grafana |

## Chuẩn bị trong Capstone_Code (một lần)

Folder này chỉ giữ mã và số liệu nhỏ của demo (28 MB). Những phần lớn hoặc tự sinh không được chép, phải tạo lại:

| Thiếu | Tạo bằng (từ `Capstone_Code/`) |
|---|---|
| Mảng PaySim đã chuẩn bị (`results/prepared_data/prepared/paysim/*.npy`) | `python tools/prepare_data.py paysim` |
| Test 2 (`results/test2/<dataset>/test2_*.npy`), cho trang Tập dữ liệu và Thử giao dịch | `python experiments/extra_test2_build.py` |
| Điểm rủi ro của 11 seed (`results/test2/rerun/<dataset>/<arm>/*_scores.npz`), chỉ cho chế độ Phát lại 11 seed | `python experiments/extra_test2_rerun.py` (vài giờ), hoặc chép từ `FL-DNA/artifacts/test2/rerun/` |
| `demo/_flower`, `demo/_vendor` (Flower 1.23, Tornado) | lệnh pip ở mục Cài đặt |
| `demo/runtime/` (dữ liệu Grafana, Prometheus, file của từng tổ chức) | tự tạo khi chạy; plugin Prometheus của Grafana cài theo mục Cài đặt |

Biến `PYTHON` chọn trình thông dịch (mặc định `python3`), ví dụ `PYTHON=.venv/bin/python sh demo/run_demo.sh`.
Giao diện Streamlit cũ (`app.py`) và các trang cũ trong `_old_ui/` không chép sang.

## Dashboard

- **Điều khiển liên minh** (trên cùng): chọn cơ chế (đột biến DNA, Gaussian DP, không bảo vệ), chỉnh p từ 0 đến 0,70 bằng thanh kéo hoặc ô số (bước 0,05, mặc định 0,35), chọn 10, 20 hoặc 50 vòng, rồi Khởi chạy hoặc Dừng. Thanh trạng thái hiện lượt, cấu hình, vòng, F1, tỉ lệ đột biến đo được, thời gian và đèn của từng node. Khung này là trang `control.html` (giao diện theo theme Grafana) do backend phục vụ và nhúng vào Grafana; nút bấm gọi `POST /api/start` và `POST /api/stop`, trạng thái lấy từ `/api/status` mỗi 0,7 giây nên trang không tải lại. Bấm khởi động khi đang chạy sẽ dừng đợt cũ và chạy đợt mới. Đầu vào sai (p ngoài 0 đến 0,7, số vòng ngoài 1 đến 200) bị từ chối kèm thông báo. Dashboard tự làm mới mỗi 2 giây.
Bên dưới là các hàng chuẩn của Grafana, tiêu đề ngắn, giải thích nằm ở biểu tượng (i) của từng panel:

| Hàng | Panel |
|---|---|
| Liên minh huấn luyện | Trạng thái node (server, organization-1..3), Lượt, Vòng, Thời gian, Gói tin (máy chủ kiểm tra từng bản cập nhật: chỉ 12.161 giá trị float32 đúng hình dạng tensor, 48.644 byte, kèm mã tổ chức và loss), Cập nhật, Cơ chế |
| Hiệu năng phát hiện | Recall, Báo động giả (FP), F1-score (trung bình 3 tổ chức trên 100.000 giao dịch kiểm tra, 129 gian lận), F1-score theo thời gian (mỗi lượt một chuỗi, nét đứt là tham chiếu luận văn) |
| Đánh giá quyền riêng tư | Tỉ lệ khôi phục thuộc tính (TabLeak thường và aware) so với bản ghi cố định, bảng so sánh F1 / TabLeak / Aware (số đọc từ file kết quả) |
| Thử khôi phục dữ liệu | Trang `recovery.html` nhúng vào Grafana: chọn 1 trong 39 giao dịch thử nghiệm và cơ chế bảo vệ, chạy trực tiếp Ratio (cột là ước lượng chuẩn như chỉ số "ratio" của luận văn, ước lượng bình phương tối thiểu ghi ở tiêu đề, không chọn cái tốt hơn cho từng giao dịch), TabLeak và Aware (James–Stein, giải mã hậu nghiệm DNA) bằng mã của luận văn (`recovery_lab.py`). Mỗi lượt khoảng 70 giây; bảng so từng thuộc tính với giao dịch gốc và sai số cho phép, có cột Đoán mò (trung bình train chấm cùng tiêu chí, như `step10_trained_model_and_multistep.guess`; trung bình 68,9% trên 39 giao dịch). Ô đúng mà đoán mò cũng đúng chỉ được viền nhạt; tiêu đề mỗi cột đếm số thuộc tính "hơn đoán mò". TabLeak thường khớp đúng số đã tính sẵn trong `data/recovery_paysim.json` (đã kiểm tra với không bảo vệ, DNA p = 0,35, DP) |
| Giám sát giao dịch | Tiến độ phát lại, Chặn đúng (TP), Bỏ sót (FN), Chặn nhầm (FP), Quyết định / phút. Phát lại toàn bộ 100.000 giao dịch test theo thứ tự file, tỉ lệ gian lận thật, khoảng 50 giao dịch/giây |
| Nguồn số liệu (thu gọn) | Kiểm tra SHA-256 11 file dữ liệu so với audit.json, bảng từng số tham chiếu kèm file, trường và số in trong luận văn |
| Chi tiết kỹ thuật (thu gọn) | F1 theo tổ chức, tỉ lệ nucleotide bị đột biến, training loss, băng thông uplink, thời gian vòng, điểm rủi ro |

Mỗi lần khởi chạy lượt mới, Grafana đặt một vạch đánh dấu (annotation "Bắt đầu lượt") trên các biểu đồ.

Dashboard sinh từ `monitoring/build_dashboard.py`. Sửa file này rồi chạy lại (`python demo/monitoring/build_dashboard.py`) để ghi `monitoring/grafana/dashboards/fldna.json`; Grafana tự nạp lại sau khoảng 10 giây. Số liệu Prometheus định nghĩa trong `prometheus_metrics.py`.

## Cài đặt (một lần)

```bash
brew install grafana prometheus
```

```bash
grafana cli --homepath /opt/homebrew/opt/grafana/share/grafana --pluginsDir "$PWD/demo/runtime/grafana/plugins" plugins install prometheus
```

- Bản Grafana của Homebrew không kèm nguồn dữ liệu Prometheus nên phải cài plugin như trên. Không dùng `brew services`, script tự chạy cả hai với cấu hình trong `demo/monitoring/`.
- `grafana.ini` bật `disable_sanitize_html` để panel nhúng được khung điều khiển, và `min_refresh_interval = 1s`; chỉ dùng cho máy demo chạy ở 127.0.0.1.
- Flower cài riêng trong `demo/_flower`: `python -m pip install --target demo/_flower flwr==1.23.0 numpy==1.26.4`, rồi xoá `numpy` và `typing_extensions` trùng trong `demo/_flower`.
- Tornado lấy từ `demo/_vendor`: `python -m pip install --target demo/_vendor tornado==6.5.10`.
- `_flower/`, `_vendor/`, `runtime/` và `_old_ui/` không đưa lên git.

Chạy tay từng nút (từ `Capstone_Code/`):

```bash
PYTHONPATH=demo/_flower python demo/flnet/server.py --port 8080 --rounds 50
```

```bash
PYTHONPATH=demo/_flower python demo/flnet/organization.py --organization 1 --server 127.0.0.1:8080 --mode dna
```

## Ghi chú về kết quả

- Mỗi tổ chức là một tiến trình nên dropout rút ngẫu nhiên khác lần chạy một tiến trình của luận văn. Thứ tự máy chủ nhận bản cập nhật cũng đổi theo từng lần nên F1 lệch nhẹ giữa các lần chạy. Hai lần chạy DNA 50 vòng cho F1 0,754 / 0,743 / 0,758 và 0,755 / 0,752 / 0,768 (3 tổ chức); luận văn 0,744 (trung bình 11 seed).
- `live_train.py` (một tiến trình, seed 321100, một luồng torch) cho F1 cuối của tổ chức 1 trùng `models/*.json`: 0,7554 / 0,7311 / 0,6055 / 0,7857 (không bảo vệ / DNA / DP / tự học). `flnet/organization.py` dùng hàm bảo vệ của file này.
- Mọi số tham chiếu do `reference_numbers.py` đọc và tính lại từ `results/` lúc khởi động (chạy `python reference_numbers.py` để in bảng nguồn). F1 là trung bình 3 tổ chức và 11 seed mới: 0,781 / 0,744 / 0,617 / 0,771 (không bảo vệ / DNA / DP / cục bộ); luận văn in 0,744 và 0,618, còn 0,778 và 0,774 là trên seed chọn lọc.
- Mức khôi phục ở p = 0,35, không đổi khi chọn p khác (trung bình 39 giao dịch): không bảo vệ 100; DNA TabLeak 63,0, aware 65,0; DP TabLeak 52,1, aware 61,0; bản ghi cố định 66,7. Luận văn so sánh chính thức bằng aware (65,0 và 61,0). Bảo vệ là đo thực nghiệm, không phải bảo đảm hình thức như DP.
- Dữ liệu: PaySim 6.362.620 giao dịch, gian lận 0,129%, chia phân tầng 65/15/20 rồi lấy 500.000 (325.000 / 75.000 / 100.000), không trùng giữa các tập, bộ chuẩn hoá học trên train. Ngưỡng chọn trên validation, F1 đo trên test.
- Tự học một mình có F1 cao hơn DNA trên PaySim với 3 tổ chức (RQ3 của luận văn).

## Dữ liệu đã tính sẵn

| File | Tạo bằng |
|---|---|
| `models/{unprotected,dna,dp,local}.pt/.json` | `train_models.py` (khoảng 2,5 phút) |
| `data/recovery_paysim.json` | `prepare_recovery.py worker k 9` (k = 0..8, song song) rồi `prepare_recovery.py merge` (khoảng 45 phút) |
| `data/test_pool_paysim.json` | `prepare_test.py` |
| `data/organizations_paysim.json` | `prepare_organizations.py` |

## Kiểm thử

Đã chạy qua API (giống hệt đường nút bấm dùng) 58 kiểm tra, đạt cả 58 (thêm kiểm tra gói tin, phát lại tập test, số tham chiếu và SHA-256): DNA với p = 0,35 / 0 / 0,6, Gaussian DP, không bảo vệ (mỗi cấu hình 10 vòng: đủ vòng, 30 bản cập nhật, tỉ lệ chữ bị đột biến đo được lệch p dưới 0,01, Prometheus nhận đúng vòng và F1), dừng giữa chừng, khởi động lại khi đang chạy, mô hình giám sát giao dịch chuyển sang mô hình Flower vừa huấn luyện. Bấm tay trong Grafana: đổi cơ chế, kéo p, đổi số vòng, khởi động, dừng đều hoạt động và trang không tải lại.

## Tập dữ liệu (hàng "Tập dữ liệu" trên dashboard)

Trang `/data` (nhúng trong Grafana) hiện cách chia train / validation / test của luận văn và test 2 mới cho PaySim, BAF,
IEEE-CIS, kèm mẫu giao dịch gốc và kết quả chạy lại 11 seed trên cả hai tập test. Số liệu đọc từ
`data/datasets_view.json`, tạo một lần bằng:

    python prepare_datasets_view.py

Nút **Chạy** trên trang này (`dataset_scoring.py`, API `/api/datarun/start|stop|status`) có hai chế độ:

- *Chấm trực tiếp* (chỉ PaySim): 4 mô hình demo chấm test luận văn hoặc test 2 theo từng khối, ma trận nhầm lẫn và
  F1 cộng dồn hiện dần; kết quả cuối được đối chiếu với `results/test2/demo_models/paysim.json` (khớp đúng).
  Chấm được cả Train của tổ chức 1 (dữ liệu mô hình đã học, `runtime/organizations/organization1.npz`), Train cả 3 tổ chức và
  Validation, để so với test (kiểm tra học vẹt). Hai chế độ kia không có số lưu sẵn để đối chiếu.
- *Phát lại 11 seed* (cả 3 bộ dữ liệu): tính lại F1 từ điểm rủi ro đã lưu ở bước 3 (`results/test2/rerun`), mỗi seed
  là một chấm, có trung bình và khoảng tin cậy 95%; lệch tối đa khoảng 0,001 so với file kết quả do điểm lưu float16.
  Không huấn luyện lại.

Có nghỉ ngắn giữa các bước để dễ nhìn; thời gian tính thật được ghi riêng.

## Song ngữ Việt / Anh

`monitoring/build_dashboard.py` ghi hai dashboard: `fldna-main` (tiếng Việt) và `fldna-main-en` (tiếng Anh,
http://localhost:3000/d/fldna-main-en). Bản tiếng Anh dịch mọi chuỗi qua `monitoring/i18n_en.json` (khớp nguyên câu;
thiếu bản dịch thì build dừng và báo chuỗi thiếu). Nhãn Prometheus có chữ Việt có thêm bản `_en` (`label_en`,
`metric_en`, ...). Các trang nhúng (`/control`, `/data`, `/quiz`, `/recovery`) nhận `?lang=vi|en` và dùng chung
`i18n.js`. Đổi ngôn ngữ: nút English/Tiếng Việt ở đầu dashboard, hoặc nút trong khung điều khiển và khung Tập dữ liệu
(chuyển cả dashboard).

(cần `results/test2/` từ `experiments/extra_test2_build.py` và, cho bảng kết quả, `experiments/extra_test2_report.py`).

## Thử giao dịch ngẫu nhiên (hàng "Thử giao dịch ngẫu nhiên")

Trang `/quiz` rút đều ngẫu nhiên N giao dịch từ test 2 của PaySim (không ép tỷ lệ gian lận), hoặc chấm một giao dịch
theo vị trí dòng trong file gốc, bằng 4 mô hình demo với ngưỡng chọn trên validation. Nhãn thật chỉ hiện khi bật
"Hiện đáp án". Mỗi lượt rút có seed để rút lại đúng bộ đó. Dữ liệu gốc của test 2 đọc từ `data/quiz_raw.npz`, tạo một
lần bằng `python prepare_quiz_pool.py`.
Ô "Bảo đảm có ít nhất 1 gian lận" (bật mặc định): số gian lận k lấy từ phân phối siêu bội của test 2, cắt ở k ≥ 1, rồi
rút đều k gian lận và n − k giao dịch bình thường và xáo trộn. Kết quả giống hệt việc rút ngẫu nhiên lặp lại cho tới
khi gặp lượt có gian lận (đã kiểm tra bằng 3.000 lượt lặp, n = 100). Tắt ô này để rút thuần ngẫu nhiên.
