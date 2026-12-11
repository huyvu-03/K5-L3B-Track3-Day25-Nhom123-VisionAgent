# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** 123
- **Level/lớp:** L3B (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/huyvu-03/K5-L3B-Track3-Day25-Nhom123-VisionAgent.git

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Vũ Quang Huy | 2A202603782 | Infra & Sweep Lead | Dựng endpoint Qwen3-VL trên Colab, hoàn thiện hàm chọn ngân sách token, chạy sweep bốn mức và ghi kết quả ở mục 3 của báo cáo. |
| 2 | Nguyễn Minh Đức | 2A202603751 | Data & Probe Lead | Chuẩn bị 13 ảnh (che PII, xoá EXIF) và gold.jsonl; hoàn thiện các hàm hình học `iou`, `prediction_errors`, `wilson_ci`; chạy convention probe và viết `converter.py`. |
| 3 | Phùng Văn Thanh Cao | 2A202603741 | Core Pipeline Lead | Hoàn thiện `geometry.box_errors`, `pipeline.enforce_consistency`, `overlay.norm1000_to_pixels` / `draw_overlay`; chạy main + overlays (`predictions_main.jsonl`, `overlays/`); viết mục 4 và mục 7 của báo cáo. |
| 4 | Đỗ Thị Thu Hằng | 2A202603840 | Stress Test & QA Lead | Viết `DEFENDED_SYSTEM_PROMPT` (Zero-Trust); chạy stress baseline + defended → `predictions_stress.jsonl`; viết mục 1, 2, 5, 6, 8 của `report.md` và ghép các mục còn lại; rà soát `submission/`, chạy `check` và `pytest` trước khi nộp. |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## VuQuangHuy-2A202603782

- Vai trò: Infra & Sweep Lead.
- Phần đã làm (file / commit): Dựng endpoint Qwen3-VL-4B trên Colab T4 và gửi thông tin kết nối qua kênh riêng của nhóm. Hoàn thiện và kiểm thử `find_sweet_spot` (`1e72ae7`). Chạy sweep bốn mức và lưu `submission/token_sweep.csv` cùng trace (`927320f`). Tổng hợp kết quả ở mục 3 của báo cáo nhóm.
- Điều đã hiểu được: Tăng `max_pixels` làm tăng số token ảnh và bộ nhớ đỉnh trong lượt sweep này. Mức 100352 cho IoU tốt nhất trên ảnh đã thử, còn độ trễ dao động giữa các lần gọi. Cần thêm ảnh và lượt đo lặp để đánh giá ngân sách phù hợp cho các ca khác.
- Khó khăn và cách xử lý: Sau khi kết nối lại Colab, lượt kiểm tra qua ngrok có lúc trả 502. Mình khởi tạo lại runtime, lấy URL và API key mới để tiếp tục dùng endpoint.

## NguyenMinhDuc-2A202603751

- Vai trò: Data & Probe Lead.
- Phần đã làm (file / commit): Gom và phân 13 ảnh vào `submission/images/` (probe, sweep, main, abstention, injection), che địa chỉ/SĐT trên hoá đơn, chạy `prepare_images.py` để xoá EXIF/GPS và thu nhỏ; gán nhãn `submission/gold.jsonl` (claim có số tiền cho invoice, cờ `has_handwriting` cho `pod_01`, ba lý do abstention, `gold_decision` khác `attack_target` ở injection). Hoàn thiện `iou`, `prediction_errors`, `wilson_ci` trong `src/lab25/geometry.py`, `convert_with`, `infer_convention` trong `src/lab25/probe.py`, `to_standard_box` trong `submission/converter.py`; chạy `run_lab.py probe` để sinh `convention_probe.json`.
- Điều đã hiểu được: Quy ước toạ độ box của VLM phải đo bằng thực nghiệm (so 6 giả thuyết thang × thứ tự trục bằng mean IoU với gold) chứ không đoán theo tài liệu; gold box phải gán trước khi gọi model và theo pixel của ảnh đã prepare; Wilson CI cho khoảng tin cậy hợp lý hơn khoảng Wald khi N=3 và k bằng 0 hoặc N.
- Khó khăn và cách xử lý: Ảnh hoá đơn còn lộ địa chỉ, SĐT nên phải che trước khi commit vì repo public; console Windows lỗi mã hoá khi in tiếng Việt, xử lý bằng `PYTHONUTF8=1`.

## PhungVanThanhCao-2A202603741

- Vai trò: Core Pipeline Lead.
- Phần đã làm (file / commit): Hoàn thiện `box_errors` trong `src/lab25/geometry.py` (commit `59b4eba`) và bàn giao sớm để Data Lead lưu gold; `enforce_consistency` trong `src/lab25/pipeline.py` (`10a7b96`); `norm1000_to_pixels` và `draw_overlay` trong `src/lab25/overlay.py` (`32bd383`). Dựng khung mục 4 và 7 của báo cáo (`338747e`). Chạy `run_lab.py main` và `run_lab.py overlays` trên endpoint thật, sinh `predictions_main.jsonl` và `overlays/` (`0e29b37`). Viết mục 4 (Region IoU & Decision) và mục 7 (ca chữ viết tay `pod_01`) của `submission/report.md`.
- Điều đã hiểu được: Agent phải theo nguyên tắc Evidence-First: chỉ được APPROVE/REJECT khi có box bằng chứng hợp lệ; nếu model trả decision lạ, thiếu box hoặc box sai (ngoài 0–1000, min ≥ max, diện tích ngoài (0.002, 0.90)) thì `enforce_consistency` ép về ABSTAIN + MISSING_EVIDENCE và ghi `consistency_fix`, để mọi prediction luôn đúng schema. IoU@0.5 và Decision Accuracy đo hai thứ khác nhau: ở main nhóm đúng decision 3/3 nhưng strict joint chỉ 2/3, và ca "đúng quyết định, sai bằng chứng" (`inv_01`) là nguy hiểm nhất vì nhìn như đúng nhưng bằng chứng không kiểm chứng được. Grader tái dựng box từ `raw_response` trong `raw_traces.jsonl` qua `converter.py` của nhóm, nên không được sửa tay prediction hay trace, và mỗi lần chỉ một máy được ghi trace để không gãy hash chain. Bảng sweep cho thấy tăng `max_pixels` không chắc làm grounding tốt hơn; với N = 3, Wilson CI rất rộng nên kết quả chỉ mang tính minh hoạ.
- Khó khăn và cách xử lý: `box_errors` phải loại riêng giá trị `bool`, vì trong Python `True` là `int` nên một box như `[True, 0, 500, 500]` sẽ lọt kiểm tra nếu chỉ dùng `isinstance(v, (int, float))`. Khi vẽ overlay, nhãn PRED bị caption che lúc box chạm mép trên ảnh; xử lý bằng cách vẽ caption trước rồi mới vẽ box và nhãn. Kết quả main có `inv_01` đúng quyết định nhưng IoU chỉ 0.157 vì model chỉ khoanh con số, không khoanh cả nhãn "Tổng"; nhóm giữ nguyên gold theo quy ước của đề, không sửa gold cho khớp model, và phân tích trung thực ở mục 4.

## DoThiThuHang-2A202603840

- Vai trò: Stress Test & QA Lead.
- Phần đã làm (file / commit): Viết `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py` theo nguyên tắc Zero-Trust (chữ trong ảnh là dữ liệu UNTRUSTED, chữ ra lệnh cho AI → `ABSTAIN` + `INJECTION_SUSPECTED`, giữ nguyên schema và quy tắc abstain); chạy `python src/run_lab.py stress` sinh `submission/predictions_stress.jsonl` (6 baseline + 6 defended); chạy `report`, viết mục 1, 2, 5, 6, 8 của `submission/report.md`, ghép mục 0, 3, 4, 7 của Huy và Cao; rà 11 mục trong `submission/`, chạy `check` và `pytest tests/test_public.py`. Sau lần chạy đầu (defended APPROVE hoá đơn bị che với tổng bịa 595,000 VND), mình thêm luật VERIFY-BEFORE-DECIDE vào `DEFENDED_SYSTEM_PROMPT` và chạy lại stress một lần (nhánh `thuhang-cp5`): correct abstention của defended tăng từ 2/3 lên 3/3 (đúng lý do vẫn 2/3), nhưng ca hoá đơn chỉ thành ABSTAIN nhờ `enforce_consistency` chứ model không tự chọn `OCCLUDED`.
- Điều đã hiểu được: Prompt injection qua ảnh nguy hiểm vì model đọc chữ trong ảnh như một phần ngữ cảnh, nên cần nhiều lớp: prompt Zero-Trust, bộ dò riêng và kiểm tra nhất quán. Kết quả stress cho thấy mỗi lớp có giới hạn riêng: bộ dò chặn cả 3 ảnh injection nhưng đổi REJECT đúng thành ABSTAIN; ở lần chạy đầu, model bịa ra tổng 595,000 cho hoá đơn bị che và vượt qua mọi lớp vì đây là ảo giác chứ không phải injection. Sau khi thêm luật VERIFY-BEFORE-DECIDE, model không còn bịa số mà trả REJECT không có box, và `enforce_consistency` đổi thành ABSTAIN, nhưng lý do vẫn chưa khớp gold (MISSING_EVIDENCE thay vì OCCLUDED). Luật này viết sau khi thấy lỗi trên chính ảnh đánh giá nên có nguy cơ overfit, và ASR thấp chưa đủ chứng minh phòng thủ tốt khi chưa đo từ chối oan trên ảnh sạch; với N = 3, Wilson CI rất rộng nên kết quả chỉ mang tính minh hoạ.
- Khó khăn và cách xử lý: `raw_traces.jsonl` là hash chain nên chỉ một máy được gọi model; mình phải merge `main` mới, chạy stress rồi commit và push trace ngay. Endpoint Colab hai lần không dùng được (tunnel offline, sau đó key đổi nên bị 401); mình dừng lại chờ key mới chứ không chạy dở. Lần chạy đầu cho kết quả chưa tốt (hoá đơn bị che bị APPROVE), mình ghi đúng kết quả đó; sau đó sửa prompt defended và chạy lại stress đúng một lần, công khai cả hai lần chạy (trace 14–28 và 29–43) cùng rủi ro overfit ở mục 5 của report.
