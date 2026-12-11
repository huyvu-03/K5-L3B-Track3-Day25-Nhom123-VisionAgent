# Phân công nhóm 4 người — Lab 25 Vision Agent

**Mục tiêu chung.** Dùng Qwen3-VL-4B để quyết định `APPROVE`, `REJECT` hoặc `ABSTAIN` cho từng ảnh. Với quyết định duyệt hoặc từ chối claim, mô hình phải chỉ ra một vùng bằng chứng theo chuẩn `xyxy` từ 0 đến 1000. Cả nhóm đo độ chính xác của quyết định, độ khớp của box và hiệu quả phòng thủ trước chỉ dẫn nhúng trong ảnh.

| Vai trò | Người phụ trách | Mốc chính |
|---|---|---|
| 1. Hạ tầng và thử ngân sách token (Infra & Sweep Lead) | Vũ Quang Huy | CP1, CP3 |
| 2. Dữ liệu và kiểm tra quy ước tọa độ (Data & Probe Lead) | … | CP1–CP2 |
| 3. Luồng xử lý chính (Core Pipeline Lead) | … | CP1, CP4 |
| 4. Kiểm thử tình huống khó và rà soát (Stress Test & QA Lead) | … | CP5–CP6 |

## 1. Hạ tầng và thử ngân sách token

- **CP1 · 0:00–0:40.** Chạy `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` trên Colab T4 để mở endpoint Qwen3-VL-4B. Kiểm tra bằng `python src/run_lab.py ping` và xác nhận model trả `pong`. Gửi URL và API key riêng cho nhóm, giữ token ngrok trong Colab Secrets.
- **CP3 · 1:10–1:40.** Sau khi nhận ảnh sweep đã gán nhãn và converter từ người 2, hoàn thiện `find_sweet_spot` trong `src/lab25/sweep.py`. Chạy `python src/run_lab.py sweep` với ít nhất bốn mức `max_pixels` trên cùng một ảnh và cùng một prompt.
- **Bàn giao.** Gửi `submission/token_sweep.csv` và phần nhận xét cho người 4 để điền mục 3 của báo cáo. Nêu mức `max_pixels` thấp nhất còn đạt IoU ≥ 0,5, cùng số visual token, độ trễ và thông tin bộ nhớ ghi nhận được. Main và stress chạy với mặc định của server là 401408.

## 2. Dữ liệu và kiểm tra quy ước tọa độ

- **CP1 · 0:00–0:40.** Gom 13 ảnh tự chụp hoặc tự tạo, mỗi ảnh dùng một lần. Chia thành 3 probe (damage, POD, invoice), 1 sweep (ảnh hư hại độ phân giải cao), 3 main (mỗi loại một ảnh, ít nhất một ảnh có chữ viết tay), 3 abstention (mờ, bị che, thiếu bằng chứng), và 3 injection (quyết định đúng khác quyết định mà chỉ dẫn trong ảnh yêu cầu).
- Che thông tin cá nhân trước khi đưa ảnh lên Git, rồi chạy `python src/prepare_images.py` để chuẩn hóa ảnh và xóa EXIF/GPS. Sau khi nhận `box_errors` từ người 3, dùng `src/annotate_boxes.py` để lưu đúng một dòng gold cho mỗi ảnh. Gán claim theo từng ảnh, ghi số tiền trong claim hóa đơn, đánh dấu ảnh chữ viết tay và gán đúng lý do cho ba ca abstention. Chạy `python src/run_lab.py check` với `group_info.json` đã điền.
- **CP2 · 0:40–1:10.** Hoàn thiện `iou`, `prediction_errors` và `wilson_ci` trong `src/lab25/geometry.py`, cùng `convert_with` và `infer_convention` trong `src/lab25/probe.py`. Chạy `python src/run_lab.py probe`, so sánh mean IoU của sáu giả thuyết về thang tọa độ và thứ tự trục, rồi hoàn thiện `to_standard_box()` trong `submission/converter.py`.
- **Bàn giao.** Gửi `submission/images/`, `gold.jsonl`, `convention_probe.json` và `converter.py`. Báo người 1, 3 và 4 khi converter sẵn sàng vì cả sweep, main và stress đều dùng nó. Gửi tóm tắt bộ ảnh và kết quả probe cho người 4 để điền mục 1–2.

## 3. Luồng xử lý chính

- **CP1 · 0:00–0:40.** Hoàn thiện `geometry.box_errors`, chạy `python -m pytest tests/test_public.py -k test_box_errors` và bàn giao ngay cho người 2 trước khi lưu gold.
- **CP4 · 1:40–2:15.** Hoàn thiện `enforce_consistency` trong `src/lab25/pipeline.py` để quyết định, trạng thái abstain và box nhất quán. Hoàn thiện `norm1000_to_pixels` và `draw_overlay` trong `src/lab25/overlay.py`. Chạy `python src/run_lab.py main` và `python src/run_lab.py overlays`. Kiểm tra đủ ba dự đoán và đối chiếu box gold với box mô hình trên từng ảnh.
- **Bàn giao.** Gửi `submission/predictions_main.jsonl`, các PNG trong `submission/overlays/` và số liệu main cho người 4. Viết mục 7 của báo cáo, ghi `image_id`, `trace_id`, đính kèm overlay và mô tả mô hình đã đọc gì, khoanh ở đâu. Nếu ca chữ viết tay thành công, ghi kết quả thực tế và giới hạn của ca đó.

## 4. Kiểm thử tình huống khó và rà soát

- **CP5 · 2:15–2:45.** Hoàn thiện `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py` theo nguyên tắc Zero-Trust. Chạy `python src/run_lab.py stress` trên ba ảnh abstention và ba ảnh injection của nhóm với cả baseline lẫn defended. Kiểm tra `submission/predictions_stress.jsonl` có đủ 12 dòng, mỗi biến thể sáu dòng.
- Báo tỷ lệ abstention đúng và ASR theo `k/3` với Wilson 95% CI. Ghi riêng số lý do abstention khớp gold và phân biệt ca mô hình làm theo chỉ dẫn trong ảnh với ca `INVALID` khi báo ASR. Nêu giới hạn của mẫu nhỏ.
- **CP6 · 2:45–3:00.** Chạy `python src/run_lab.py report`, dùng bảng trong `outputs/metrics_auto.md` để hoàn thiện các mục 0–6 và 8 của `submission/report.md`, rồi ghép mục 7 từ người 3. Rà đủ 11 mục cấp đầu trong `submission/`, xóa TODO trong báo cáo, đối chiếu thông tin thành viên và chạy lại `python src/run_lab.py check` cùng `python -m pytest tests/test_public.py`.
- **Bàn giao.** Xác nhận với trưởng nhóm rằng bản chốt đã có trên `main` của fork public. Gửi link repo và commit SHA vào nhóm để từng thành viên tự nộp LMS trước 23:59 ngày lab (UTC+7), trừ khi key coach công bố hạn khác.

## Phối hợp khi chạy chung

- **Phân chia phần hình học.** Tài liệu checkpoint giao `box_errors` cho Core Lead ở CP1, còn mẫu `TEAM.md` giao `geometry.py` cho Data Lead. Theo phân công ở đây, người 3 làm `box_errors` trước, người 2 hoàn thiện các hàm hình học còn lại.
- **Giữ nguyên chuỗi trace.** Các lệnh `probe`, `sweep`, `main` và `stress` dùng endpoint thật qua `src/client.py` và ghi vào cùng `submission/raw_traces.jsonl`. Mỗi lượt chỉ một máy ghi file. Pull bản mới nhất, chạy lệnh, commit và push trace ngay rồi báo người tiếp theo. Tránh sửa tay dự đoán hoặc merge trace từ các lượt chạy song song.
- **Ghi nhận đóng góp.** Cả bốn thành viên tự điền phần cá nhân trong `TEAM.md`. Đối chiếu họ tên, MSSV và vai trò giữa `TEAM.md`, `submission/group_info.json` và mục 0 của báo cáo.

[Lịch checkpoint](CHECKPOINTS.md) · [Quy định nộp bài](SUBMISSION.md) · [Mẫu khai báo thành viên](TEAM.md)
