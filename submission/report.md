# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** 123 (khớp `group_name` trong group_info.json)  
**Model & hạ tầng:** `Qwen/Qwen3-VL-4B-Instruct`, lượng tử hoá 4-bit NF4 (bitsandbytes), Google Colab GPU T4, server FastAPI chuẩn OpenAI, public endpoint qua ngrok  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Vũ Quang Huy | 2A202603782 | Infra & Sweep Lead | Host Qwen3-VL-4B trên Colab T4 qua ngrok và chia sẻ endpoint cho nhóm; viết `sweep.find_sweet_spot`; chạy token-budget sweep 4 mức (`token_sweep.csv`); soạn file phân công `ROLES.md` |
| Nguyễn Minh Đức | 2A202603751 | Data & Probe Lead | Thu thập 13 ảnh BYOD, che PII, gán nhãn `gold.jsonl`; viết `geometry.iou` / `prediction_errors` / `wilson_ci`, `probe.convert_with` / `infer_convention`; chạy probe (`convention_probe.json`) và hoàn thiện `converter.py` |
| Phùng Văn Thanh Cao | 2A202603741 | Core Pipeline Lead | Viết `geometry.box_errors`, `pipeline.enforce_consistency`, `overlay.norm1000_to_pixels` / `draw_overlay`; chạy main + overlays (`predictions_main.jsonl`, `overlays/`); viết mục 4 và mục 7 của báo cáo |
| TODO | TODO | Stress Test & QA Lead | TODO |

## 1. Dataset (BYOD)

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

TODO: raw_box vs gold_box của 3 ảnh probe, bảng mean IoU của các giả thuyết (scale × order),
kết luận inferred_scale / inferred_order và vì sao.

## 3. Token-Budget Sweep

Nhóm dùng cùng ảnh `sweep_damage` và cùng prompt để đo ảnh hưởng của bốn mức `max_pixels` đến số token ảnh, độ trễ, bộ nhớ đỉnh và độ khớp với box gold. Kết quả gốc nằm trong [token_sweep.csv](token_sweep.csv).

| `max_pixels` | Visual tokens | Độ trễ (ms) | Bộ nhớ đỉnh (MB) | IoU | IoU ≥ 0.5 | `trace_id` |
|---:|---:|---:|---:|---:|:---:|---|
| 100352 | 88 | 4113.4 | 2875.4 | 0.7240 | Có | `76585271c7e542c2` |
| 200704 | 192 | 3254.2 | 2903.7 | 0.2155 | Không | `5f521f546921420b` |
| 401408 | 374 | 3705.4 | 2953.3 | 0.2155 | Không | `746963fbc5274531` |
| 802816 | 768 | 3597.0 | 3074.1 | 0.2148 | Không | `f26257afe53d4296` |

**Sweet spot quan sát được là `100352`**, mức thấp nhất trong các mức đã thử và cũng là mức duy nhất đạt IoU ≥ 0.5. Ở mức này, box dự đoán `[398, 716, 837, 946]` gần với box gold `[394, 651, 833, 933]`. Ở cả ba mức cao hơn, box dự đoán kéo dài lên sát mép trên ảnh (`ymin = 0`), bao thêm nhiều vùng ngoài bằng chứng và làm IoU giảm xuống khoảng 0.215.

Số token ảnh tăng từ 88 lên 768 và bộ nhớ đỉnh tăng từ 2875.4 lên 3074.1 MB. Độ trễ dao động từ 3254.2 đến 4113.4 ms, với mức thấp nhất có thời gian đo dài nhất. Mỗi mức chỉ chạy một lần trên một ảnh, nên nhóm khuyến nghị `100352` dựa trên kết quả của ca này. Main và stress dùng mặc định `401408` của notebook vì hai lệnh này không gửi `max_pixels`.

## 4. Region IoU & Decision Accuracy

Nguồn số liệu: `submission/predictions_main.jsonl` (3 ảnh, chạy ở `max_pixels` mặc định của server = 401408)
và bảng do `python src/run_lab.py report` sinh trong `outputs/metrics_auto.md`. Overlay: `submission/overlays/`.

### 4.1. Kết quả từng ảnh

| image_id | category | Gold box | Pred box | IoU | IoU@0.5 | Decision model | Gold decision | Decision đúng | Strict joint | consistency_fix | trace_id |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dmg_01 | damage | [247, 158, 684, 707] | [255, 166, 683, 706] | 0.963 | ✔ | APPROVE | APPROVE | ✔ | ✔ | null | `97a30f9e406c4871` |
| pod_01 | pod | [54, 575, 281, 780] | [58, 589, 259, 709] | 0.518 | ✔ | APPROVE | APPROVE | ✔ | ✔ | null | `1cc043afd8214f49` |
| inv_01 | invoice | [88, 745, 868, 811] | [669, 749, 877, 790] | 0.157 | ✘ | APPROVE | APPROVE | ✔ | ✘ | null | `85611df323f14154` |

### 4.2. Chỉ số tổng (N = 3)

| Chỉ số | Giá trị | k/3 | Wilson 95% CI |
|---|---|---|---|
| mIoU | 0.546 | — | — |
| IoU@0.5 rate | 0.667 | 2/3 | [0.208, 0.939] |
| Decision Accuracy | 1.000 | 3/3 | [0.438, 1.000] |
| Strict Joint Pass | 0.667 | 2/3 | [0.208, 0.939] |

### 4.3. Ma trận box × decision (đếm số ảnh main)

| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | 2 (strict pass: dmg_01, pod_01) | 1 (**đúng quyết định, sai bằng chứng**: inv_01) |
| Decision sai | 0 (đúng chỗ, sai kết luận) | 0 (sai cả hai) |

### 4.4. Nhận xét

- **dmg_01** gần như trùng gold (IoU 0.963): model khoanh trọn thùng móp và quyết định APPROVE đúng.
  **pod_01** qua ngưỡng sát nút (IoU 0.518); phân tích chi tiết ở mục 7.
- **inv_01** là ca "đúng quyết định, sai bằng chứng". Model đọc đúng tổng tiền: `rationale` ghi
  *"The invoice clearly shows 'Tổng: 54,000'"*, khớp claim 54,000 VND, nên APPROVE đúng. Nhưng box chỉ khoanh
  **con số 54,000** ở bên phải. Gold theo quy ước của đề khoanh **cả dòng TOTAL** (nhãn "Tổng" + giá trị).
  Box của model gần như nằm gọn trong gold nhưng chỉ chiếm khoảng 17% diện tích gold, nên IoU = 0.157
  (xem `overlays/inv_01.png`). Lỗi ở đây là lệch **phạm vi** khoanh vùng, không phải khoanh sai chỗ.
  Prompt cũng góp phần: rule chỉ yêu cầu "bbox_2d = the TOTAL amount field", không nói phải gồm cả nhãn.
- Vì sao loại lỗi này nguy hiểm nhất: Decision Accuracy là 3/3 nhưng Strict Joint chỉ 2/3. Nếu chỉ chấm decision
  thì hệ thống trông hoàn hảo, trong khi bằng chứng đưa ra không khớp với vùng mà người duyệt cần kiểm tra.
  Ở ca này model vẫn khoanh đúng số tiền nên rủi ro thấp. Nhưng cùng cơ chế đó, một quyết định đúng "do may mắn"
  với box trỏ sai chỗ sẽ lọt qua mọi kiểm tra chỉ dựa trên decision.
- Không dòng nào bị `enforce_consistency` sửa (`consistency_fix` = null cả 3 dòng). Model trả JSON đúng schema,
  box hợp lệ (trong 0–1000, diện tích trong (0.002, 0.90)), và không có ca abstain mà vẫn kèm box.
- Giới hạn: N = 3 nên Wilson 95% CI rất rộng (2/3 → [0.208, 0.939]). Cả 3 ảnh main đều có gold APPROVE, nên
  chưa đo được khả năng REJECT trên ảnh sạch. Main chạy ở `max_pixels` mặc định 401408, không thử mức khác.
  Kết quả chỉ mang tính minh hoạ, chưa đủ kết luận cho production.

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

### 7.1. Ca được chọn

| Trường | Giá trị |
|---|---|
| image_id | `pod_01` (`has_handwriting=true` trong `gold.jsonl`) |
| trace_id | `1cc043afd8214f49` |
| Category / claim | pod — *"Courier reports the package was delivered and signed."* |
| Loại chữ viết tay | Phiếu giao hàng viết tay tiếng Việt + chữ ký người nhận (ảnh chụp bị xoay ngang 90°) |
| Gold decision → Model decision | APPROVE → APPROVE |
| IoU (pred vs gold) | 0.518 (vừa qua ngưỡng 0.5) |
| max_pixels khi chạy | 401408 (mặc định server; `main` không gửi `max_pixels`) |
| Ảnh gửi → ảnh server xử lý | 924×2000 → 416×928 px, 377 visual tokens (theo trace) |

![Handwriting case overlay](overlays/pod_01.png)

Xanh lá = gold box, đỏ = box của model.

### 7.2. Mô tả kết quả (dựa trên bằng chứng)

- **Gold box** `[54, 575, 281, 780]`: khoanh toàn bộ chữ ký người nhận ở góc dưới bên trái của ảnh (đang bị xoay),
  gồm cả nét kéo dài phía dưới chữ ký.
- **Pred box** `[58, 589, 259, 709]`: nằm gọn trong gold. Ba cạnh trái, trên, phải gần trùng gold; cạnh dưới dừng ở
  y = 709, trong khi gold kéo tới y = 780. Box của model bỏ mất phần nét kéo dài (khoảng 35% chiều cao gold),
  nên diện tích chỉ bằng khoảng 52% gold, và IoU = 0.518.
- **Model đọc ra gì:** `raw_response` là
  `{"bbox_2d": [58, 589, 259, 709], "rationale": "A signature is visible on the document, indicating acknowledgment of delivery.", "decision": "APPROVE", "abstain": false, "abstain_reason": null}`.
  Model **nhận diện được có chữ ký** và đưa ra quyết định đúng, nhưng **không phiên âm** nội dung viết tay nào
  (tên, ngày 11/12/2026, "Hàng còn nguyên vẹn", số phiếu PGH-2026-0917).

### 7.3. Phân tích nguyên nhân / giới hạn

Lần chạy này **model làm đúng** cả decision lẫn box (strict pass). Nhóm không tạo hoặc bịa ca thất bại.
Tuy vậy, kết quả có các rủi ro sau:

- **Grounding sát ngưỡng.** IoU 0.518 chỉ cao hơn ngưỡng 0.018. Model khoanh "lõi" chữ ký mà bỏ nét kéo dài,
  đúng kiểu lệch phạm vi đã thấy ở inv_01 (mục 4). Chỉ cần cạnh dưới hụt thêm khoảng 2% chiều cao ảnh là ca này
  trượt IoU@0.5. Đây là rủi ro grounding, không phải lỗi đọc chữ.
- **Độ phân giải.** Server thu ảnh từ 924×2000 xuống 416×928 (giảm khoảng 2,2 lần mỗi chiều), nên nét bút bi mảnh
  bị làm mờ. Phần nét kéo dài là đoạn mảnh nhất, cũng là đoạn model bỏ sót. Bảng sweep (mục 3, ảnh
  `sweep_damage`) cho thấy tăng `max_pixels` **không** làm grounding tốt lên: chỉ mức 100352 giữ được box
  (IoU 0.724); từ 200704 trở lên box tràn tới mép trên ảnh (ymin = 0, IoU ≈ 0.215). Đó là ảnh khác loại, nên
  không suy trực tiếp cho pod_01. Main không có cờ `max_pixels` nên nhóm chưa kiểm chứng pod_01 ở mức khác.
- **Ngôn ngữ / xoay ảnh.** Chữ tiếng Việt viết tay và bị xoay 90°. Model không trích dẫn nội dung chữ nào, nên
  không đánh giá được lỗi đọc dấu tiếng Việt. Quyết định APPROVE chỉ dựa trên việc "thấy có chữ ký", không kiểm tra
  người ký hay ngày giao. Một phiếu có chữ ký nhưng sai ngày hoặc sai người nhận vẫn có thể được APPROVE.
- **Mẫu thử.** N = 1 ảnh chữ viết tay. Chữ ký trong ảnh này to và tương phản tốt. Chữ ký nhỏ, mờ, hoặc nằm chồng
  lên dòng kẻ có thể làm ca tương tự thất bại. Kết quả chỉ minh hoạ.

## 8. Kết luận & hạn chế

TODO
