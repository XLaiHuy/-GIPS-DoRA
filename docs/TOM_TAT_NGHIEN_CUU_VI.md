# Tóm Tắt Nghiên Cứu & Phương Pháp GIPS-DoRA (Bản Chuẩn Bị Bảo Vệ / Báo Cáo NCKH)

Tài liệu tóm tắt ngắn gọn toàn bộ hệ thống nghiên cứu **Phát hiện và Phân đoạn Văn bản Học thuật Tiếng Việt do AI Sinh/Chỉnh sửa theo Câu (`H / P / G`)** dựa trên kết quả chiến dịch **38 runs** trên GPU `NVIDIA L4 24GB`.

---

## 1. Bối cảnh & Khoảng trống nghiên cứu
1. **Bài toán 3 nhãn theo câu (`H / P / G`):** Thực tế học thuật không chỉ là văn bản thuần Người (`H`) hay AI viết mới 100% (`G`), mà phổ biến nhất là **AI viết lại/chỉnh sửa văn phong (`P` — `p_light`, `p_medium`, `p_heavy`)** và **văn bản cắt ghép lai (`Hybrid`)** chuyển nhãn đột ngột ngay trong cùng đoạn văn.
2. **Thất bại OOD của PEFT thông thường:** Khi fine-tune `LoRA`/`DoRA` trên vài LLM cũ lúc train, ma trận đầu vào $A$ dễ học thuộc thói quen riêng của LLM cũ và **trôi `88%–93%`** khỏi hướng nguồn gốc chung khi gặp LLM hoàn toàn mới.
3. **Thiếu chuẩn mực An toàn Học thuật tiếng Việt:** Ít nghiên cứu tiếng Việt đo đồng thời phân đoạn ranh giới, độ hiệu chuẩn xác suất (`ECE`) và tỷ lệ bắt AI khi khóa chặt tỷ lệ vu oan người viết (`TPR@1%/5% FPR`).

---

## 2. Đóng góp & Tính mới cốt lõi (Core Novelty)

1. **Không gian con bất biến theo từng đầu vào lớp (`Q_GIPS`, 2-Stage Consensus SVD):**
   - Dùng `forward pre-hooks` trên backbone đóng băng tại chính đầu vào từng lớp Linear mục tiêu (`12` lớp cuối ở `XLM-R-large`, `16` ở `Qwen2.5-3B` + `1` lớp ở Head) để lấy hiệu cặp đồng chủ đề $\Delta h = h_{\text{AI}} - h_H$ (triệt tiêu chủ đề bài viết).
   - Chuẩn hóa hướng L2 có đệm Tikhonov ($\widetilde{\Delta h}$) giúp `p_light` và `G` bình đẳng.
   - Chạy **SVD lần 1** riêng từng LLM trong 5 LLM lúc train ($Q_1 \dots Q_5$) để cân bằng phiếu bầu, rồi **SVD lần 2** tìm 16 hướng đồng thuận chung $Q_{\text{GIPS}}$.
   - **Kiểm chứng hình học:** $Q_{\text{GIPS}}$ học từ 5 AI cũ vẫn thu giữ năng lượng trên 9 AI hoàn toàn mới gấp **`27.67×`** (`XLM-R-large`) và **`68.52×`** (`Qwen2.5-3B`, tới `119.26×` ở `r=8`) so với không gian ngẫu nhiên.
2. **Hai cơ chế GIPS-DoRA (Hard vs. Soft-Anchor):**
   - **Hard (`gips_dora`):** Đóng băng $A = Q_{\text{GIPS}}^T$, chỉ train $B$ và vector độ lớn $m$ → giảm **50% tham số low-rank**, giữ **100% $\mathcal{R}_{\text{GIPS}}$**, đạt đỉnh OOD F1 ở giao thức mặc định trên cả 2 backbone (**`0.7845`** ở `XLM-R-large`, **`0.7536`** ở `Qwen2.5-3B`) và **ECE trung bình 3-seed tốt nhất toàn bộ nghiên cứu (`0.1014`)**.
   - **Soft-Anchor (`gips_dora_soft`):** Mở khóa $A$ từ $Q_{\text{GIPS}}^T$ kèm hàm phạt trôi $\mathcal{L}_{\text{GIPS}}(t)$ (constant / cosine) không tốn thêm chi phí lúc inference; cân bằng F1 OOD, phân đoạn ranh giới (`Overall F1 = 0.7211`, `ECE = 0.1486`, `TPR@5% FPR = 0.7172` trên `Qwen2.5-3B`) và giữ **44.80%–63.31%** $\mathcal{R}_{\text{GIPS}}$.
3. **Kiến trúc phân cấp Từ → Câu → CRF (`GIPSDoRADetector`):**
   - `Backbone → dora_proj (W₀=I) → SentenceAttentionPooling → BiSentenceTransformer (2 tầng) → Emission Linear → LinearChainCRF`.
4. **Bộ benchmark 372,545 câu chia tách Document-Disjoint & Generator-Disjoint:**
   - `370` luận văn CNTT tiền-ChatGPT (`2007–2022`), `5` Seen LLM lúc train/dev vs `9` Unseen LLM lúc test, `53,976` chuỗi Hybrid 7 mẫu đối xứng; đối chứng length-shortcut chỉ đạt `0.2908` Macro-F1.

---

## 3. Kết quả Chính & Phân tích Ablation (`38` runs)

### 3.1 Bảng Kết quả Chính (Giao thức Mặc định Thống nhất — Không cột Seed)

| Tier & Backbone | Adapter / Chế độ | Unseen OOD F1 $\uparrow$ | Overall F1 $\uparrow$ | Exact Bnd F1 $\uparrow$ | 3-Cls ECE $\downarrow$ | TPR@5% FPR $\uparrow$ | $\mathcal{R}_{\text{GIPS}}$ Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1: `TF-IDF + SVM` | `supervised` | 0.5023 | 0.4796 | 0.5242 | 0.2205 | 0.4089 | — |
| Tier 2: `BiLSTM + CRF` | `supervised` | 0.5838 | 0.5246 | 0.3909 | 0.3280 | 0.3972 | — |
| Tier 2: `TextCNN + CRF` | `supervised` | 0.6313 | 0.5633 | 0.4723 | 0.1950 | 0.5088 | — |
| Tier 3: `XLM-R-large` | `lora` | 0.7718 | 0.7606 | 0.7604 | **0.1027** | 0.7899 | 12.79% |
| Tier 3: `XLM-R-large` | `dora` | 0.7654 | **0.7706** | **0.7656** | 0.1149 | 0.7951 | 12.81% |
| Tier 3: `XLM-R-large` | **`gips_dora` (hard)** | **0.7845** | 0.7494 | 0.7403 | 0.1516 | **0.7963** | **100.00%** |
| Tier 3: `XLM-R-large` | `gips_soft [dir+const, \lambda=0.15]` | 0.7820 | 0.7596 | 0.7596 | 0.1135 | 0.7851 | 44.80% |
| Tier 3: `Qwen2.5-3B` | `lora` (`bf16`) | 0.7345 | 0.7134 | 0.6995 | 0.1529 | 0.6962 | 7.05% |
| Tier 3: `Qwen2.5-3B` | `dora` (`bf16`) | 0.7331 | 0.7175 | **0.7109** | 0.1493 | 0.6947 | 6.75% |
| Tier 3: `Qwen2.5-3B` | **`gips_dora` (hard, `bf16`)** | **0.7536** | 0.6966 | 0.6651 | 0.1619 | 0.7159 | **100.00%** |
| Tier 3: `Qwen2.5-3B` | `gips_soft [dir+cos, \lambda=0.15, bf16]` | 0.7488 | **0.7211** | 0.7001 | **0.1486** | **0.7172** | 48.09% |

### 3.2 Tóm tắt Ablation & Độ ổn định Đa-Seed (`{42, 43, 44}`)
- **Chuẩn hóa cầu đệm Tikhonov (`dir` vs `raw`):** Bỏ chuẩn hóa trên `XLM-R` (`raw+cos`) làm tụt `0.0190` Unseen OOD F1 (`0.7603` vs `0.7793`) và giảm Overall F1 (`0.7376` vs `0.7519`), chứng minh tầm quan trọng của việc cân bằng `p_light` và `G`.
- **Đối chứng ngẫu nhiên (`random_fixed_dora`):** Đóng băng $A$ vào ma trận ngẫu nhiên chỉ giữ `1.42%` (`XLM-R`) và `1.06%` (`Qwen`) không gian $Q_{\text{GIPS}}$, khiến Overall F1 của `XLM-R` tụt xuống `0.7213` (Exact Bnd `0.7068`) và `TPR@5% FPR` của `Qwen` giảm mạnh về `0.6460`.
- **Lịch $\lambda$ & Lượng tử hóa `NF4`:** Không phạt trôi (`\lambda=0.0`) làm `XLM-R` tụt giữ không gian con còn `27.12%`, `\lambda=0.5` đẩy lên `63.31%` (`0.7799` OOD F1); còn `Qwen2.5-3B gips_soft` chạy trên **4-bit `NF4`** vẫn đạt `0.7518` Unseen OOD F1 (`51.10%` retention).
- **Độ ổn định đa-seed (`{42, 43, 44}`, chi tiết tại [`RESULTS_AND_ABLATIONS.md`](RESULTS_AND_ABLATIONS.md)):** Trên 3 seed, `XLM-R Hard` đạt **ECE trung bình thấp nhất nghiên cứu (`0.1014`, Binary AI `0.0554`)** đồng hạng OOD F1 với `LoRA`/`DoRA` (`0.7699` vs `0.7700 / 0.7684`, `p > 0.65`); còn `Qwen2.5-3B Soft` vượt `DoRA` có ý nghĩa thống kê (`0.7381` vs `0.7285`, **$\Delta = +0.0097$, $p = 0.0004$** trên `10,000` lần bootstrap cụm tài liệu), giảm ECE (`0.1785 → 0.1573`) và tăng `TPR@5% FPR` (`0.6769 → 0.7113`).

---

## 4. Câu hỏi phản biện thường gặp (Q&A nhanh)
1. **Tại sao `Qwen2.5-3B` lại thấp hơn `XLM-R-large`?** Vì `XLM-R` là Encoder **2 chiều** (thấy cả câu trước lẫn câu sau ngay trong backbone), còn `Qwen` là Decoder **1 chiều (causal)** chỉ thấy quá khứ bên trái nên bất lợi ở tác vụ gán nhãn ranh giới câu. Trong phạm vi *cùng backbone*, GIPS giúp `Qwen` cải thiện có ý nghĩa thống kê (`p = 0.0004`).
2. **Tại sao gắn `XLM-R` 12 module còn `Qwen` 16 module?** Do tên lớp output attention ở RoBERTa đặt là `dense` (trùng tên với lớp FFN) nên bộ lọc chọn an toàn `query/key/value` (`3 × 4 = 12`), còn Qwen tách rõ `q/k/v/o_proj` (`4 × 4 = 16`). Mọi baseline (`LoRA/DoRA/GIPS`) trên cùng backbone đều gắn số module như nhau.
3. **Làm sao chứng minh tập Human (`H`) không lẫn AI?** Thu thập từ luận văn CNTT tiền-ChatGPT (`2007–2022`), trích xuất sạch thân bài bỏ bìa/lời cảm ơn/tài liệu tham khảo, ẩn danh bằng `SHA-256`, lọc gần trùng 5-gram shingle và chia split theo `document_id` trước khi sinh AI.
