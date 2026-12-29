# hi-am-lab

Kiểm chứng số học chính xác (Fraction) các con số trong abstract của
**Hi-AM** — *Hi-AM: Efficient World-Action Modeling for Humanoid
Loco-Manipulation* (Zhaowei Lu + 14 tác giả, arXiv:2612.44425, nộp
28/12/2026). Chỉ đọc abstract chính thức trên arXiv; repo này **không**
tái lập Hi-AM, backbone DiT/DDT, mean flow, LIBERO-Plus, SIMPLE hay các
suite humanoid thật. Mọi mô hình đồ chơi đều ghi rõ là đồ chơi.

## Bối cảnh từ abstract

- Hi-AM dự đoán tương lai trong không gian đặc trưng ngữ nghĩa của một
  visual encoder đóng băng thay vì latent video-VAE; backbone DiT sâu-hẹp,
  đầu DDT nông-rộng bị bỏ khi suy luận; dual improved mean flows cho
  action denoising ít bước; reweighting token thị giác theo hành động.
- **0,9B tham số**, không pretraining video-generation hay embodied, đạt
  **68,1%** trên LIBERO-Plus bị nhiễu với action denoising **2 bước**,
  hơn Fast-WAM 6B (53,8%), các compact WAM (58,3%, 25,3%) và OpenWAM-α
  6B đã pretrain (67,7%).
- Hơn compact WAM trên SIMPLE humanoid (không kèm số); **85%** và **70%**
  thành công trên hai suite tác vụ humanoid hai chân thật, suy luận
  onboard.
- Thêm pretraining embodied đa nguồn + giám sát không gian chỉ lúc huấn
  luyện: LIBERO-Plus lên **82,2%** ở cùng footprint 0,9B.

Abstract không nêu: số episode LIBERO-Plus, điểm từng tác vụ/nhiễu, độ
trễ/FPS/phần cứng onboard, số SIMPLE, cỡ mẫu và baseline của hai suite
thật, số bước denoising của baseline, kích thước đầu DDT bị bỏ, kích
thước encoder đóng băng (có tính vào 0,9B không), hay độ lệch giữa các
seed.

## Phát hiện chính

1. **Nhỏ hơn 20/3 ≈ 6,67 lần** (0,9B = 15% của 6B) mà hơn Fast-WAM
   **14,3 điểm** (68,1 vs 53,8), cắt 13/42 ≈ 30,95% thất bại của
   Fast-WAM. Đây là biên độ lớn, chắc chắn.
2. **Biên độ trước OpenWAM-α chỉ 0,4 điểm** (68,1 vs 67,7), cắt đúng
   4/323 ≈ 1,24% thất bại. Làm tròn 0,1 không lật được thứ tự (gap thật
   trong [0,3; 0,5) điểm), nhưng đồ chơi thống kê: phân giải 0,4 điểm
   bằng test hai tỉ lệ không ghép cặp cần ~104.000 episode/nhánh, trong
   khi 14,3 điểm chỉ cần ~82 — abstract không nêu số episode nên biên độ
   0,4 điểm chưa chứng minh được là hơn thật, còn 14,3 điểm thì gần như
   chắc.
3. **Pretraining embodied cộng 14,1 điểm** (68,1 → 82,2), cắt
   141/319 ≈ 44,2% thất bại còn lại — gấp 141/4 = **35,25 lần** biên độ
   0,4 điểm trước OpenWAM-α, và gần như bằng đúng khoảng cách kiến trúc
   trước Fast-WAM (14,1 vs 14,3, chênh 0,2). Đọc ngược: "không pretrain
   vẫn hơn model 6B đã pretrain" đúng nhưng mỏng; chính dữ liệu pretrain
   mới là đòn bẩy lớn, và khi cả hai cùng pretrain thì Hi-AM hơn
   OpenWAM-α 14,5 điểm.
4. **Nhãn "compact WAM" trải 33,0 điểm** (58,3% và 25,3%): khoảng trải
   trong nhóm compact gấp 3,37 lần lợi thế của Hi-AM trước compact tốt
   nhất (9,8 điểm); Hi-AM gấp 681/253 ≈ 2,69 lần điểm compact tệ nhất.
   Chọn baseline compact nào quyết định câu chuyện — abstract không nêu
   tên/kích thước hai compact này.
5. **Đồ chơi hiệu quả**: 227/3 ≈ 75,67 điểm/B cho Hi-AM so với 269/30 ≈
   8,97 của Fast-WAM (tỉ lệ 2270/269 ≈ 8,44x) và 677/60 ≈ 11,28 của
   OpenWAM-α (6,71x); bản pretrain 274/3 ≈ 91,33 điểm/B. Chỉ số tuyến
   tính theo điểm nên tâng bốc model nhỏ gần trần điểm — chỉ là tỉ lệ
   kiểm kê. Trọng số đồ chơi BF16: 1,8 GB so với 12 GB (INT8: 0,9 vs
   6 GB).
6. **Đồ chơi compute**: proxy tham số × bước của Hi-AM là 0,9 × 2 = 1,8
   B-bước; model 6B hoà vốn ở 0,3 bước, nên ngay một bước 6B duy nhất
   đã gấp 10/3 ≈ 3,33 lần proxy. Nhưng số bước của baseline, kích thước
   đầu DDT bị bỏ khi suy luận (tham số suy luận thật < 0,9B, không rõ
   bao nhiêu) và encoder đóng băng đều không nêu, nên chi phí onboard
   thật không xác định từ abstract.
7. **Hai suite thật 85% và 70%**: chênh 15 điểm, tỉ lệ thất bại 15% vs
   30% — đúng gấp đôi; gộp hai suite nằm trong (70, 85), trọng số đều
   77,5%. Mẫu số không nêu: mẫu số nhỏ nhất tương thích là 17/20 và
   7/10, và đồ chơi Wilson cho 17/20 cho CI 95% khoảng [0,64; 0,95] —
   không mẫu số, không baseline thì hai con số này chưa so được với ai.
8. **68,1% khó là đếm thô**: dưới dạng k/n chính xác cần mẫu số 1.000
   (681/1000); nhiều khả năng là trung bình qua tác vụ/nhiễu — cách gộp
   mà abstract bỏ qua, và nó quyết định độ chắc của mọi biên độ ở trên.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```

Thư viện chuẩn thuần (Fraction, math, unittest), không dependency.

## English summary

Exact-arithmetic (Fraction) census of the numbers in the Hi-AM abstract
(arXiv:2612.44425): a 0.9B world-action model scoring 68.1% on perturbed
LIBERO-Plus with 2-step action denoising, vs 6B Fast-WAM at 53.8%,
compact WAMs at 58.3/25.3%, and pretrained 6B OpenWAM-alpha at 67.7%;
embodied pretraining lifts it to 82.2% at the same size, and two real
humanoid suites report 85% and 70%. Findings: the 14.3-point margin over
Fast-WAM is solid, but the 0.4-point margin over OpenWAM-alpha would
need ~10^5 episodes per arm to resolve unpaired (episode counts are not
stated); the pretraining lift (+14.1 points, 44.2% of remaining failures)
is 35.25x that margin and nearly equals the whole architecture gap; the
"compact WAM" label spans 33.0 points; and the real-suite percentages
have no denominators or baselines. Abstract only; no reimplementation.
