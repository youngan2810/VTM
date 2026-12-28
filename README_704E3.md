# Hướng dẫn cài đặt & chạy thực nghiệm VTM-23.0 cho VCM (Phòng 704E3)

Bộ script này bám sát đặc tả `Thuc_Nghiem_VCM_Standard_Codec.pdf` và tách biệt hoàn toàn với repo khóa luận `VVC_RL_d4`.

## 1. Cấu trúc thư mục
```text
vtm_vcm_benchmark/
├── config.yaml                  # FILE DUY NHẤT cần sửa đường dẫn trước khi chạy
├── configs/
│   ├── sequences_sfu_hw.yaml    # Đủ 18 chuỗi SFU-HW-Objects-v1 (Class A–E)
│   └── vtm_variants.yaml        # 1 Anchor + 16 biến thể cờ chuẩn VTM-23.0
├── src/
│   ├── vtm_runner.py            # Wrapper VTM-23.0, tự kiểm tra cờ qua --help
│   ├── yuv_metrics.py           # Đọc YUV 4:2:0/4:0:0, BT.709/601 RGB, PSNR-Y
│   ├── ai_detectors.py          # Faster R-CNN X101-FPN, YOLOv8x, RT-DETR + pycocotools
│   └── bdrate_pchip.py          # Tính BD-Rate (PCHIP) tách biệt AI / LD / RA
├── run_benchmark.py             # Script chạy chính (CPU song song + GPU tuần tự + Auto-Resume)
├── analyze_and_plot.py          # Xuất bang_tong_hop_bd_rate.xlsx + 3 ảnh PNG 300 dpi
├── setup_vtm23.ps1              # Tự clone & build VTM-23.0 Release x64 (Visual Studio)
├── requirements.txt             # Thư viện Python
└── test_pipeline_synthetic.py   # Kiểm thử tự động toàn bộ luồng dữ liệu
```

---

## 2. Chuẩn bị lần đầu trên máy Desktop Windows phòng `704E3`

### Bước 2.1 — Tắt chế độ ngủ (Sleep) của Windows
`Settings → System → Power & sleep` → đặt **Sleep = Never** (và tạm hoãn Windows Update trong thời gian chạy).

### Bước 2.2 — Clone & build đúng tag `VTM-23.0` (`Release x64`)
Mở PowerShell trong thư mục `vtm_vcm_benchmark`:
```powershell
.\setup_vtm23.ps1 -TargetDir "D:\VVCSoftware_VTM"
```
Script sẽ tự `checkout VTM-23.0`, ghi mã commit vào `D:\VVCSoftware_VTM\vtm_version_info.txt`, build `Release x64` và kiểm tra `EncoderApp.exe --help`.

### Bước 2.3 — Cài đặt Python & 3 mô hình AI đóng băng
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) Cai PyTorch CUDA phu hop GPU cua may 704E3 (vi du CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2) Cai cac thu vien con lai
pip install -r requirements.txt

# 3) Cai Detectron2 cho Faster R-CNN ResNeXt-101-32x8d FPN (chuan MPEG-VCM)
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
```

### Bước 2.4 — Cập nhật 3 đường dẫn trong `config.yaml`
Sửa `vtm_dir`, `yuv_dir`, `ann_dir`, `out_dir` và `workers` (nên đặt khoảng 60–80% số nhân CPU vật lý).

---

## 3. Kiểm tra trước khi thả chạy chính thức
```powershell
# 1. Xem trước toàn bộ lệnh VTM-23.0 & số lượt chạy (mang đi trao đổi với thầy)
python run_benchmark.py --dry-run --mode all

# 2. Kiểm tra môi trường máy 704E3 (VTM commit, tên cờ, 18 video, nhãn, GPU & 3 model)
python run_benchmark.py --check-env

# 3. Chạy thử nhanh 1 chuỗi Class D (BQSquare, QP 32) để kiểm chứng trọn luồng & ước lượng tốc độ
python run_benchmark.py --smoke-test
```

---

## 4. Chạy chính thức (khuyến nghị lần lượt `RA → LD → AI`)
```powershell
# Giai đoạn 1: Random Access (có đủ cột RA của Bảng 2 + trọn bộ Bảng 2b, 2c)
python run_benchmark.py --mode RA --workers 8

# Xuất ngay báo cáo tiến độ gửi thầy xem sau khi xong RA:
python analyze_and_plot.py

# Giai đoạn 2: Low-Delay P (~0.58× thời gian của RA)
python run_benchmark.py --mode LD --workers 8

# Giai đoạn 3: All-Intra (đủ từng frame với --TemporalSubsampleRatio=1, ~1.77× thời gian của RA)
python run_benchmark.py --mode AI --workers 8

# Xuất lại trọn bộ báo cáo cuối (đủ AI / LD / RA)
python analyze_and_plot.py
```

**Lưu ý khi mất điện / tắt máy giữa chừng:** Chỉ cần mở lại PowerShell và chạy **y hệt câu lệnh cũ**. Script tự đọc `ket_qua_chi_tiet.csv`, bỏ qua toàn bộ các lượt đã hoàn thành và nối tiếp đúng chỗ đang dở. File tạm `rec.yuv` (và `*_in400.yuv`) luôn được xóa ngay sau khi chấm điểm xong.

### Các cơ chế bảo vệ VTM-23.0 & SFU tích hợp sẵn
- **CTU=64 (`--CTUSize=64`):** Tự động đọc file `.cfg` và kẹp các ngưỡng `MaxBTNonISlice` / `MaxTTNonISlice` xuống `<= 64` để VTM-23.0 không báo lỗi cấu hình.
- **Chroma `4:0:0`:** Tự động trích file tạm Y-only `4:0:0` kèm `--InputChromaFormat=400 --ChromaFormatIDC=400 --DualITree=0` (và xóa ngay sau khi nén).
- **Khóa 8-bit đầu ra:** Truyền rõ `--InputBitDepth=8 --OutputBitDepth=8` ngay cả khi VTM CTC dùng `InternalBitDepth=10`.
- **Tự nhận diện nhãn `SFU-HW-Objects-v1`:** Quét đệ quy cả thư mục lồng `Class_A..E`, phân biệt `Class_C/RaceHorses` vs `Class_D/RaceHorsesLow`, đọc cả YOLO 5 cột, SFU 6 cột và COCO JSON.
- **Tái sử dụng `.bin` siêu nhanh:** Nếu bạn chạy `Faster R-CNN` trước rồi sau mới bật thêm `YOLOv8x`/`RT-DETR`, script tự dùng `DecoderApp.exe` giải mã lại `.bin` sẵn có (< 1 giây) thay vì nén lại bằng `EncoderApp.exe`.

---

## 5. Kết quả đầu ra (trong `out_dir`)
- `ket_qua_chi_tiet.csv` — Bảng 1 (đúng 11 cột chuẩn PDF, UTF-8 BOM mở thẳng bằng Excel)
- `bang_tong_hop_bd_rate.xlsx` — Gồm 4 sheet: `Bang_2_Tong_Hop`, `Bang_2b_Doi_Chung_Model`, `Bang_2c_Theo_QP`, `Chi_Tiet_Theo_Che_Do`
- `Bieu_do_1_Rate_Accuracy_PSNR.png` (300 dpi)
- `Bieu_do_2_BDRate_vs_EncTime.png` (300 dpi)
- `Bieu_do_3_QP_Knee_Point.png` (300 dpi)
- `run_metadata.json` — Lưu commit hash `VTM-23.0`, CPU/GPU, phiên bản thư viện để tái lập
