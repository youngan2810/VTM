# VTM-23.0 VCM Component Ablation Benchmark (Desktop LAB 704E3)

Bộ script chính thức để đánh giá đầy đủ ảnh hưởng của từng thành phần mã hóa trong chuẩn nén **H.266/VVC (`VTM-23.0`)** lên hiệu năng **Video Coding for Machines (VCM)**, bám sát đặc tả `Thuc_Nghiem_VCM_Standard_Codec.pdf` và đã được kiểm chứng thực tế trên cả **3 chế độ `RA`, `LD`, `AI`** (`552/552` lượt nén `VTM-23.0` thật, `960` dòng CSV, `0` lỗi).

---

## Tổng quan thực nghiệm

- **Phần mềm tham chiếu:** `VTM-23.0` (`EncoderApp` / `DecoderApp`, tự động lưu commit hash vào `run_metadata.json`).
- **Tập dữ liệu:** `SFU-HW-Objects-v1` (18 chuỗi video gốc `.yuv`, Class A–E, hỗ trợ cả nhãn `COCO JSON` và thư mục lồng `Class_A..E/*.txt` 5/6 cột).
- **Thành phần đánh giá (7 nhóm, 1 Anchor + 16 biến thể):**
  1. *In-loop Filters:* Tắt DBF, tắt SAO, tắt ALF (+CCALF), tắt SAO + ALF (+CCALF)
  2. *Transform & Quantization:* Tắt MTS, tắt LFNST, đổi `ScalingList` (HVS JCTVC-H1104 vs. Flat)
  3. *Chroma:* Bỏ/giảm kênh màu `Cb/Cr` (`4:0:0` luma-only hoặc tăng `CbQpOffset`/`CrQpOffset`)
  4. *GOP / Inter:* Đổi `IntraPeriod` (`64` vs. `32` trên `RA`)
  5. *Heavy Tools:* Tắt `LMCS`, tắt `MIP` (`AI/RA`), tắt `Affine` (`LD/RA`)
  6. *Partition (QTMT / CTU):* Giới hạn `MTT=1`, tắt MTT chỉ giữ QT (`MTT=0`), thu nhỏ `CTU=64`
  7. *PerceptQPA:* Bật `--PerceptQPA=1` (so với mặc định `0`)
- **Chế độ cấu hình (chạy tách bạch, KHÔNG trộn chung BD-Rate):** `RA` (`IntraPeriod=32`), `LD` (Low-Delay P), `AI` (All-Intra, ép `--TemporalSubsampleRatio=1`).
- **Dải QP:** `22, 27, 32, 37, 42, 47` (6 mức).
- **3 mô hình AI đóng băng (không fine-tune):**
  - `Faster R-CNN ResNeXt-101-32x8d FPN` (`detectron2` — chuẩn MPEG-VCM, chạy trên cả `RA`, `LD`, `AI`)
  - `YOLOv8x` (one-stage, đối chứng Bảng 2b trên `RA`)
  - `RT-DETR` (`rtdetr-x.pt`, Transformer, đối chứng Bảng 2b trên `RA`)
- **Chỉ số đánh giá:** `Bitrate (bpp)`, `Enc Time (s)`, `PSNR-Y (dB)`, `mAP@0.5:0.95`, `AP_S (vật nhỏ)`, `BD-Rate` nội suy **PCHIP** tách bạch theo từng chế độ.

---

## Cấu trúc thư mục chính thức

```text
VTM/
├── README.md                    # Hướng dẫn tổng hợp setup & chạy trên Desktop LAB 704E3
├── README_704E3.md              # Hướng dẫn chi tiết riêng cho Windows
├── README_LINUX.md              # Hướng dẫn chi tiết riêng cho Linux (Ubuntu + tmux)
├── config.yaml                  # Cấu hình chạy trên Windows (sửa đường dẫn tại đây)
├── config_linux.yaml            # Cấu hình chạy trên Linux (sửa đường dẫn tại đây)
├── configs/
│   ├── sequences_sfu_hw.yaml    # Danh sách 18 chuỗi SFU-HW-Objects-v1 (Class A–E)
│   └── vtm_variants.yaml        # 1 Anchor + 16 biến thể cờ chuẩn VTM-23.0
├── src/
│   ├── __init__.py
│   ├── vtm_runner.py            # Wrapper VTM-23.0, kiểm tra cờ qua --help & tái dùng .bin
│   ├── yuv_metrics.py           # Đọc YUV 4:2:0/4:0:0, BT.709/601 RGB, PSNR-Y
│   ├── ai_detectors.py          # Detectron2 Faster R-CNN, YOLOv8x, RT-DETR + pycocotools
│   └── bdrate_pchip.py          # Tính BD-Rate (PCHIP) tách bạch AI / LD / RA
├── run_benchmark.py             # Script chạy chính (CPU song song + GPU + Auto-Resume)
├── analyze_and_plot.py          # Xuất Excel 4 sheet (Bảng 2, 2b, 2c) + 3 PNG 300 dpi
├── setup_vtm23.ps1              # Tự clone & build VTM-23.0 Release x64 (Windows/MSVC)
├── setup_vtm23.sh               # Tự clone & build VTM-23.0 Release (Linux/g++)
├── run_linux_tmux.sh            # Thả chạy nền dài ngày qua tmux trên Linux
├── requirements.txt             # Thư viện Python
├── test_pipeline_synthetic.py   # Kiểm thử tự động toàn bộ luồng dữ liệu
└── .gitignore                   # Bỏ qua .yuv, .bin, VVCSoftware_VTM/, .venv/, *.pt, ...
```

---

## Phần A — Setup & chạy trên Desktop LAB `704E3` (Windows — PowerShell / VS Code Terminal)

### 1. Tắt Sleep & clone repository
1. Mở `Settings → System → Power & sleep` → đặt **Sleep = Never** (và tạm hoãn Windows Update).
2. Mở Terminal (PowerShell hoặc Terminal trong VS Code) và clone repo:
   ```powershell
   git clone https://github.com/youngan2810/VTM.git
   cd VTM
   ```

### 2. Clone & build `VTM-23.0` (`Release x64` với Visual Studio Desktop C++)
```powershell
.\setup_vtm23.ps1 -TargetDir "D:\VVCSoftware_VTM"
```
> **Mẹo:** Máy chủ `vcgit.hhi.fraunhofer.de` đôi lúc tải chậm. Có thể chép sẵn thư mục mã nguồn `VVCSoftware_VTM` (bỏ qua `build/` và `bin/` cũ) qua USB vào `D:\VVCSoftware_VTM` rồi chạy lại lệnh trên để script tự build thẳng.

### 3. Cài đặt môi trường Python & 3 mô hình AI đóng băng
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) Cài PyTorch CUDA phù hợp GPU máy lab (ví dụ CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2) Cài các thư viện còn lại
pip install -r requirements.txt

# 3) Cài Detectron2 cho Faster R-CNN ResNeXt-101-32x8d FPN (chuẩn MPEG-VCM)
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
```

### 4. Cập nhật cấu hình trong `config.yaml`
Sửa 4 đường dẫn và tham số máy lab trong `config.yaml`:
- `paths.vtm_dir`: đường dẫn tới `VVCSoftware_VTM` (ví dụ `D:/VVCSoftware_VTM`)
- `paths.yuv_dir`: thư mục chứa 18 file `.yuv` gốc của `SFU-HW-Objects-v1`
- `paths.ann_dir`: thư mục chứa nhãn (COCO JSON hoặc thư mục giải nén `Class_A..E/*.txt`)
- `paths.out_dir`: thư mục lưu kết quả (`ket_qua_chi_tiet.csv`, `.bin`, Excel, 3 PNG)
- `execution.workers`: số tiến trình nén song song (nên đặt `60–80%` số luồng CPU máy lab)
- `experiment.frames_mode`: số frame/chuỗi (khuyến nghị **`65`** = 2 GOP RA 32 + 1 I-frame để tách rõ `IntraPeriod=64 vs 32`, hoặc **`97`** theo cấu hình mặc định nếu thời gian cho phép)

### 5. Kiểm tra trước khi thả chạy chính thức
```powershell
# 1) Xem trước toàn bộ lệnh VTM-23.0 & số lượt chạy
python run_benchmark.py --dry-run --mode all

# 2) Kiểm tra binary VTM, cờ CLI, 18 video, nhãn, GPU & 3 model (phải báo READY TO RUN)
python run_benchmark.py --check-env

# 3) Chạy thử nhanh 1 chuỗi Class D (BQSquare, QP 32) để đo tốc độ thật của máy lab
python run_benchmark.py --smoke-test
```

### 6. Chạy chính thức (thứ tự khuyến nghị: `RA` → `LD` → `AI`)
```powershell
# Giai đoạn 1: Random Access (đủ cột RA Bảng 2 + trọn bộ Bảng 2b 3 model & Bảng 2c 6 QP)
python run_benchmark.py --mode RA --workers 8
python analyze_and_plot.py          # Xuất ngay báo cáo trung gian gửi thầy xem

# Giai đoạn 2: Low-Delay P (tốc độ thực tế ~0.58× thời gian của RA)
python run_benchmark.py --mode LD --workers 8

# Giai đoạn 3: All-Intra (đủ từng frame với --TemporalSubsampleRatio=1, ~1.77× thời gian của RA)
python run_benchmark.py --mode AI --workers 8

# Xuất lại trọn bộ báo cáo cuối (đủ AI / LD / RA)
python analyze_and_plot.py
```

> **Mẹo lấy kết quả sớm:** Nhờ cơ chế **Auto-Resume**, có thể chạy `--classes C,D,E` (11 chuỗi nhỏ, chỉ chiếm ~20% tổng khối lượng) trước để có sớm bảng số liệu gửi thầy, sau đó chạy lại bỏ cờ `--classes` để nối tiếp Class B và Class A vào **cùng 1 file CSV** mà không mất dữ liệu cũ!

---

## Phần B — Setup & chạy trên Desktop LAB `704E3` (Linux / Ubuntu + `tmux`)

### 1. Cài công cụ build, clone repo & build `VTM-23.0` (`Release`)
```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git tmux python3-venv python3-dev

git clone https://github.com/youngan2810/VTM.git
cd VTM
chmod +x setup_vtm23.sh run_linux_tmux.sh

bash setup_vtm23.sh "$HOME/VVCSoftware_VTM" VTM-23.0
```
> **Lưu ý nếu máy lab dùng `g++ 14/15` báo lỗi `-Werror`:** build lại bằng
> `cmake -S "$HOME/VVCSoftware_VTM" -B "$HOME/VVCSoftware_VTM/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-Wno-error"` rồi `cmake --build "$HOME/VVCSoftware_VTM/build" --parallel "$(nproc)"`.

### 2. Cài đặt môi trường Python & 3 mô hình AI đóng băng
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

# Kiểm tra phiên bản driver CUDA bằng `nvidia-smi` trước khi cài PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
```

### 3. Cập nhật `config_linux.yaml`
Sửa `vtm_dir`, `yuv_dir`, `ann_dir`, `out_dir`, `workers` và `frames_mode`.
- *Mẹo tăng tốc trên Linux:* nếu máy có RAM ≥ 32 GB, đặt `tmp_yuv_dir: "/dev/shm/vtm_tmp_yuv"` để ghi/đọc file tạm `rec.yuv` trên RAM-disk.

### 4. Kiểm tra & chạy nền bền vững qua `tmux`
```bash
source .venv/bin/activate
python3 run_benchmark.py --config config_linux.yaml --dry-run --mode all
python3 run_benchmark.py --config config_linux.yaml --check-env
python3 run_benchmark.py --config config_linux.yaml --smoke-test

# Thả chạy nền RA -> LD -> AI (tắt SSH / đóng laptop tiến trình vẫn chạy)
bash run_linux_tmux.sh RA 8
tmux attach -t vtm_vcm_RA      # Thoát không tắt tiến trình: Ctrl+B rồi bấm D
tail -f run_RA.log             # Xem log trực tiếp

# Sau khi xong RA -> xuất báo cáo gửi thầy xem trước:
python3 analyze_and_plot.py --config config_linux.yaml

# Chạy tiếp LD rồi AI:
bash run_linux_tmux.sh LD 8
bash run_linux_tmux.sh AI 8

# Xuất trọn bộ báo cáo cuối (đủ AI / LD / RA):
python3 analyze_and_plot.py --config config_linux.yaml
```

---

## Phần C — 8 hiệu chỉnh kỹ thuật đã kiểm chứng trực tiếp trên `VTM-23.0` thật

So với cờ ghi nháp ban đầu trong tài liệu đặc tả, bộ script này đã chạy thử thật trên `EncoderApp` / `DecoderApp` của `VTM-23.0` và xử lý triệt để 8 ràng buộc:

| # | Hạng mục | Vấn đề thực tế trên VTM-23.0 | Cách xử lý tự động trong repo |
| :---: | :--- | :--- | :--- |
| 1 | `--Threads=1` | Bản gốc đơn luồng, truyền `--Threads=1` bị lỗi | Tự động bỏ qua khi `--help` không hỗ trợ |
| 2 | Tắt DBF | Cờ thật là `--DeblockingFilterDisable=1` (không phải `--LoopFilterDisable=1`) | Đã cập nhật chuẩn trong `configs/vtm_variants.yaml` |
| 3 | Tắt ALF / SAO+ALF | Báo lỗi nếu `CCALF` vẫn bật khi `ALF=0` | Tự động kèm `--CCALF=0` |
| 4 | `mtt_depth_0` | Yêu cầu 6 giới hạn `MaxBT/TT` bằng `MinQT` (`8`) | Đã đặt đủ 6 cờ `MaxBT/TT*Slice=8` |
| 5 | `ctu_64` | Mặc định nội bộ `MaxBTNonISlice=128` kể cả khi không ghi trong `.cfg` | `_inspect_cfg_ctu_safety()` luôn kẹp `--MaxBTNonISlice=64` |
| 6 | `LD` mặc định | `encoder_lowdelay_P_vtm.cfg` tắt sẵn `MIP=0` và `LFNST=0` | Đánh dấu `N/A` cho `no_mip` và `no_lfnst` ở `LD` |
| 7 | `scaling_hvs` | `--ScalingList=1` chỉ là ma trận phẳng 16 | Tự dùng `--ScalingList=2 --ScalingListFile=.../sample_scaling_list_file.txt` (JCTVC-H1104) |
| 8 | `AI` mặc định | `encoder_intra_vtm.cfg` đặt `TemporalSubsampleRatio=8` (bỏ 7/8 frame) | Tự đặt `--TemporalSubsampleRatio=1` để đồng bộ từng khung với `RA`/`LD` |

---

## Phần D — An toàn vận hành, chế độ tách 2 pha CPU/GPU & sản phẩm đầu ra

- **Chế độ tách 2 pha (`--encode-only` → `--eval-only`) cho máy PC không có GPU NVIDIA:**
  - *Pha 1 (trên PC CPU-only, chỉ cần `numpy` + `pyyaml`):*
    ```bash
    bash run_linux_tmux.sh RA 10 config_linux.yaml --encode-only
    ```
    Nén song song bằng `EncoderAppStatic`, tính `bpp`/`Enc Time`/`PSNR-Y`, tự xóa `rec.yuv`, giữ lại `.bin` và ghi `encode_manifest.csv` (có Auto-Resume).
  - *Pha 2 (trên GPU Linux / Kaggle T4×2, không cần file `.yuv` gốc):*
    - Đóng gói đầu ra Pha 1 trên máy lab Ubuntu:
      ```bash
      bash pack_phase1_for_kaggle.sh
      ```
      Tạo file `/work/com6/vtm_phase1_bundle.tar.gz` (gồm `encode_manifest.csv`, `bitstreams/*.bin`, `SFU-HW-Objects-v1.zip`, `bin/DecoderApp`).
    - Mở **`kaggle_phase2_eval.ipynb`** trên Kaggle (bật GPU **T4 × 2** hoặc P100, Internet On), upload file `.tar.gz` vào **Add Input** và bấm **Run All**. Notebook tự động chia tải 2 GPU, giải mã bằng `DecoderApp`, chấm đủ 3 mô hình AI đóng băng, chạy `analyze_and_plot.py` và đóng gói `vtm_phase2_results.tar.gz` để tải về.
    - Hoặc chạy trực tiếp trên máy GPU Linux cục bộ:
      ```bash
      python3 run_benchmark.py --config config_linux.yaml --mode RA --eval-only
      ```
    Tự đọc `encode_manifest.csv`, gọi `DecoderAppStatic` giải mã từng `.bin`, chấm đủ 3 mô hình AI đóng băng trên GPU, ghi đúng 11 cột vào `ket_qua_chi_tiet.csv` rồi xóa ngay file tạm.
- **Auto-Resume:** Nếu mất điện / tắt máy giữa chừng, chỉ cần chạy lại **đúng câu lệnh cũ**. Script tự đọc `ket_qua_chi_tiet.csv` (hoặc `encode_manifest.csv`), bỏ qua toàn bộ lượt đã xong và chạy tiếp.
- **Tiết kiệm ổ cứng:** File tạm `rec.yuv` (và `*_in400.yuv` khi nén `4:0:0`) bị xóa ngay sau khi chấm xong PSNR & AI; chỉ giữ file bitstream `.bin` và `.csv`.
- **Tái sử dụng `.bin`:** Khi bổ sung thêm mô hình AI mới mà `.bin` đã có sẵn, script tự gọi `DecoderApp` giải mã lại (< 1 giây) thay vì nén lại bằng `EncoderApp`.
- **Các file kết quả xuất ra trong `out_dir`:**
  - `ket_qua_chi_tiet.csv` — Bảng 1 (đúng 11 cột chuẩn đặc tả, UTF-8 BOM mở thẳng bằng Excel)
  - `bang_tong_hop_bd_rate.xlsx` — 4 sheet: `Bang_2_Tong_Hop`, `Bang_2b_Doi_Chung_Model`, `Bang_2c_Theo_QP`, `Chi_Tiet_Theo_Che_Do`
  - `Bieu_do_1_Rate_Accuracy_PSNR.png` (300 dpi)
  - `Bieu_do_2_BDRate_vs_EncTime.png` (300 dpi)
  - `Bieu_do_3_QP_Knee_Point.png` (300 dpi)
  - `run_metadata.json` — Ghi commit hash `VTM-23.0`, CPU/GPU và phiên bản thư viện để tái lập

---

## Kiểm thử nhanh pipeline (không cần VTM/dataset)

```bash
python test_pipeline_synthetic.py
```
Kiểm tra tự động: đọc/ghi YUV & PSNR, đánh giá COCO/YOLO/SFU 6 cột, tính BD-Rate PCHIP, kiểm tra toàn bộ ràng buộc cờ `VTM-23.0`, và xuất thử Excel 4 sheet + 3 ảnh PNG 300 dpi.
