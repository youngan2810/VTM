# Hướng dẫn cài đặt & chạy thực nghiệm VTM-23.0 cho VCM trên Linux (Ubuntu)

Toàn bộ mã nguồn Python (`src/`, `run_benchmark.py`, `analyze_and_plot.py`, `configs/`) **dùng chung 100% giữa Windows và Linux**. Bản Linux chỉ dùng thêm `setup_vtm23.sh`, `config_linux.yaml` và `run_linux_tmux.sh` (giữ phiên chạy bền vững khi đóng SSH).

---

## 1. Cài công cụ build & clone/build `VTM-23.0` (`Release`)
```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git tmux python3-venv python3-dev

cd vtm_vcm_benchmark
chmod +x setup_vtm23.sh run_linux_tmux.sh

# Clone & build dung tag VTM-23.0 (Release) -> tao bin/EncoderAppStatic & bin/DecoderAppStatic
bash setup_vtm23.sh "$HOME/VVCSoftware_VTM" VTM-23.0
```
Mã commit chuẩn của `VTM-23.0` được lưu tự động tại `$HOME/VVCSoftware_VTM/vtm_version_info.txt`.

---

## 2. Cài đặt môi trường Python & 3 mô hình AI đóng băng
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

# 1) Cai PyTorch CUDA phu hop voi driver GPU tren may (kiem tra bang `nvidia-smi`)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2) Cai cac thu vien con lai
pip install -r requirements.txt

# 3) Cai Detectron2 cho Faster R-CNN ResNeXt-101-32x8d FPN (tren Linux cai rat muot)
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
```

---

## 3. Sửa đường dẫn trong `config_linux.yaml`
Cập nhật 4 dòng trong `config_linux.yaml`:
- `vtm_dir`: đường dẫn tới `VVCSoftware_VTM` (ví dụ `/home/user/VVCSoftware_VTM`)
- `yuv_dir`: thư mục chứa 18 chuỗi `.yuv` của `SFU-HW-Objects-v1`
- `ann_dir`: thư mục chứa nhãn (hỗ trợ cả COCO JSON và thư mục lồng `Class_A..E/*.txt`)
- `out_dir`: thư mục xuất kết quả (`ket_qua_chi_tiet.csv`, `.bin`, Excel, 3 PNG 300 dpi)
- *(Mẹo Linux: nếu máy có RAM >= 32 GB, có thể đặt `tmp_yuv_dir: "/dev/shm/vtm_tmp_yuv"` để ghi/đọc `rec.yuv` trên RAM-disk siêu nhanh và tự xóa ngay sau mỗi video.)*

---

## 4. Kiểm tra môi trường & chạy thử
```bash
source .venv/bin/activate

# 1. Xem truoc toan bo lenh VTM-23.0 & so luot chay
python3 run_benchmark.py --config config_linux.yaml --dry-run --mode all

# 2. Kiem tra EncoderAppStatic, commit, co CLI, 18 chuoi, nhan, GPU & 3 model
python3 run_benchmark.py --config config_linux.yaml --check-env

# 3. Smoke test 1 chuoi Class D (BQSquare, QP 32)
python3 run_benchmark.py --config config_linux.yaml --smoke-test
```

---

## 5. Thả chạy nền dài ngày qua `tmux` (không tắt khi đóng SSH)
Khuyến nghị chạy tuần tự **`RA` → `LD` → `AI`**:
```bash
# Giai doan 1: Random Access (co du cot RA + Bang 2b + Bang 2c)
bash run_linux_tmux.sh RA 8

# Theo doi tien do bat cu luc nao:
tmux attach -t vtm_vcm_RA      # Thoat ra ma KHONG tat tien trinh: Ctrl+B roi bam D
tail -f run_RA.log             # Hoac xem log truc tiep
nvidia-smi                     # Kiem tra GPU

# Xong RA -> xuat ngay Excel + 3 bieu do gui thay xem truoc:
python3 analyze_and_plot.py --config config_linux.yaml

# Giai doan 2 & 3: Low-Delay P (~0.58x RA) va All-Intra (--TemporalSubsampleRatio=1, ~1.77x RA)
bash run_linux_tmux.sh LD 8
bash run_linux_tmux.sh AI 8

# Xuat tron bo bao cao cuoi (du AI / LD / RA)
python3 analyze_and_plot.py --config config_linux.yaml
```

**Auto-Resume:** Nếu máy tắt điện hoặc bị khởi động lại, chỉ cần chạy lại đúng `bash run_linux_tmux.sh RA 8` — script tự bỏ qua toàn bộ các lượt đã ghi trong `ket_qua_chi_tiet.csv` và chạy tiếp ngay từ chỗ dở.
