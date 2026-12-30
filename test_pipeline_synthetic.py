#!/usr/bin/env python3
"""Automated unit + integration test suite for the VTM-23.0 VCM benchmark pipeline."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from PIL import Image
import yaml

BENCH_ROOT = Path(__file__).resolve().parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from analyze_and_plot import run_analysis
from run_benchmark import CSV_COLUMNS
from src.ai_detectors import evaluate_coco_detections, find_annotation_source, load_sfu_annotations
from src.bdrate_pchip import compute_bdrate_pchip, compute_mode_summary
from src.vtm_runner import build_encode_command, compute_bpp, resolve_variant_flags, resolve_variant_spec
from src.yuv_metrics import (
    compute_psnr_y,
    extract_y_plane_yuv400,
    iter_yuv_frames,
    write_yuv_frames,
    yuv_frame_to_rgb,
)


def _setup_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def test_yuv_and_psnr() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        w, h, n = 64, 48, 3
        orig_frames = []
        noisy_420 = []
        noisy_400 = []
        for k in range(n):
            y = np.full((h, w), 100 + k * 10, dtype=np.uint8)
            u = np.full((h // 2, w // 2), 128, dtype=np.uint8)
            v = np.full((h // 2, w // 2), 128, dtype=np.uint8)
            orig_frames.append((y, u, v))
            y_noisy = np.clip(y.astype(np.int16) + 10, 0, 255).astype(np.uint8)
            noisy_420.append((y_noisy, u, v))
            noisy_400.append((y_noisy, None, None))

        p_orig = tmp_p / "orig.yuv"
        p_420 = tmp_p / "rec420.yuv"
        p_400 = tmp_p / "rec400.yuv"
        write_yuv_frames(p_orig, orig_frames, chroma_format=420)
        write_yuv_frames(p_420, noisy_420, chroma_format=420)
        write_yuv_frames(p_400, noisy_400, chroma_format=400)

        expected_psnr = 10.0 * math.log10((255.0 ** 2) / 100.0)
        psnr_same = compute_psnr_y(p_orig, p_orig, w, h, n, 420, 420)
        psnr_420 = compute_psnr_y(p_orig, p_420, w, h, n, 420, 420)
        psnr_400 = compute_psnr_y(p_orig, p_400, w, h, n, 420, 400)

        assert psnr_same >= 99.9, f"Expected >=99.9 dB for identical YUV, got {psnr_same}"
        assert abs(psnr_420 - expected_psnr) < 1e-3, f"Expected {expected_psnr:.4f}, got {psnr_420:.4f}"
        assert abs(psnr_400 - expected_psnr) < 1e-3, f"Expected {expected_psnr:.4f}, got {psnr_400:.4f}"

        y, u, v = next(iter_yuv_frames(p_orig, w, h, n, 420))
        rgb420 = yuv_frame_to_rgb(y, u, v, chroma_format=420)
        y0, u0, v0 = next(iter_yuv_frames(p_400, w, h, n, 400))
        rgb400 = yuv_frame_to_rgb(y0, u0, v0, chroma_format=400)
        assert rgb420.shape == (h, w, 3) and rgb420.dtype == np.uint8
        assert rgb400.shape == (h, w, 3) and rgb400.dtype == np.uint8

        # Verify streaming 4:2:0 -> 4:0:0 Y-plane extraction is bit-exact
        p_ext = tmp_p / "extracted_400.yuv"
        extract_y_plane_yuv400(p_orig, p_ext, w, h, n, bit_depth=8)
        assert p_ext.stat().st_size == w * h * n
        assert compute_psnr_y(p_orig, p_ext, w, h, n, 420, 400) >= 99.9
    print("[PASS] test_yuv_and_psnr")


def test_coco_and_yolo_eval() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        seq_meta = {"id": "TestSeq_416x240_30", "name": "TestSeq", "width": 416, "height": 240}

        # 1) COCO JSON annotation with 1 small box (20x20=400 < 32^2) and 1 medium box (60x60=3600)
        coco_data = {
            "images": [
                {"id": 100, "width": 416, "height": 240, "file_name": "00000.png"},
                {"id": 101, "width": 416, "height": 240, "file_name": "00001.png"},
            ],
            "annotations": [
                {"id": 1, "image_id": 100, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
                {"id": 2, "image_id": 101, "category_id": 3, "bbox": [100, 50, 60, 60], "area": 3600, "iscrowd": 0},
            ],
        }
        (tmp_p / f"{seq_meta['id']}.json").write_text(json.dumps(coco_data), encoding="utf-8")
        gt_coco = load_sfu_annotations(tmp_p, seq_meta, num_frames=2, ann_format="coco_json")

        perfect_preds = [
            {"image_id": 0, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.99},
            {"image_id": 1, "category_id": 3, "bbox": [100, 50, 60, 60], "score": 0.95},
        ]
        res_perf = evaluate_coco_detections(gt_coco, perfect_preds)
        assert abs(res_perf["mAP"] - 1.0) < 1e-4, f"Expected mAP=1.0, got {res_perf}"
        assert abs(res_perf["AP_S"] - 1.0) < 1e-4, f"Expected AP_S=1.0, got {res_perf}"

        degraded_preds = [
            {"image_id": 0, "category_id": 1, "bbox": [18, 18, 20, 20], "score": 0.90},
            {"image_id": 1, "category_id": 3, "bbox": [110, 58, 60, 60], "score": 0.85},
        ]
        res_deg = evaluate_coco_detections(gt_coco, degraded_preds)
        assert 0.0 <= res_deg["mAP"] < 1.0, f"Expected degraded mAP < 1.0, got {res_deg}"

        # 2) YOLO .txt annotation directory
        yolo_dir = tmp_p / "yolo_labels" / seq_meta["id"]
        yolo_dir.mkdir(parents=True)
        # class 0 (person -> cat 1), normalized box matching [10,10,20,20] on 416x240
        (yolo_dir / "00000.txt").write_text(f"0 {20/416:.6f} {20/240:.6f} {20/416:.6f} {20/240:.6f}\n", encoding="utf-8")
        (yolo_dir / "00001.txt").write_text(f"2 {130/416:.6f} {80/240:.6f} {60/416:.6f} {60/240:.6f}\n", encoding="utf-8")
        gt_yolo = load_sfu_annotations(tmp_p / "yolo_labels", seq_meta, num_frames=2, ann_format="yolo_txt")
        res_yolo = evaluate_coco_detections(gt_yolo, perfect_preds)
        assert abs(res_yolo["mAP"] - 1.0) < 1e-4, f"Expected YOLO mAP=1.0, got {res_yolo}"
        assert abs(res_yolo["AP_S"] - 1.0) < 1e-4, f"Expected YOLO AP_S=1.0, got {res_yolo}"

        # 3) Nested official SFU-HW-Objects-v1 layout (Class_C/RaceHorses vs Class_D/RaceHorsesLow) + 6-col SFU txt
        sfu_root = tmp_p / "sfu_nested"
        rc_dir = sfu_root / "Class_C" / "RaceHorses"
        rd_dir = sfu_root / "Class_D" / "RaceHorsesLow"
        rc_dir.mkdir(parents=True)
        rd_dir.mkdir(parents=True)
        # 6-column format: cls obj_id cx cy w h
        (rc_dir / "frame_00001.txt").write_text("0 1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (rd_dir / "frame_00001.txt").write_text(f"0 7 {20/416:.6f} {20/240:.6f} {20/416:.6f} {20/240:.6f}\n", encoding="utf-8")
        (rd_dir / "frame_00002.txt").write_text(f"2 9 {130/416:.6f} {80/240:.6f} {60/416:.6f} {60/240:.6f}\n", encoding="utf-8")

        seq_c = {"id": "RaceHorses_832x480_30", "name": "RaceHorsesC", "aliases": ["RaceHorses", "RaceHorsesC"], "class": "C", "width": 832, "height": 480}
        seq_d = {"id": "RaceHorses_416x240_30", "name": "RaceHorsesD", "aliases": ["RaceHorsesLow", "RaceHorses", "RaceHorsesD"], "class": "D", "width": 416, "height": 240}
        kind_c, path_c = find_annotation_source(sfu_root, seq_c, ann_format="auto")
        kind_d, path_d = find_annotation_source(sfu_root, seq_d, ann_format="auto")
        assert kind_c == "yolo_txt" and path_c == rc_dir, f"Wrong Class C match: {path_c}"
        assert kind_d == "yolo_txt" and path_d == rd_dir, f"Wrong Class D match: {path_d}"

        gt_sfu6 = load_sfu_annotations(sfu_root, seq_d, num_frames=2, ann_format="auto")
        res_sfu6 = evaluate_coco_detections(gt_sfu6, perfect_preds)
        assert abs(res_sfu6["mAP"] - 1.0) < 1e-4, f"Expected 6-col SFU mAP=1.0, got {res_sfu6}"
        assert abs(res_sfu6["AP_S"] - 1.0) < 1e-4, f"Expected 6-col SFU AP_S=1.0, got {res_sfu6}"

        # 4) Verify AP_S is NaN (not 0.0) when sequence has NO small objects (<32^2)
        no_small_dir = tmp_p / "no_small"
        no_small_dir.mkdir()
        no_small_json = {
            "images": [{"id": 0, "width": 416, "height": 240, "file_name": "00000.png"}],
            "categories": [{"id": 0, "name": "person"}],
            "annotations": [
                {"id": 1, "image_id": 0, "category_id": 0, "bbox": [50, 50, 80, 80], "area": 6400, "iscrowd": 0},
            ],
        }
        (no_small_dir / f"{seq_meta['id']}.json").write_text(json.dumps(no_small_json), encoding="utf-8")
        # Also verifies automatic 0-based COCO category_id=0 ("person") -> COCO-91 category_id=1 remap
        gt_nosmall = load_sfu_annotations(no_small_dir, seq_meta, num_frames=1, ann_format="coco_json")
        res_nosmall = evaluate_coco_detections(
            gt_nosmall,
            [{"image_id": 0, "category_id": 1, "bbox": [50, 50, 80, 80], "score": 0.99}],
        )
        assert abs(res_nosmall["mAP"] - 1.0) < 1e-4, f"0->1 COCO remap failed: {res_nosmall}"
        assert math.isnan(res_nosmall["AP_S"]), f"Expected NaN AP_S when no small objects, got {res_nosmall['AP_S']}"
    print("[PASS] test_coco_and_yolo_eval")


def test_bdrate_and_vtm_runner() -> None:
    rates_a = [0.05, 0.12, 0.25, 0.50, 0.90, 1.50]
    metrics = [0.35, 0.45, 0.53, 0.60, 0.65, 0.68]

    bdr_minus10 = compute_bdrate_pchip(rates_a, metrics, [r * 0.9 for r in rates_a], metrics)
    bdr_plus10 = compute_bdrate_pchip(rates_a, metrics, [r * 1.1 for r in rates_a], metrics)
    assert abs(bdr_minus10 - (-10.0)) < 1e-4, f"Expected -10.0%, got {bdr_minus10}"
    assert abs(bdr_plus10 - 10.0) < 1e-4, f"Expected +10.0%, got {bdr_plus10}"

    # Verify slightly non-monotonic high-rate detector dip is handled cleanly via Pareto frontier
    noisy_metrics = [0.35, 0.45, 0.53, 0.60, 0.65, 0.648]
    bdr_noisy = compute_bdrate_pchip(rates_a, noisy_metrics, [r * 0.9 for r in rates_a], noisy_metrics)
    assert abs(bdr_noisy - (-10.0)) < 1e-4, f"Expected -10.0% on noisy curve, got {bdr_noisy}"

    # Verify strict mode isolation raises ValueError
    mixed = pd.DataFrame([
        {"Config": "RA", "Sequence": "S1", "Model": "M", "Biến thể thành phần": "A", "QP": 32, "Bitrate (bpp)": 0.2, "Enc Time (s)": 10, "PSNR (dB)": 35, "mAP": 0.5, "AP_S (vật nhỏ)": 0.3},
        {"Config": "AI", "Sequence": "S1", "Model": "M", "Biến thể thành phần": "A", "QP": 32, "Bitrate (bpp)": 0.5, "Enc Time (s)": 4, "PSNR (dB)": 36, "mAP": 0.52, "AP_S (vật nhỏ)": 0.31},
    ])
    raised = False
    try:
        compute_mode_summary(mixed, "A", "M", ["A"])
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when mixing AI and RA modes!"

    # Verify VTM command override dedup & alias mapping
    cmd = build_encode_command(
        encoder_bin="EncoderApp.exe",
        cfg_path="cfg/encoder_randomaccess_vtm.cfg",
        input_yuv="test.yuv",
        width=416, height=240, fps=60, num_frames=97, qp=32,
        bit_depth=8, input_chroma=420,
        mode_base_flags=["--IntraPeriod=32"],
        variant_flags=["--IntraPeriod=64"],
        bin_path="out.bin", rec_yuv_path="rec.yuv",
        threads=1,
        ra_intra_period=32,
    )
    ip_flags = [t for t in cmd if t.lower().startswith("--intraperiod=")]
    assert ip_flags == ["--IntraPeriod=64"], f"Expected single overridden IntraPeriod=64, got {ip_flags}"
    assert "--Threads=1" in cmd
    assert "--OutputBitDepth=8" in cmd
    assert abs(compute_bpp(1200, 400, 240, 10) - (1200 * 8 / (400 * 240 * 10))) < 1e-12

    # Verify CTUSize=64 auto-clamps MaxBTNonISlice=64 even when omitted from .cfg
    with tempfile.TemporaryDirectory() as tmp:
        mock_cfg = Path(tmp) / "encoder_randomaccess_vtm.cfg"
        mock_cfg.write_text("CTUSize : 128\nMaxBTLumaISlice : 32\n", encoding="utf-8")
        cmd_ctu = build_encode_command(
            encoder_bin="EncoderApp.exe",
            cfg_path=mock_cfg,
            input_yuv="test.yuv",
            width=416, height=240, fps=60, num_frames=97, qp=32,
            bit_depth=8, input_chroma=420,
            mode_base_flags=["--IntraPeriod=32"],
            variant_flags=["--CTUSize=64"],
            bin_path="out.bin", rec_yuv_path="rec.yuv",
            threads=1,
            supported_flags={"CTUSize", "MaxBTNonISlice", "IntraPeriod"},
        )
        assert "--CTUSize=64" in cmd_ctu
        assert "--MaxBTNonISlice=64" in cmd_ctu, f"Expected --MaxBTNonISlice=64 clamp in {cmd_ctu}"
        assert not any(t.startswith("--Threads") for t in cmd_ctu), f"Unexpected --Threads in {cmd_ctu}"

        # Verify scaling_hvs resolves to --ScalingList=2 --ScalingListFile=<file> when present
        mock_sl = Path(tmp) / "cfg" / "scaling_list" / "sample_scaling_list_file.txt"
        mock_sl.parent.mkdir(parents=True)
        mock_sl.write_text("# dummy\n", encoding="utf-8")
        vf_sl, _, _, _ = resolve_variant_spec(
            {"key": "scaling_hvs", "scaling_list_file": "cfg/scaling_list/sample_scaling_list_file.txt", "flags": ["--ScalingList=1"]},
            vtm_dir=tmp,
        )
        assert vf_sl == ["--ScalingList=2", f"--ScalingListFile={mock_sl}"], f"ScalingList resolve failed: {vf_sl}"

    # Verify YAML invariants matching real VTM-23.0 constraints
    var_cfg = yaml.safe_load((BENCH_ROOT / "configs" / "vtm_variants.yaml").read_text(encoding="utf-8"))
    by_key = {v["key"]: v for v in var_cfg["variants"]}
    assert "--CCALF=0" in by_key["no_alf"]["flags"]
    assert "--CCALF=0" in by_key["no_sao_alf"]["flags"]
    assert "--DeblockingFilterDisable=1" in by_key["no_dbf"]["flags"]
    assert by_key["no_lfnst"]["modes"] == ["AI", "RA"]
    assert by_key["no_mip"]["modes"] == ["AI", "RA"]
    assert "--TemporalSubsampleRatio=1" in var_cfg["modes"]["AI"]["base_flags"]
    for req in (
        "--MaxBTLumaISlice=8", "--MaxTTLumaISlice=8",
        "--MaxBTChromaISlice=8", "--MaxTTChromaISlice=8",
        "--MaxBTNonISlice=8", "--MaxTTNonISlice=8",
    ):
        assert req in by_key["mtt_depth_0"]["flags"], f"Missing {req} in mtt_depth_0"

    # Verify chroma_400 + qpa_max_cu_dqp_subdiv variant specs
    vf_c, in_c, rec_c, needs_400 = resolve_variant_spec({"key": "chroma_drop", "chroma_mode_dependent": True}, chroma_mode="chroma_400")
    assert vf_c == ["--ChromaFormatIDC=400", "--DualITree=0"] and in_c == 400 and rec_c == 400 and needs_400 is True
    vf_q, _, _, _ = resolve_variant_spec({"key": "qpa_on", "flags": ["--PerceptQPA=1"]}, qpa_max_cu_dqp_subdiv=4)
    assert "--PerceptQPA=1" in vf_q and "--MaxCuDQPSubdiv=4" in vf_q

    resolved = resolve_variant_flags(["--LMCSEnable=0"], {"LMCS", "SAO"}, {"LMCSEnable": ["LMCS"]})
    assert resolved == ["--LMCS=0"], f"Alias resolution failed: {resolved}"
    print("[PASS] test_bdrate_and_vtm_runner")


def test_full_analysis_and_plots() -> None:
    var_cfg = yaml.safe_load((BENCH_ROOT / "configs" / "vtm_variants.yaml").read_text(encoding="utf-8"))
    variants = var_cfg["variants"]
    qps = [22, 27, 32, 37, 42, 47]
    seqs = [
        ("BQSquare_416x240_60", 1.0),
        ("BQMall_832x480_60", 2.2),
        ("FourPeople_1280x720_60", 3.5),
        ("BasketballDrive_1920x1080_50", 6.0),
    ]
    rng = np.random.default_rng(42)

    # Synthetic realistic rate/accuracy effects for visual verification
    effects = {
        "anchor":         (1.00,  0.000,  0.000,  0.00, 1.00),
        "no_dbf":         (1.03, -0.006, -0.005, -0.35, 0.96),
        "no_sao":         (0.99,  0.002,  0.003, -0.10, 0.97),
        "no_alf":         (0.97,  0.004,  0.004, -0.22, 0.92),
        "no_sao_alf":     (0.95,  0.006,  0.007, -0.30, 0.89),
        "no_lmcs":        (1.04, -0.004, -0.003, -0.28, 0.94),
        "no_mts":         (1.02, -0.001, -0.001, -0.12, 0.84),
        "no_lfnst":       (1.01, -0.001,  0.000, -0.09, 0.91),
        "scaling_hvs":    (0.96, -0.008, -0.010, -0.65, 1.01),
        "chroma_drop":    (0.92, -0.003, -0.002, -0.05, 0.93),
        "no_mip":         (1.01,  0.000,  0.000, -0.07, 0.95),
        "no_affine":      (1.05, -0.002, -0.002, -0.25, 0.72),
        "intraperiod_64": (0.98,  0.000, -0.001,  0.05, 0.98),
        "mtt_depth_1":    (1.03,  0.001, -0.001, -0.15, 0.56),
        "mtt_depth_0":    (1.11, -0.010, -0.014, -0.78, 0.34),
        "ctu_64":         (1.04, -0.002,  0.001, -0.20, 0.68),
        "qpa_on":         (0.99, -0.014, -0.018, -0.55, 1.02),
    }

    rows = []
    mode_scale = {"RA": (1.0, 1.0), "LD": (1.28, 1.15), "AI": (3.1, 0.35)}
    for mode, (r_mode, t_mode) in mode_scale.items():
        models = ["Faster R-CNN", "YOLOv8x", "RT-DETR"] if mode == "RA" else ["Faster R-CNN"]
        for v in variants:
            if mode not in v["modes"]:
                continue
            r_mul, dm_base, daps_base, dpsnr_base, t_mul = effects[v["key"]]
            for seq_id, seq_t in seqs:
                for qp in qps:
                    base_bpp = 1.65 * r_mode * np.exp(-0.145 * (qp - 22))
                    base_psnr = 41.5 - 0.36 * (qp - 22)
                    # Smooth logistic-like mAP curve with knee around QP 37-42
                    base_map = 0.61 - 0.003 * (qp - 22) - 0.24 / (1.0 + np.exp(-0.34 * (qp - 40.5)))
                    base_aps = max(0.05, base_map * 0.58 - 0.03)
                    base_enc = (18.0 * seq_t * t_mode) * (1.25 - 0.014 * (qp - 22))

                    for mname in models:
                        m_bias = {"Faster R-CNN": 0.0, "YOLOv8x": 0.03, "RT-DETR": 0.045}[mname]
                        m_sens = {"Faster R-CNN": 1.0, "YOLOv8x": 0.88, "RT-DETR": 1.10}[mname]
                        # Slightly amplify high-QP sensitivity for QPA/MTT=0
                        qp_factor = 1.0 + (0.04 * max(0, qp - 32)) if v["key"] in ("qpa_on", "mtt_depth_0", "scaling_hvs") else 1.0
                        noise = float(rng.normal(0.0, 0.0012))

                        # Simulate realistic Class E sequence with NO small objects (AP_S = "N/A")
                        aps_val = (
                            "N/A"
                            if seq_id == "FourPeople_1280x720_60"
                            else f"{np.clip(base_aps + m_bias * 0.6 + daps_base * m_sens * qp_factor + noise, 0.02, 0.95):.5f}"
                        )
                        rows.append({
                            "Sequence": seq_id,
                            "Config": mode,
                            "Biến thể thành phần": v["label"],
                            "QP": qp,
                            "Bitrate (bpp)": f"{max(0.005, base_bpp * r_mul):.6f}",
                            "Enc Time (s)": f"{max(0.5, base_enc * t_mul):.3f}",
                            "PSNR (dB)": f"{base_psnr + dpsnr_base:.4f}",
                            "Model": mname,
                            "mAP": f"{np.clip(base_map + m_bias + dm_base * m_sens * qp_factor + noise, 0.05, 0.99):.5f}",
                            "AP_S (vật nhỏ)": aps_val,
                            "HOTA / IDSW": "N/A",
                        })

    art_dir = BENCH_ROOT / "test_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    csv_path = art_dir / "ket_qua_chi_tiet.csv"
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    outputs = run_analysis(csv_path=csv_path, config_path=BENCH_ROOT / "config.yaml", out_dir=art_dir)

    wb = openpyxl.load_workbook(outputs["excel"])
    expected_sheets = ["Bang_2_Tong_Hop", "Bang_2b_Doi_Chung_Model", "Bang_2c_Theo_QP", "Chi_Tiet_Theo_Che_Do"]
    assert wb.sheetnames == expected_sheets, f"Unexpected sheets: {wb.sheetnames}"

    # Verify exact verbatim column headers from PDF Section 5
    ws2 = wb["Bang_2_Tong_Hop"]
    hdr2 = [ws2.cell(1, c).value for c in range(1, ws2.max_column + 1)]
    assert hdr2 == [
        "Thành phần thay đổi", "BD-Rate AI (%)", "BD-Rate LD (%)", "BD-Rate RA (%)",
        "ΔPSNR (dB)", "ΔAP_S (vật nhỏ)", "Thời gian nén (% vs. Anchor)", "Kết luận tác động lên VCM",
    ], f"Bang 2 header mismatch: {hdr2}"

    ws2b = wb["Bang_2b_Doi_Chung_Model"]
    hdr2b = [ws2b.cell(1, c).value for c in range(1, ws2b.max_column + 1)]
    assert hdr2b == [
        "Thành phần thay đổi", "BD-Rate Faster R-CNN (%)", "BD-Rate YOLOv8x (%)",
        "BD-Rate RT-DETR (%)", "Mức độ nhất quán giữa các model",
    ], f"Bang 2b header mismatch: {hdr2b}"

    ws2c = wb["Bang_2c_Theo_QP"]
    hdr2c = [ws2c.cell(1, c).value for c in range(1, ws2c.max_column + 1)]
    assert hdr2c == [
        "Thành phần thay đổi", "QP 22", "QP 27", "QP 32", "QP 37", "QP 42", "QP 47",
        "Nhận xét ngưỡng gãy / vùng nhạy QP",
    ], f"Bang 2c header mismatch: {hdr2c}"

    # Regression: FourPeople (AP_S="N/A") must NOT poison Bang 2 ΔAP_S or Bang 2c cells to nan/N/A
    for r_idx in range(2, ws2.max_row + 1):
        daps_cell = str(ws2.cell(r_idx, 6).value)
        assert daps_cell not in ("N/A", "nan", "None", ""), f"ΔAP_S poisoned at row {r_idx}: {daps_cell}"
    for r_idx in range(2, ws2c.max_row + 1):
        for c_idx in range(2, 8):
            val = str(ws2c.cell(r_idx, c_idx).value).lower()
            assert "nan" not in val, f"Bang 2c contains nan at ({r_idx},{c_idx}): {val}"

    # Verify PNG existence & DPI >= 300
    for key in ("fig1", "fig2", "fig3"):
        p = outputs[key]
        assert p.is_file() and p.stat().st_size > 20_000, f"Chart missing or tiny: {p}"
        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert dpi[0] >= 299 and dpi[1] >= 299, f"Expected >=300 dpi for {p}, got {dpi}"

    # Verify Table-2b scoping (aux models only on the 5 in_table_2b variants) leaves ZERO N/A cells
    t2b_labels = {v["label"] for v in variants if v.get("in_table_2b", False)}
    df_scoped = df[(df["Model"] == "Faster R-CNN") | (df["Biến thể thành phần"].isin(t2b_labels))].copy()
    scoped_csv = art_dir / "ket_qua_chi_tiet_scoped.csv"
    df_scoped.to_csv(scoped_csv, index=False, encoding="utf-8-sig")
    scoped_out_dir = art_dir / "scoped_check"
    scoped_outputs = run_analysis(csv_path=scoped_csv, config_path=BENCH_ROOT / "config.yaml", out_dir=scoped_out_dir)
    wb_s = openpyxl.load_workbook(scoped_outputs["excel"])
    ws2_s = wb_s["Bang_2_Tong_Hop"]
    ws2b_s = wb_s["Bang_2b_Doi_Chung_Model"]
    assert ws2_s.max_row == len(variants) + 1, f"Expected {len(variants)} rows in Bang 2, got {ws2_s.max_row - 1}"
    assert ws2b_s.max_row == len(t2b_labels) + 1, f"Expected {len(t2b_labels)} rows in Bang 2b, got {ws2b_s.max_row - 1}"
    for r_idx in range(2, ws2b_s.max_row + 1):
        for c_idx in range(2, 5):
            val = str(ws2b_s.cell(r_idx, c_idx).value)
            assert val not in ("N/A", "nan", "None", ""), f"Bang 2b missing cell at ({r_idx},{c_idx}): {val}"
    print(f"[PASS] test_full_analysis_and_plots ({len(rows)} rows + scoped Table-2b check -> Excel 4 sheets + 3 PNG 300 dpi)")


def test_two_phase_encode_eval_only() -> None:
    """Verify --encode-only manifest generation, Auto-Resume skip, and --eval-only decoding without raw .yuv."""
    import run_benchmark as rb
    from unittest import mock

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        out_dir = tmp_p / "out"
        yuv_dir = tmp_p / "yuv"
        ann_dir = tmp_p / "ann"
        yuv_dir.mkdir()
        (ann_dir / "BQSquare_416x240_60").mkdir(parents=True)

        w, h, n = 64, 48, 2
        frames = [
            (np.full((h, w), 120, dtype=np.uint8), np.full((h // 2, w // 2), 128, dtype=np.uint8), np.full((h // 2, w // 2), 128, dtype=np.uint8))
            for _ in range(n)
        ]
        orig_yuv = yuv_dir / "BQSquare_416x240_60.yuv"
        write_yuv_frames(orig_yuv, frames, chroma_format=420)
        (ann_dir / "BQSquare_416x240_60" / "00000.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        bin_file = out_dir / "bitstreams" / "RA" / "anchor" / "BQSquare_416x240_60__RA__anchor__QP32.bin"
        rec_file = out_dir / "tmp_yuv" / "BQSquare_416x240_60__RA__anchor__QP32_rec.yuv"
        bin_file.parent.mkdir(parents=True, exist_ok=True)
        rec_file.parent.mkdir(parents=True, exist_ok=True)

        cfg = {
            "paths": {"vtm_dir": str(tmp_p), "yuv_dir": str(yuv_dir), "ann_dir": str(ann_dir), "out_dir": str(out_dir), "tmp_yuv_dir": None},
            "experiment": {"use_decoder_app": False, "qps": [32]},
            "execution": {"workers": 1, "delete_rec_yuv": True, "keep_bitstreams": True, "device": "cpu"},
            "annotations": {"format": "auto", "bt709_min_height": 720},
            "models": {"faster_rcnn_x101": {"enabled": True, "display_name": "Faster R-CNN", "backend": "detectron2", "run_on_modes": ["RA"]}},
        }
        seq = {"id": "BQSquare_416x240_60", "name": "BQSquare", "class": "D", "width": w, "height": h, "fps": 60, "total_frames": 2, "bit_depth": 8, "chroma_format": 420}
        job = {
            "seq": seq, "seq_id": seq["id"], "mode": "RA", "variant_key": "anchor",
            "variant_label": "VTM-23.0 mặc định (Anchor)", "qp": 32, "num_frames": n,
            "yuv_path": orig_yuv, "tmp_in400_path": None, "needs_y400": False,
            "bin_path": bin_file, "rec_yuv_path": rec_file, "log_path": out_dir / "logs" / "a.log",
            "rec_chroma": 420, "command": ["echo"], "models": [("faster_rcnn_x101", cfg["models"]["faster_rcnn_x101"])],
        }
        manifest_path = out_dir / "encode_manifest.csv"
        csv_path = out_dir / "ket_qua_chi_tiet.csv"

        def fake_encode(**kwargs):
            kwargs["bin_path"].write_bytes(b"FAKEBIN1234")
            write_yuv_frames(kwargs["rec_yuv_path"], frames, chroma_format=420)
            from src.vtm_runner import EncodeResult
            return EncodeResult(
                sequence_id=kwargs["sequence_id"], mode=kwargs["mode"], variant_key=kwargs["variant_key"],
                qp=kwargs["qp"], bin_path=kwargs["bin_path"], rec_yuv_path=kwargs["rec_yuv_path"],
                rec_chroma_format=420, bin_bytes=11, bpp=compute_bpp(11, w, h, n),
                enc_time_sec=1.25, vtm_reported_time_sec=1.2, command=["echo"],
            )

        with mock.patch.object(rb, "run_encode_job", side_effect=fake_encode) as m_enc:
            assert rb._execute_encode_only([job], cfg, manifest_path, None, overwrite=True, is_smoke_test=False) == 0
            assert m_enc.call_count == 1
            assert not rec_file.exists(), "rec.yuv should be deleted immediately in --encode-only"
            assert manifest_path.is_file()
            # Auto-Resume must skip already-encoded job
            assert rb._execute_encode_only([job], cfg, manifest_path, None, overwrite=False, is_smoke_test=False) == 0
            assert m_enc.call_count == 1

        # Remove raw .yuv completely to prove --eval-only never needs raw .yuv
        orig_yuv.unlink()

        class FakeDet:
            def evaluate_yuv_video(self, **kwargs):
                assert Path(kwargs["rec_yuv_path"]).is_file()
                return {"mAP": 0.55, "AP_S": 0.33}

        def fake_decode(**kwargs):
            write_yuv_frames(kwargs["rec_yuv_path"], frames, chroma_format=420)

        fake_dec_bin = tmp_p / "DecoderAppStatic"
        fake_dec_bin.write_bytes(b"")
        with mock.patch.object(rb, "decode_existing_bitstream", side_effect=fake_decode), \
             mock.patch("src.ai_detectors.create_detector", return_value=FakeDet()), \
             mock.patch("src.ai_detectors.load_sfu_annotations", return_value=object()):
            rc = rb._execute_eval_only(
                cfg=cfg, seq_cfg={"sequences": [seq]}, modes=["RA"], class_filter={"D"},
                seq_filter=None, var_filter=None, qps=[32], model_filter=None,
                manifest_path=manifest_path, csv_path=csv_path, decoder_bin=fake_dec_bin, overwrite=True,
            )
            assert rc == 0
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        assert list(df.columns) == CSV_COLUMNS and len(df) == 1
        assert abs(float(df.iloc[0]["mAP"]) - 0.55) < 1e-5
        assert float(df.iloc[0]["PSNR (dB)"]) >= 99.0
        assert not (out_dir / "tmp_yuv" / "BQSquare_416x240_60__RA__anchor__QP32_eval_rec.yuv").exists()
    print("[PASS] test_two_phase_encode_eval_only")


def test_table2b_scoping_sharding_and_rgb_batching() -> None:
    """Verify only_table_2b scoping, balanced 2-GPU shard split, 1x RGB decode, and batch parity."""
    import run_benchmark as rb
    from src.ai_detectors import BaseFrozenDetector, decode_yuv_to_rgb_frames
    from unittest import mock

    var_cfg = yaml.safe_load((BENCH_ROOT / "configs" / "vtm_variants.yaml").read_text(encoding="utf-8"))
    t2b_keys = rb._get_table_2b_keys(var_cfg)
    assert t2b_keys == {"anchor", "no_sao_alf", "scaling_hvs", "chroma_drop", "mtt_depth_1"}, t2b_keys

    models_cfg = {
        "faster_rcnn_x101": {"enabled": True, "display_name": "Faster R-CNN", "run_on_modes": ["RA", "AI", "LD"]},
        "yolov8x": {"enabled": True, "display_name": "YOLOv8x", "run_on_modes": ["RA"], "only_table_2b": True},
        "rtdetr": {"enabled": True, "display_name": "RT-DETR", "run_on_modes": ["RA"], "only_table_2b": True},
    }
    sel_anchor = [k for k, _ in rb._select_models_for_mode(models_cfg, "RA", None, "anchor", t2b_keys)]
    sel_nodbf = [k for k, _ in rb._select_models_for_mode(models_cfg, "RA", None, "no_dbf", t2b_keys)]
    assert sel_anchor == ["faster_rcnn_x101", "yolov8x", "rtdetr"], sel_anchor
    assert sel_nodbf == ["faster_rcnn_x101"], sel_nodbf

    # Verify balanced 2-shard eval split across 4 bitstreams (2 seqs x 2 variants)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        out_dir = tmp_p / "out"
        ann_dir = tmp_p / "ann"
        out_dir.mkdir()
        ann_dir.mkdir()
        w, h, n = 64, 48, 5
        frames = [
            (np.full((h, w), 100 + k * 5, dtype=np.uint8), np.full((h // 2, w // 2), 128, dtype=np.uint8), np.full((h // 2, w // 2), 128, dtype=np.uint8))
            for k in range(n)
        ]
        manifest_path = out_dir / "encode_manifest.csv"
        seqs = [
            {"id": "SeqSmall_64x48_30", "name": "SeqSmall", "class": "D", "width": w, "height": h, "fps": 30, "total_frames": n, "bit_depth": 8, "chroma_format": 420},
            {"id": "SeqBig_64x48_60", "name": "SeqBig", "class": "E", "width": w, "height": h, "fps": 60, "total_frames": n, "bit_depth": 8, "chroma_format": 420},
        ]
        rows_m = []
        for s in seqs:
            for v_key, v_lbl in [("anchor", "VTM-23.0 mặc định (Anchor)"), ("no_dbf", "Tắt DBF (--DeblockingFilterDisable=1)")]:
                bp = out_dir / "bitstreams" / "RA" / v_key / f"{s['id']}__RA__{v_key}__QP32.bin"
                bp.parent.mkdir(parents=True, exist_ok=True)
                bp.write_bytes(b"BIN123")
                rows_m.append({
                    "Sequence": s["id"], "Config": "RA", "Biến thể thành phần": v_lbl,
                    "variant_key": v_key, "QP": 32, "num_frames": n, "rec_chroma": 420,
                    "bin_relpath": bp.relative_to(out_dir).as_posix(), "bin_bytes": 6,
                    "Bitrate (bpp)": "0.010000", "Enc Time (s)": "1.000", "PSNR (dB)": "40.0000",
                })
        pd.DataFrame(rows_m).to_csv(manifest_path, index=False, encoding="utf-8-sig")

        cfg = {
            "paths": {"vtm_dir": str(tmp_p), "yuv_dir": str(tmp_p), "ann_dir": str(ann_dir), "out_dir": str(out_dir), "tmp_yuv_dir": None},
            "experiment": {"use_decoder_app": False, "qps": [32]},
            "execution": {"workers": 1, "delete_rec_yuv": True, "keep_bitstreams": True, "device": "cpu"},
            "annotations": {"format": "auto", "bt709_min_height": 720},
            "models": models_cfg,
        }

        class MockBatchDet(BaseFrozenDetector):
            def __init__(self, display_name: str, batch_size: int = 2):
                super().__init__(display_name=display_name, device="cpu", batch_size=batch_size, use_fp16=False)
                self.batch_sizes_seen = []

            def predict_frame(self, rgb_uint8, image_id):
                return [{"image_id": image_id, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.99}]

            def predict_batch(self, rgb_frames, image_ids):
                self.batch_sizes_seen.append(len(rgb_frames))
                return super().predict_batch(rgb_frames, image_ids)

        # Verify decode_yuv_to_rgb_frames + evaluate_rgb_frames parity
        test_yuv = tmp_p / "batch_test.yuv"
        write_yuv_frames(test_yuv, frames, chroma_format=420)
        rgb_list = decode_yuv_to_rgb_frames(test_yuv, w, h, n, chroma_format=420, bit_depth=8)
        assert len(rgb_list) == n and rgb_list[0].shape == (h, w, 3)

        import json as _json
        gt_path = tmp_p / "gt.json"
        gt_path.write_text(_json.dumps({
            "images": [{"id": i, "width": w, "height": h, "file_name": f"{i:05d}.png"} for i in range(n)],
            "annotations": [{"id": i + 1, "image_id": i, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0} for i in range(n)],
            "categories": [{"id": 1, "name": "person"}],
        }), encoding="utf-8")
        from src.ai_detectors import _load_from_coco_json
        coco_gt = _load_from_coco_json(gt_path, seqs[0], n)
        det_b = MockBatchDet("Test", batch_size=2)
        sc_rgb = det_b.evaluate_rgb_frames(rgb_list, coco_gt)
        sc_yuv = det_b.evaluate_yuv_video(test_yuv, w, h, n, 420, 8, coco_gt)
        assert abs(sc_rgb["mAP"] - 1.0) < 1e-4 and abs(sc_yuv["mAP"] - 1.0) < 1e-4
        assert det_b.batch_sizes_seen == [2, 2, 1, 2, 2, 1], det_b.batch_sizes_seen

        # Run shard 0 and shard 1 and confirm exact 2 + 2 disjoint coverage + 1x RGB decode
        def fake_decode(**kwargs):
            write_yuv_frames(kwargs["rec_yuv_path"], frames, chroma_format=420)

        fake_dec_bin = tmp_p / "DecoderApp"
        fake_dec_bin.write_bytes(b"")
        shard_csvs = [out_dir / "s0.csv", out_dir / "s1.csv"]
        decode_rgb_calls = []
        orig_decode_rgb = decode_yuv_to_rgb_frames

        def spy_decode_rgb(*args, **kwargs):
            decode_rgb_calls.append(1)
            return orig_decode_rgb(*args, **kwargs)

        with mock.patch.object(rb, "decode_existing_bitstream", side_effect=fake_decode), \
             mock.patch("src.ai_detectors.create_detector", side_effect=lambda mk, mc, device="cpu": MockBatchDet(mc["display_name"], 2)), \
             mock.patch("src.ai_detectors.load_sfu_annotations", return_value=coco_gt), \
             mock.patch("src.ai_detectors.decode_yuv_to_rgb_frames", side_effect=spy_decode_rgb):
            for sidx, scsv in enumerate(shard_csvs):
                rc = rb._execute_eval_only(
                    cfg=cfg, seq_cfg={"sequences": seqs}, modes=["RA"], class_filter=None,
                    seq_filter=None, var_filter=None, qps=[32], model_filter=None,
                    manifest_path=manifest_path, csv_path=scsv, decoder_bin=fake_dec_bin,
                    overwrite=True, var_cfg=var_cfg, shard_index=sidx, num_shards=2,
                )
                assert rc == 0

        df0 = pd.read_csv(shard_csvs[0], encoding="utf-8-sig")
        df1 = pd.read_csv(shard_csvs[1], encoding="utf-8-sig")
        assert len(df0) == 4 and len(df1) == 4, (len(df0), len(df1))
        # Each anchor bitstream (2 total) should trigger decode_yuv_to_rgb_frames exactly ONCE
        assert len(decode_rgb_calls) == 2, f"Expected 2 RGB decodes, got {len(decode_rgb_calls)}"
        keys0 = set(zip(df0["Sequence"], df0["Biến thể thành phần"], df0["Model"]))
        keys1 = set(zip(df1["Sequence"], df1["Biến thể thành phần"], df1["Model"]))
        assert keys0.isdisjoint(keys1), "Shards overlapped!"
        assert len(keys0 | keys1) == 8, "Missing shard rows!"
    print("[PASS] test_table2b_scoping_sharding_and_rgb_batching")


def main() -> int:
    _setup_utf8_stdout()
    test_yuv_and_psnr()
    test_coco_and_yolo_eval()
    test_bdrate_and_vtm_runner()
    test_full_analysis_and_plots()
    test_two_phase_encode_eval_only()
    test_table2b_scoping_sharding_and_rgb_batching()
    print("\nALL SYNTHETIC PIPELINE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
