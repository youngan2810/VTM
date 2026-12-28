#!/usr/bin/env python3
"""Production runner for the VTM-23.0 VCM Component Ablation Benchmark.

Supports:
  --dry-run      Print full VTM-23.0 command lines and job counts (no VTM/YUV needed).
  --check-env    Verify VTM binary, git commit, CLI flags, YUV/labels, GPU, and 3 AI models.
  --smoke-test   Run a fast Class D single-QP test and report measured speed + ETA.
  --mode         Run RA, AI, LD, or all sequentially (with Auto-Resume & auto rec.yuv cleanup).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import yaml

# Ensure local imports work regardless of current working directory
BENCH_ROOT = Path(__file__).resolve().parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from src.ai_detectors import (
    check_detector_backends,
    create_detector,
    find_annotation_source,
    load_sfu_annotations,
)
from src.vtm_runner import (
    EncodeResult,
    build_encode_command,
    decode_existing_bitstream,
    find_vtm_binaries,
    get_vtm_git_info,
    probe_encoder_flags,
    resolve_variant_spec,
    run_encode_job,
)
from src.yuv_metrics import compute_psnr_y

# Exact 11 columns matching PDF Section 5.1 (Table 1) verbatim
CSV_COLUMNS: List[str] = [
    "Sequence",
    "Config",
    "Biến thể thành phần",
    "QP",
    "Bitrate (bpp)",
    "Enc Time (s)",
    "PSNR (dB)",
    "Model",
    "mAP",
    "AP_S (vật nhỏ)",
    "HOTA / IDSW",
]


def _setup_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _find_yuv_file(yuv_dir: Path, seq_meta: dict) -> Optional[Path]:
    if not yuv_dir.is_dir():
        return None
    for pat in seq_meta.get("filename_patterns", []):
        matches = sorted(yuv_dir.glob(pat))
        if matches:
            return matches[0]
        matches_rec = sorted(yuv_dir.rglob(pat))
        if matches_rec:
            return matches_rec[0]
    return None


def _resolve_num_frames(seq_meta: dict, frames_mode) -> int:
    total = int(seq_meta["total_frames"])
    if isinstance(frames_mode, str) and frames_mode.strip().lower() == "full":
        return total
    requested = int(frames_mode)
    return min(requested, total)


def _load_existing_state(
    csv_path: Path,
) -> Tuple[Set[Tuple[str, str, str, int, str]], Dict[Tuple[str, str, str, int], float]]:
    """Return `(completed_eval_keys, cached_enc_times)` from an existing ket_qua_chi_tiet.csv."""
    done: Set[Tuple[str, str, str, int, str]] = set()
    enc_times: Dict[Tuple[str, str, str, int], float] = {}
    if not csv_path.is_file():
        return done, enc_times
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                seq = str(row["Sequence"])
                mode = str(row["Config"])
                var_lbl = str(row["Biến thể thành phần"])
                qp = int(float(row["QP"]))
                model = str(row["Model"])
                done.add((seq, mode, var_lbl, qp, model))
                t_val = float(row["Enc Time (s)"])
                if t_val > 0:
                    enc_times[(seq, mode, var_lbl, qp)] = t_val
            except Exception:
                continue
    return done, enc_times


def _append_csv_rows(csv_path: Path, rows: Sequence[dict], lock: threading.Lock) -> None:
    with lock:
        exists = csv_path.is_file() and csv_path.stat().st_size > 0
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "a", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if not exists:
                writer.writeheader()
            for r in rows:
                writer.writerow(r)
            fh.flush()


def _resolve_device(requested: str) -> str:
    if requested.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                return requested
            print(f"[WARN] CUDA requested ('{requested}') but unavailable; falling back to CPU.")
            return "cpu"
        except Exception:
            return "cpu"
    return requested


def _select_models_for_mode(
    models_cfg: dict,
    mode: str,
    model_filter: Optional[Set[str]],
) -> List[Tuple[str, dict]]:
    selected = []
    for key, cfg in models_cfg.items():
        if not cfg.get("enabled", True):
            continue
        if model_filter and key not in model_filter and cfg["display_name"] not in model_filter:
            continue
        allowed_modes = [m.upper() for m in cfg.get("run_on_modes", ["RA", "AI", "LD"])]
        if mode.upper() in allowed_modes:
            selected.append((key, cfg))
    return selected


def _build_job_plan(
    cfg: dict,
    seq_cfg: dict,
    var_cfg: dict,
    modes: Sequence[str],
    class_filter: Optional[Set[str]],
    seq_filter: Optional[Set[str]],
    var_filter: Optional[Set[str]],
    qps: Sequence[int],
    model_filter: Optional[Set[str]],
    frames_override,
    encoder_bin: Path,
    supported_flags: Optional[Set[str]],
) -> List[dict]:
    paths = cfg["paths"]
    exp = cfg["experiment"]
    exc = cfg["execution"]

    vtm_dir = Path(paths["vtm_dir"])
    yuv_dir = Path(paths["yuv_dir"])
    out_dir = Path(paths["out_dir"])
    tmp_yuv_dir = Path(paths["tmp_yuv_dir"]) if paths.get("tmp_yuv_dir") else (out_dir / "tmp_yuv")
    bitstream_dir = out_dir / "bitstreams"
    log_dir = out_dir / "logs"

    chroma_mode = exp.get("chroma_mode", "chroma_400")
    chroma_qp_offset = int(exp.get("chroma_qp_offset", 6))
    qpa_subdiv = exp.get("qpa_max_cu_dqp_subdiv")
    ra_intra_period = int(exp.get("ra_intra_period", 32))
    threads = int(exc.get("threads_per_encoder", 1))
    frames_mode = frames_override if frames_override is not None else exp.get("frames_mode", 97)
    alias_map = var_cfg.get("flag_aliases", {})

    sequences = [
        s for s in seq_cfg["sequences"]
        if (not class_filter or s["class"].upper() in class_filter)
        and (not seq_filter or s["id"] in seq_filter or s["name"] in seq_filter)
    ]

    jobs: List[dict] = []
    for mode in modes:
        mode_u = mode.upper()
        if mode_u not in var_cfg["modes"]:
            raise ValueError(f"Unknown mode '{mode_u}'. Expected RA, AI, or LD.")
        mode_spec = var_cfg["modes"][mode_u]
        cfg_path = vtm_dir / mode_spec["cfg_file"]
        mode_models = _select_models_for_mode(cfg["models"], mode_u, model_filter)
        if not mode_models:
            continue

        for variant in var_cfg["variants"]:
            v_key = variant["key"]
            if var_filter and v_key not in var_filter:
                continue
            if mode_u not in [m.upper() for m in variant["modes"]]:
                continue

            v_flags, input_chroma, rec_chroma, needs_y400 = resolve_variant_spec(
                variant,
                chroma_mode=chroma_mode,
                chroma_qp_offset=chroma_qp_offset,
                qpa_max_cu_dqp_subdiv=qpa_subdiv,
                vtm_dir=vtm_dir,
            )

            for seq in sequences:
                seq_id = seq["id"]
                yuv_path = _find_yuv_file(yuv_dir, seq) or (yuv_dir / f"{seq_id}.yuv")
                num_frames = _resolve_num_frames(seq, frames_mode)

                for qp in qps:
                    stem = f"{seq_id}__{mode_u}__{v_key}__QP{qp}"
                    bin_path = bitstream_dir / mode_u / v_key / f"{stem}.bin"
                    rec_yuv_path = tmp_yuv_dir / f"{stem}_rec.yuv"
                    tmp_in400_path = (tmp_yuv_dir / f"{stem}_in400.yuv") if needs_y400 else None
                    log_path = log_dir / mode_u / v_key / f"{stem}.log"

                    cmd = build_encode_command(
                        encoder_bin=encoder_bin,
                        cfg_path=cfg_path,
                        input_yuv=tmp_in400_path if needs_y400 else yuv_path,
                        width=int(seq["width"]),
                        height=int(seq["height"]),
                        fps=int(seq["fps"]),
                        num_frames=num_frames,
                        qp=int(qp),
                        bit_depth=int(seq.get("bit_depth", 8)),
                        input_chroma=input_chroma,
                        mode_base_flags=mode_spec.get("base_flags", []),
                        variant_flags=v_flags,
                        bin_path=bin_path,
                        rec_yuv_path=rec_yuv_path,
                        threads=threads,
                        ra_intra_period=ra_intra_period if mode_u == "RA" else None,
                        supported_flags=supported_flags,
                        alias_map=alias_map,
                    )

                    jobs.append({
                        "seq": seq,
                        "seq_id": seq_id,
                        "mode": mode_u,
                        "variant": variant,
                        "variant_key": v_key,
                        "variant_label": variant["label"],
                        "qp": int(qp),
                        "num_frames": num_frames,
                        "yuv_path": yuv_path,
                        "tmp_in400_path": tmp_in400_path,
                        "needs_y400": needs_y400,
                        "bin_path": bin_path,
                        "rec_yuv_path": rec_yuv_path,
                        "log_path": log_path,
                        "rec_chroma": rec_chroma,
                        "command": cmd,
                        "models": mode_models,
                    })
    return jobs


def _save_run_metadata(out_dir: Path, cfg: dict, vtm_git: dict, encoder_bin: Optional[Path], modes: Sequence[str], num_jobs: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "run_metadata.json"
    gpu_name = "CPU"
    torch_ver = "N/A"
    try:
        import torch
        torch_ver = torch.__version__
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    meta = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "torch": torch_ver,
        "gpu": gpu_name,
        "vtm_git": vtm_git,
        "encoder_bin": str(encoder_bin) if encoder_bin else None,
        "modes": list(modes),
        "planned_encode_jobs": int(num_jobs),
        "experiment": cfg.get("experiment"),
        "execution": cfg.get("execution"),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _print_dry_run(jobs: List[dict], modes: Sequence[str], var_cfg: dict, out_dir: Path) -> None:
    print("=" * 80)
    print("DRY-RUN SUMMARY — VTM-23.0 VCM Component Ablation Benchmark")
    print("=" * 80)
    total_eval_rows = sum(len(j["models"]) for j in jobs)
    print(f"Modes selected      : {', '.join(modes)}")
    print(f"Total encode jobs   : {len(jobs)}")
    print(f"Total CSV eval rows : {total_eval_rows}")

    for m in modes:
        m_jobs = [j for j in jobs if j["mode"] == m]
        active_vars = sorted({j["variant_key"] for j in m_jobs})
        skipped_vars = [
            v["key"] for v in var_cfg["variants"]
            if m not in [x.upper() for x in v["modes"]]
        ]
        print(
            f"  - Mode {m}: {len(m_jobs)} encodes | {len(active_vars)} variants active"
            + (f" | N/A skipped: {', '.join(skipped_vars)}" if skipped_vars else "")
        )

    print("\nSample commands (1 per unique variant for the first sequence & first QP):")
    seen = set()
    for j in jobs:
        sig = (j["mode"], j["variant_key"])
        if sig in seen:
            continue
        seen.add(sig)
        print(f"  [{j['mode']} | {j['variant_key']}]")
        print(f"    {' '.join(j['command'])}")

    # Also save complete command manifest inside out_dir only if explicitly created later
    manifest_lines = [
        f"# Dry-run generated at {datetime.now().isoformat(timespec='seconds')}",
        f"# Total encode jobs: {len(jobs)}, total eval rows: {total_eval_rows}",
        "",
    ]
    for j in jobs:
        manifest_lines.append(" ".join(j["command"]))
    print("\n(Dry-run complete — no encoding executed and no files written.)")


def _run_check_env(
    cfg: dict,
    seq_cfg: dict,
    var_cfg: dict,
    modes: Sequence[str],
    class_filter: Optional[Set[str]],
    seq_filter: Optional[Set[str]] = None,
) -> int:
    print("=" * 80)
    print("ENVIRONMENT CHECK — VTM-23.0 VCM Benchmark (Phong 704E3)")
    print("=" * 80)
    ok_all = True

    paths = cfg["paths"]
    vtm_dir = Path(paths["vtm_dir"])
    yuv_dir = Path(paths["yuv_dir"])
    ann_dir = Path(paths["ann_dir"])
    ann_fmt = cfg.get("annotations", {}).get("format", "auto")

    enc, dec = find_vtm_binaries(vtm_dir, paths.get("encoder_bin"), paths.get("decoder_bin"))
    git_info = get_vtm_git_info(vtm_dir)
    print(f"[VTM] dir      : {vtm_dir}")
    print(f"[VTM] describe : {git_info['describe']} | commit: {git_info['commit']}")
    if enc:
        print(f"[OK ] Encoder  : {enc}")
        try:
            flags = probe_encoder_flags(enc)
            print(f"[OK ] Flag probe: {len(flags)} flags parsed from --help")
            # Validate all variant flags against binary
            chroma_mode = cfg["experiment"].get("chroma_mode", "chroma_400")
            chroma_off = int(cfg["experiment"].get("chroma_qp_offset", 6))
            qpa_subdiv = cfg["experiment"].get("qpa_max_cu_dqp_subdiv")
            alias_map = var_cfg.get("flag_aliases", {})
            from src.vtm_runner import resolve_variant_flags
            bad = []
            core_flags = ["--InputBitDepth=8", "--OutputBitDepth=8", "--InputChromaFormat=420", "--IntraPeriod=32"]
            if "threads" in {f.lower() for f in flags}:
                print("[INFO] Binary supports --Threads (will pass --Threads=1).")
            else:
                print("[INFO] Stock VTM-23.0 is natively single-threaded (omitting unsupported --Threads flag).")
            try:
                resolve_variant_flags(core_flags, flags, alias_map)
            except Exception as exc:
                bad.append(f"CORE: {exc}")
            for v in var_cfg["variants"]:
                vf, _, _, _ = resolve_variant_spec(v, chroma_mode, chroma_off, qpa_subdiv, vtm_dir=vtm_dir)
                try:
                    resolve_variant_flags(vf, flags, alias_map)
                except Exception as exc:
                    bad.append(f"{v['key']}: {exc}")
            if bad:
                ok_all = False
                for msg in bad:
                    print(f"[ERR] Variant flag check failed -> {msg}")
            else:
                print(f"[OK ] Core flags + all {len(var_cfg['variants'])} variant flag sets validated against EncoderApp --help")
        except Exception as exc:
            ok_all = False
            print(f"[ERR] Could not probe EncoderApp flags: {exc}")
    else:
        ok_all = False
        print(f"[ERR] EncoderApp binary NOT found under {vtm_dir / 'bin'}")

    if dec:
        print(f"[OK ] Decoder  : {dec}")
    else:
        print(f"[INFO] DecoderApp not found (optional when use_decoder_app=false)")

    # Check sequences & annotations
    seqs = [
        s for s in seq_cfg["sequences"]
        if (not class_filter or s["class"].upper() in class_filter)
        and (not seq_filter or s["id"] in seq_filter or s["name"] in seq_filter)
    ]
    frames_mode = cfg["experiment"].get("frames_mode", 97)
    missing_yuv, missing_ann, bad_size_yuv = [], [], []
    for s in seqs:
        yuv_p = _find_yuv_file(yuv_dir, s)
        if yuv_p is None:
            missing_yuv.append(s["id"])
        else:
            n_frames = _resolve_num_frames(s, frames_mode)
            bd = int(s.get("bit_depth", 8))
            itemsize = 1 if bd <= 8 else 2
            min_bytes = int(s["width"]) * int(s["height"]) * 3 // 2 * n_frames * itemsize
            actual_bytes = yuv_p.stat().st_size
            if actual_bytes < min_bytes:
                bad_size_yuv.append(
                    f"{s['id']} ({actual_bytes} B < expected {min_bytes} B for {n_frames}f {bd}-bit 4:2:0)"
                )
            elif bd == 8 and actual_bytes >= int(s["width"]) * int(s["height"]) * 3 // 2 * int(s["total_frames"]) * 2:
                print(
                    f"[WARN] {s['id']} size ({actual_bytes / (1 << 20):.1f} MB) looks like 10-bit YUV "
                    f"while bit_depth=8 in sequences_sfu_hw.yaml!"
                )
        try:
            find_annotation_source(ann_dir, s, ann_format=ann_fmt)
        except FileNotFoundError:
            missing_ann.append(s["id"])

    print(f"[DATA] YUV dir : {yuv_dir} ({len(seqs) - len(missing_yuv)}/{len(seqs)} found)")
    if missing_yuv:
        ok_all = False
        print(f"[ERR] Missing YUV files ({len(missing_yuv)}): {', '.join(missing_yuv)}")
    if bad_size_yuv:
        ok_all = False
        for msg in bad_size_yuv:
            print(f"[ERR] Truncated/mismatched YUV -> {msg}")
    print(f"[DATA] ANN dir : {ann_dir} ({len(seqs) - len(missing_ann)}/{len(seqs)} found)")
    if missing_ann:
        ok_all = False
        print(f"[ERR] Missing annotations ({len(missing_ann)}): {', '.join(missing_ann)}")

    # Check GPU & AI model backends
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        gpu_desc = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
        print(f"[GPU] PyTorch {torch.__version__} | CUDA={cuda_ok} | {gpu_desc}")
    except Exception as exc:
        ok_all = False
        print(f"[ERR] PyTorch import failed: {exc}")

    for m_key, (m_ok, m_msg) in check_detector_backends(cfg["models"]).items():
        tag = "OK " if m_ok else "ERR"
        if not m_ok:
            ok_all = False
        print(f"[{tag}] Model {m_key}: {m_msg}")

    print("=" * 80)
    print("CHECK RESULT:", "READY TO RUN" if ok_all else "MISSING ITEMS — fix [ERR] lines above")
    return 0 if ok_all else 1


def _format_duration(seconds: float) -> str:
    if seconds < 0 or not (seconds < 1e9):
        return "N/A"
    return str(timedelta(seconds=int(round(seconds))))


def _execute_jobs(
    jobs: List[dict],
    cfg: dict,
    csv_path: Path,
    decoder_bin: Optional[Path],
    overwrite: bool,
    is_smoke_test: bool,
) -> int:
    out_dir = Path(cfg["paths"]["out_dir"])
    ann_dir = Path(cfg["paths"]["ann_dir"])
    ann_fmt = cfg.get("annotations", {}).get("format", "auto")
    bt709_min_h = int(cfg.get("annotations", {}).get("bt709_min_height", 720))
    use_decoder_app = bool(cfg["experiment"].get("use_decoder_app", False))
    delete_rec_yuv = bool(cfg["execution"].get("delete_rec_yuv", True))
    keep_bitstreams = bool(cfg["execution"].get("keep_bitstreams", True))
    workers = max(1, int(cfg["execution"].get("workers", 8)))
    device = _resolve_device(str(cfg["execution"].get("device", "cuda")))

    if overwrite and csv_path.is_file():
        csv_path.unlink()
    existing, cached_enc_times = _load_existing_state(csv_path)

    # Filter out jobs whose (seq, mode, variant, qp, all_models) are already recorded
    pending_jobs: List[dict] = []
    for j in jobs:
        missing_models = [
            (mk, mc) for mk, mc in j["models"]
            if (j["seq_id"], j["mode"], j["variant_label"], j["qp"], mc["display_name"]) not in existing
        ]
        if missing_models:
            j_copy = dict(j)
            j_copy["models"] = missing_models
            pending_jobs.append(j_copy)

    print(
        f"[PLAN] Total jobs: {len(jobs)} | Already completed: {len(jobs) - len(pending_jobs)} | "
        f"Pending: {len(pending_jobs)} | Workers: {workers} | Device: {device}"
    )
    if not pending_jobs:
        print("[DONE] All requested jobs are already recorded in", csv_path)
        return 0

    # Verify all required input files exist before starting multi-day run
    missing_inputs = sorted({str(j["yuv_path"]) for j in pending_jobs if not Path(j["yuv_path"]).is_file()})
    if missing_inputs:
        print(f"[ERR] Missing {len(missing_inputs)} required YUV file(s), first 5:")
        for p in missing_inputs[:5]:
            print(f"  - {p}")
        return 1

    # Load frozen AI detectors ONCE on GPU consumer thread
    needed_model_keys: Dict[str, dict] = {}
    for j in pending_jobs:
        for mk, mc in j["models"]:
            needed_model_keys[mk] = mc

    print(f"[LOAD] Initializing {len(needed_model_keys)} frozen detector(s) on {device}...")
    detectors = {}
    for mk, mc in needed_model_keys.items():
        print(f"  -> {mc['display_name']} ({mc['backend']})")
        detectors[mk] = create_detector(mk, mc, device=device)

    # Cache COCO annotations per (seq_id, num_frames)
    coco_cache: Dict[Tuple[str, int], object] = {}
    for j in pending_jobs:
        ckey = (j["seq_id"], j["num_frames"])
        if ckey not in coco_cache:
            coco_cache[ckey] = load_sfu_annotations(ann_dir, j["seq"], j["num_frames"], ann_format=ann_fmt)

    csv_lock = threading.Lock()
    max_inflight = max(2, workers * 2)
    disk_slots = threading.Semaphore(max_inflight)
    result_queue: "queue.Queue[Optional[Tuple[dict, Optional[EncodeResult], Optional[Exception]]]]" = queue.Queue(
        maxsize=max_inflight
    )
    errors: List[str] = []
    start_time = time.perf_counter()
    completed_count = 0
    total_pending = len(pending_jobs)
    encode_times: List[float] = []

    def _consumer_loop() -> None:
        nonlocal completed_count
        while True:
            item = result_queue.get()
            if item is None:
                result_queue.task_done()
                break
            job, enc_res, enc_err = item
            try:
                if enc_err is not None or enc_res is None:
                    msg = f"ENCODE_ERR {job['seq_id']} | {job['mode']} | {job['variant_key']} | QP={job['qp']}: {enc_err}"
                    errors.append(msg)
                    print(f"[ERR] {msg}", flush=True)
                    completed_count += 1
                    continue

                encode_times.append(enc_res.enc_time_sec)
                seq = job["seq"]
                psnr_y = compute_psnr_y(
                    orig_yuv_path=job["yuv_path"],
                    rec_yuv_path=enc_res.rec_yuv_path,
                    width=int(seq["width"]),
                    height=int(seq["height"]),
                    num_frames=int(job["num_frames"]),
                    orig_chroma=int(seq.get("chroma_format", 420)),
                    rec_chroma=int(enc_res.rec_chroma_format),
                    bit_depth=int(seq.get("bit_depth", 8)),
                )

                coco_gt = coco_cache[(job["seq_id"], job["num_frames"])]
                rows_to_write = []
                for mk, mc in job["models"]:
                    det = detectors[mk]
                    scores = det.evaluate_yuv_video(
                        rec_yuv_path=enc_res.rec_yuv_path,
                        width=int(seq["width"]),
                        height=int(seq["height"]),
                        num_frames=int(job["num_frames"]),
                        chroma_format=int(enc_res.rec_chroma_format),
                        bit_depth=int(seq.get("bit_depth", 8)),
                        coco_gt=coco_gt,
                        bt709_min_height=bt709_min_h,
                    )
                    map_str = f"{scores['mAP']:.5f}" if math.isfinite(scores["mAP"]) else "N/A"
                    aps_str = f"{scores['AP_S']:.5f}" if math.isfinite(scores["AP_S"]) else "N/A"
                    rows_to_write.append({
                        "Sequence": job["seq_id"],
                        "Config": job["mode"],
                        "Biến thể thành phần": job["variant_label"],
                        "QP": job["qp"],
                        "Bitrate (bpp)": f"{enc_res.bpp:.6f}",
                        "Enc Time (s)": f"{enc_res.enc_time_sec:.3f}",
                        "PSNR (dB)": f"{psnr_y:.4f}",
                        "Model": mc["display_name"],
                        "mAP": map_str,
                        "AP_S (vật nhỏ)": aps_str,
                        "HOTA / IDSW": "N/A",
                    })

                _append_csv_rows(csv_path, rows_to_write, csv_lock)
                completed_count += 1
                elapsed = time.perf_counter() - start_time
                avg_per_job = elapsed / max(1, completed_count)
                eta = avg_per_job * (total_pending - completed_count)
                print(
                    f"[{completed_count:>4}/{total_pending}] "
                    f"{job['mode']} | {job['variant_key']:<14} | {job['seq_id']:<26} | QP={job['qp']} | "
                    f"bpp={enc_res.bpp:.4f} | PSNR={psnr_y:.2f} | "
                    f"enc={enc_res.enc_time_sec:.1f}s | ETA={_format_duration(eta)}",
                    flush=True,
                )
            except Exception as eval_exc:
                msg = f"EVAL_ERR {job['seq_id']} | {job['mode']} | {job['variant_key']} | QP={job['qp']}: {eval_exc}"
                errors.append(msg)
                print(f"[ERR] {msg}", flush=True)
                completed_count += 1
            finally:
                # Immediately delete temporary reconstructed YUV to protect lab disk space
                if delete_rec_yuv and enc_res is not None and enc_res.rec_yuv_path.exists():
                    try:
                        enc_res.rec_yuv_path.unlink()
                    except OSError:
                        pass
                if not keep_bitstreams and enc_res is not None and enc_res.bin_path.exists():
                    try:
                        enc_res.bin_path.unlink()
                    except OSError:
                        pass
                disk_slots.release()
                result_queue.task_done()

    consumer = threading.Thread(target=_consumer_loop, daemon=True)
    consumer.start()

    def _run_one_encode(job: dict) -> Tuple[dict, Optional[EncodeResult], Optional[Exception]]:
        disk_slots.acquire()
        try:
            enc_key = (job["seq_id"], job["mode"], job["variant_label"], job["qp"])
            bin_path: Path = job["bin_path"]
            bit_depth = int(job["seq"].get("bit_depth", 8))

            # Fast-path: reuse already-encoded .bin via DecoderApp if only additional AI models are missing
            if (
                not overwrite
                and bin_path.is_file()
                and bin_path.stat().st_size > 0
                and decoder_bin is not None
                and decoder_bin.is_file()
                and enc_key in cached_enc_times
            ):
                res = decode_existing_bitstream(
                    sequence_id=job["seq_id"],
                    mode=job["mode"],
                    variant_key=job["variant_key"],
                    qp=job["qp"],
                    width=int(job["seq"]["width"]),
                    height=int(job["seq"]["height"]),
                    num_frames=int(job["num_frames"]),
                    rec_chroma_format=int(job["rec_chroma"]),
                    bin_path=bin_path,
                    rec_yuv_path=job["rec_yuv_path"],
                    decoder_bin=decoder_bin,
                    cached_enc_time_sec=cached_enc_times[enc_key],
                    bit_depth=bit_depth,
                )
                return job, res, None

            res = run_encode_job(
                sequence_id=job["seq_id"],
                mode=job["mode"],
                variant_key=job["variant_key"],
                qp=job["qp"],
                width=int(job["seq"]["width"]),
                height=int(job["seq"]["height"]),
                num_frames=int(job["num_frames"]),
                rec_chroma_format=int(job["rec_chroma"]),
                command=job["command"],
                bin_path=bin_path,
                rec_yuv_path=job["rec_yuv_path"],
                bit_depth=bit_depth,
                source_420_yuv=job["yuv_path"],
                tmp_in400_yuv=job["tmp_in400_path"],
                needs_y400_input=bool(job["needs_y400"]),
                decoder_bin=decoder_bin,
                use_decoder_app=use_decoder_app,
                log_path=job["log_path"],
            )
            return job, res, None
        except Exception as exc:
            return job, None, exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one_encode, j) for j in pending_jobs]
        for fut in as_completed(futures):
            result_queue.put(fut.result())

    result_queue.put(None)
    result_queue.join()
    consumer.join()

    total_elapsed = time.perf_counter() - start_time
    print("=" * 80)
    print(f"RUN FINISHED in {_format_duration(total_elapsed)} | Errors: {len(errors)} | CSV: {csv_path}")
    if is_smoke_test and encode_times:
        mean_enc = sum(encode_times) / len(encode_times)
        print(
            f"[SMOKE-TEST] Mean Class D encode time: {mean_enc:.2f}s/job "
            f"(note: 1080p/2K sequences are typically 15-40x slower than Class D 416x240)."
        )
    if errors:
        err_log = out_dir / "errors.log"
        err_log.write_text("\n".join(errors) + "\n", encoding="utf-8")
        print(f"Detailed errors saved to: {err_log}")
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VTM-23.0 VCM Component Ablation Benchmark Runner")
    parser.add_argument("--config", type=str, default=str(BENCH_ROOT / "config.yaml"))
    parser.add_argument("--mode", type=str, default="RA", choices=["RA", "AI", "LD", "all"],
                        help="Coding mode to run (default: RA). Recommended order: RA -> AI -> LD.")
    parser.add_argument("--classes", type=str, default=None, help="Comma-separated CTC classes, e.g. D or B,C,D")
    parser.add_argument("--sequences", type=str, default=None, help="Comma-separated sequence IDs or names")
    parser.add_argument("--variants", type=str, default=None, help="Comma-separated variant keys, e.g. anchor,no_sao_alf")
    parser.add_argument("--qps", type=str, default=None, help="Comma-separated QP list, e.g. 22,27,32,37,42,47")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model keys or display names")
    parser.add_argument("--workers", type=int, default=None, help="Override parallel CPU EncoderApp workers")
    parser.add_argument("--frames", type=str, default=None, help="Override frame count (integer or 'full')")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and counts without running VTM")
    parser.add_argument("--check-env", action="store_true", help="Validate VTM binary, flags, dataset, GPU & models")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast Class D QP=32 smoke test")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing CSV and restart from scratch")
    return parser.parse_args()


def main() -> int:
    _setup_utf8_stdout()
    args = parse_args()

    cfg = _load_yaml(Path(args.config))
    seq_cfg = _load_yaml(BENCH_ROOT / "configs" / "sequences_sfu_hw.yaml")
    var_cfg = _load_yaml(BENCH_ROOT / "configs" / "vtm_variants.yaml")

    if args.workers is not None:
        cfg["execution"]["workers"] = int(args.workers)

    modes = ["RA", "AI", "LD"] if args.mode == "all" else [args.mode.upper()]
    class_filter = {c.strip().upper() for c in args.classes.split(",") if c.strip()} if args.classes else None
    seq_filter = {s.strip() for s in args.sequences.split(",") if s.strip()} if args.sequences else None
    var_filter = {v.strip() for v in args.variants.split(",") if v.strip()} if args.variants else None
    model_filter = {m.strip() for m in args.models.split(",") if m.strip()} if args.models else None
    qps = [int(q.strip()) for q in args.qps.split(",") if q.strip()] if args.qps else [int(q) for q in cfg["experiment"]["qps"]]

    if class_filter is None and cfg["experiment"].get("classes"):
        class_filter = {str(c).upper() for c in cfg["experiment"]["classes"]}

    if args.smoke_test:
        class_filter = {"D"}
        seq_filter = {"BQSquare_416x240_60"}
        var_filter = {"anchor", "no_sao_alf"}
        qps = [32]
        if args.frames is None:
            args.frames = "17"

    if args.check_env:
        return _run_check_env(cfg, seq_cfg, var_cfg, modes, class_filter, seq_filter=seq_filter)

    vtm_dir = Path(cfg["paths"]["vtm_dir"])
    enc_bin, dec_bin = find_vtm_binaries(vtm_dir, cfg["paths"].get("encoder_bin"), cfg["paths"].get("decoder_bin"))
    supported_flags: Optional[Set[str]] = None

    if args.dry_run:
        is_posix_cfg = str(cfg["paths"]["vtm_dir"]).startswith("/") or os.name != "nt"
        default_enc_name = "EncoderAppStatic" if is_posix_cfg else "EncoderApp.exe"
        display_enc = enc_bin if enc_bin else (vtm_dir / "bin" / default_enc_name)
        if enc_bin:
            try:
                supported_flags = probe_encoder_flags(enc_bin)
            except Exception:
                supported_flags = None
        jobs = _build_job_plan(
            cfg, seq_cfg, var_cfg, modes, class_filter, seq_filter, var_filter,
            qps, model_filter, args.frames, display_enc, supported_flags,
        )
        _print_dry_run(jobs, modes, var_cfg, Path(cfg["paths"]["out_dir"]))
        return 0

    if enc_bin is None:
        print(
            f"[ERR] EncoderApp binary not found under {vtm_dir / 'bin'}. "
            f"Run setup_vtm23.ps1 (Windows) or setup_vtm23.sh (Linux) first."
        )
        return 1

    supported_flags = probe_encoder_flags(enc_bin)
    jobs = _build_job_plan(
        cfg, seq_cfg, var_cfg, modes, class_filter, seq_filter, var_filter,
        qps, model_filter, args.frames, enc_bin, supported_flags,
    )
    out_dir = Path(cfg["paths"]["out_dir"])
    csv_path = out_dir / "ket_qua_chi_tiet.csv"
    vtm_git = get_vtm_git_info(vtm_dir)
    _save_run_metadata(out_dir, cfg, vtm_git, enc_bin, modes, len(jobs))

    return _execute_jobs(
        jobs=jobs,
        cfg=cfg,
        csv_path=csv_path,
        decoder_bin=dec_bin,
        overwrite=args.overwrite,
        is_smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    raise SystemExit(main())
