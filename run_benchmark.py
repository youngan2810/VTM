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

# Intermediate manifest for two-phase split runs (--encode-only on CPU -> --eval-only on GPU)
MANIFEST_COLUMNS: List[str] = [
    "Sequence",
    "Config",
    "Biến thể thành phần",
    "variant_key",
    "QP",
    "num_frames",
    "rec_chroma",
    "bin_relpath",
    "bin_bytes",
    "Bitrate (bpp)",
    "Enc Time (s)",
    "PSNR (dB)",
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


DEFAULT_TABLE_2B_KEYS: Set[str] = {
    "anchor",
    "no_sao_alf",
    "scaling_hvs",
    "chroma_drop",
    "mtt_depth_1",
}


def _get_table_2b_keys(var_cfg: Optional[dict]) -> Set[str]:
    if not var_cfg:
        return set(DEFAULT_TABLE_2B_KEYS)
    keys = {str(v["key"]) for v in var_cfg.get("variants", []) if v.get("in_table_2b", False)}
    return keys if keys else set(DEFAULT_TABLE_2B_KEYS)


def _select_models_for_mode(
    models_cfg: dict,
    mode: str,
    model_filter: Optional[Set[str]],
    variant_key: Optional[str] = None,
    table_2b_keys: Optional[Set[str]] = None,
) -> List[Tuple[str, dict]]:
    selected = []
    for key, cfg in models_cfg.items():
        if not cfg.get("enabled", True):
            continue
        if model_filter and key not in model_filter and cfg["display_name"] not in model_filter:
            continue
        if (
            cfg.get("only_table_2b", False)
            and variant_key is not None
            and table_2b_keys is not None
            and variant_key not in table_2b_keys
        ):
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

    table_2b_keys = _get_table_2b_keys(var_cfg)
    jobs: List[dict] = []
    for mode in modes:
        mode_u = mode.upper()
        if mode_u not in var_cfg["modes"]:
            raise ValueError(f"Unknown mode '{mode_u}'. Expected RA, AI, or LD.")
        mode_spec = var_cfg["modes"][mode_u]
        cfg_path = vtm_dir / mode_spec["cfg_file"]
        if not _select_models_for_mode(cfg["models"], mode_u, model_filter):
            continue

        for variant in var_cfg["variants"]:
            v_key = variant["key"]
            if var_filter and v_key not in var_filter:
                continue
            if mode_u not in [m.upper() for m in variant["modes"]]:
                continue
            mode_models = _select_models_for_mode(
                cfg["models"],
                mode_u,
                model_filter,
                variant_key=v_key,
                table_2b_keys=table_2b_keys,
            )
            if not mode_models:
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


def _load_manifest_rows(manifest_path: Path) -> List[dict]:
    if not manifest_path.is_file():
        return []
    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _append_manifest_row(manifest_path: Path, row: dict, lock: threading.Lock) -> None:
    with lock:
        exists = manifest_path.is_file() and manifest_path.stat().st_size > 0
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "a", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow(row)
            fh.flush()


def _run_check_env(
    cfg: dict,
    seq_cfg: dict,
    var_cfg: dict,
    modes: Sequence[str],
    class_filter: Optional[Set[str]],
    seq_filter: Optional[Set[str]] = None,
    encode_only: bool = False,
    eval_only: bool = False,
) -> int:
    phase_lbl = "ENCODE-ONLY" if encode_only else ("EVAL-ONLY" if eval_only else "FULL")
    print("=" * 80)
    print(f"ENVIRONMENT CHECK ({phase_lbl}) — VTM-23.0 VCM Benchmark (Phong 704E3)")
    print("=" * 80)
    ok_all = True

    paths = cfg["paths"]
    vtm_dir = Path(paths["vtm_dir"])
    yuv_dir = Path(paths["yuv_dir"])
    ann_dir = Path(paths["ann_dir"])
    out_dir = Path(paths["out_dir"])
    ann_fmt = cfg.get("annotations", {}).get("format", "auto")

    enc, dec = find_vtm_binaries(vtm_dir, paths.get("encoder_bin"), paths.get("decoder_bin"))
    git_info = get_vtm_git_info(vtm_dir)
    print(f"[VTM] dir      : {vtm_dir}")
    print(f"[VTM] describe : {git_info['describe']} | commit: {git_info['commit']}")

    if not eval_only:
        if enc:
            print(f"[OK ] Encoder  : {enc}")
            try:
                flags = probe_encoder_flags(enc)
                print(f"[OK ] Flag probe: {len(flags)} flags parsed from --help")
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
    elif eval_only:
        ok_all = False
        print(f"[ERR] DecoderApp binary NOT found under {vtm_dir / 'bin'} (required for --eval-only)")
    else:
        print("[INFO] DecoderApp not found (optional when use_decoder_app=false)")

    seqs = [
        s for s in seq_cfg["sequences"]
        if (not class_filter or s["class"].upper() in class_filter)
        and (not seq_filter or s["id"] in seq_filter or s["name"] in seq_filter)
    ]

    if not eval_only:
        frames_mode = cfg["experiment"].get("frames_mode", 97)
        missing_yuv, bad_size_yuv = [], []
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
        print(f"[DATA] YUV dir : {yuv_dir} ({len(seqs) - len(missing_yuv)}/{len(seqs)} found)")
        if missing_yuv:
            ok_all = False
            print(f"[ERR] Missing YUV files ({len(missing_yuv)}): {', '.join(missing_yuv)}")
        if bad_size_yuv:
            ok_all = False
            for msg in bad_size_yuv:
                print(f"[ERR] Truncated/mismatched YUV -> {msg}")
    else:
        manifest_path = out_dir / "encode_manifest.csv"
        m_rows = _load_manifest_rows(manifest_path)
        valid_bins = sum(
            1 for r in m_rows
            if (out_dir / r["bin_relpath"]).is_file() and (out_dir / r["bin_relpath"]).stat().st_size > 0
        )
        print(f"[DATA] Manifest: {manifest_path} ({valid_bins}/{len(m_rows)} bitstreams found)")
        if not manifest_path.is_file() or valid_bins == 0:
            ok_all = False
            print("[ERR] Missing encode_manifest.csv or no valid .bin bitstreams found for --eval-only")

    if not encode_only:
        from src.ai_detectors import check_detector_backends, find_annotation_source

        missing_ann = []
        for s in seqs:
            try:
                find_annotation_source(ann_dir, s, ann_format=ann_fmt)
            except FileNotFoundError:
                missing_ann.append(s["id"])
        print(f"[DATA] ANN dir : {ann_dir} ({len(seqs) - len(missing_ann)}/{len(seqs)} found)")
        if missing_ann:
            ok_all = False
            print(f"[ERR] Missing annotations ({len(missing_ann)}): {', '.join(missing_ann)}")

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
    else:
        print("[INFO] --encode-only: skipping annotations, PyTorch, and AI detector checks.")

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
    from src.ai_detectors import create_detector, load_sfu_annotations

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


def _execute_encode_only(
    jobs: List[dict],
    cfg: dict,
    manifest_path: Path,
    decoder_bin: Optional[Path],
    overwrite: bool,
    is_smoke_test: bool,
) -> int:
    """Phase 1 (CPU-only): encode bitstreams, compute PSNR-Y/bpp/EncTime, delete rec.yuv, save encode_manifest.csv."""
    out_dir = Path(cfg["paths"]["out_dir"])
    use_decoder_app = bool(cfg["experiment"].get("use_decoder_app", False))
    delete_rec_yuv = bool(cfg["execution"].get("delete_rec_yuv", True))
    workers = max(1, int(cfg["execution"].get("workers", 8)))

    if overwrite and manifest_path.is_file():
        manifest_path.unlink()

    done_keys: Set[Tuple[str, str, str, int]] = set()
    for row in _load_manifest_rows(manifest_path):
        try:
            rel = row["bin_relpath"]
            bp = out_dir / rel
            if bp.is_file() and bp.stat().st_size > 0:
                done_keys.add((str(row["Sequence"]), str(row["Config"]), str(row["Biến thể thành phần"]), int(float(row["QP"]))))
        except Exception:
            continue

    pending_jobs = [
        j for j in jobs
        if (j["seq_id"], j["mode"], j["variant_label"], j["qp"]) not in done_keys
    ]
    print(
        f"[ENCODE-ONLY] Total jobs: {len(jobs)} | Already completed: {len(jobs) - len(pending_jobs)} | "
        f"Pending: {len(pending_jobs)} | Workers: {workers}"
    )
    if not pending_jobs:
        print("[DONE] All requested encode jobs are already recorded in", manifest_path)
        return 0

    missing_inputs = sorted({str(j["yuv_path"]) for j in pending_jobs if not Path(j["yuv_path"]).is_file()})
    if missing_inputs:
        print(f"[ERR] Missing {len(missing_inputs)} required YUV file(s), first 5:")
        for p in missing_inputs[:5]:
            print(f"  - {p}")
        return 1

    manifest_lock = threading.Lock()
    errors: List[str] = []
    encode_times: List[float] = []
    completed = 0
    total_pending = len(pending_jobs)
    start_time = time.perf_counter()

    def _run_one(job: dict) -> Tuple[dict, Optional[EncodeResult], Optional[float], Optional[Exception]]:
        res: Optional[EncodeResult] = None
        try:
            seq = job["seq"]
            res = run_encode_job(
                sequence_id=job["seq_id"],
                mode=job["mode"],
                variant_key=job["variant_key"],
                qp=job["qp"],
                width=int(seq["width"]),
                height=int(seq["height"]),
                num_frames=int(job["num_frames"]),
                rec_chroma_format=int(job["rec_chroma"]),
                command=job["command"],
                bin_path=job["bin_path"],
                rec_yuv_path=job["rec_yuv_path"],
                bit_depth=int(seq.get("bit_depth", 8)),
                source_420_yuv=job["yuv_path"],
                tmp_in400_yuv=job["tmp_in400_path"],
                needs_y400_input=bool(job["needs_y400"]),
                decoder_bin=decoder_bin,
                use_decoder_app=use_decoder_app,
                log_path=job["log_path"],
            )
            psnr_y = compute_psnr_y(
                orig_yuv_path=job["yuv_path"],
                rec_yuv_path=res.rec_yuv_path,
                width=int(seq["width"]),
                height=int(seq["height"]),
                num_frames=int(job["num_frames"]),
                orig_chroma=int(seq.get("chroma_format", 420)),
                rec_chroma=int(res.rec_chroma_format),
                bit_depth=int(seq.get("bit_depth", 8)),
            )
            return job, res, psnr_y, None
        except Exception as exc:
            return job, res, None, exc
        finally:
            if delete_rec_yuv and res is not None and res.rec_yuv_path.exists():
                try:
                    res.rec_yuv_path.unlink()
                except OSError:
                    pass

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, j) for j in pending_jobs]
        for fut in as_completed(futures):
            job, res, psnr_y, err = fut.result()
            completed += 1
            if err is not None or res is None or psnr_y is None:
                msg = f"ENCODE_ERR {job['seq_id']} | {job['mode']} | {job['variant_key']} | QP={job['qp']}: {err}"
                errors.append(msg)
                print(f"[ERR] {msg}", flush=True)
                continue
            encode_times.append(res.enc_time_sec)
            try:
                bin_rel = res.bin_path.resolve().relative_to(out_dir.resolve()).as_posix()
            except ValueError:
                bin_rel = str(res.bin_path)
            _append_manifest_row(
                manifest_path,
                {
                    "Sequence": job["seq_id"],
                    "Config": job["mode"],
                    "Biến thể thành phần": job["variant_label"],
                    "variant_key": job["variant_key"],
                    "QP": job["qp"],
                    "num_frames": job["num_frames"],
                    "rec_chroma": int(res.rec_chroma_format),
                    "bin_relpath": bin_rel,
                    "bin_bytes": int(res.bin_bytes),
                    "Bitrate (bpp)": f"{res.bpp:.6f}",
                    "Enc Time (s)": f"{res.enc_time_sec:.3f}",
                    "PSNR (dB)": f"{psnr_y:.4f}",
                },
                manifest_lock,
            )
            elapsed = time.perf_counter() - start_time
            eta = (elapsed / max(1, completed)) * (total_pending - completed)
            print(
                f"[{completed:>4}/{total_pending}] "
                f"{job['mode']} | {job['variant_key']:<14} | {job['seq_id']:<26} | QP={job['qp']} | "
                f"bpp={res.bpp:.4f} | PSNR={psnr_y:.2f} | enc={res.enc_time_sec:.1f}s | ETA={_format_duration(eta)}",
                flush=True,
            )

    total_elapsed = time.perf_counter() - start_time
    print("=" * 80)
    print(f"ENCODE-ONLY FINISHED in {_format_duration(total_elapsed)} | Errors: {len(errors)} | Manifest: {manifest_path}")
    if is_smoke_test and encode_times:
        mean_enc = sum(encode_times) / len(encode_times)
        print(f"[SMOKE-TEST] Mean Class D encode time: {mean_enc:.2f}s/job ({workers} workers).")
    if errors:
        err_log = out_dir / "errors_encode.log"
        err_log.write_text("\n".join(errors) + "\n", encoding="utf-8")
        print(f"Detailed errors saved to: {err_log}")
        return 1
    return 0


def _execute_eval_only(
    cfg: dict,
    seq_cfg: dict,
    modes: Sequence[str],
    class_filter: Optional[Set[str]],
    seq_filter: Optional[Set[str]],
    var_filter: Optional[Set[str]],
    qps: Sequence[int],
    model_filter: Optional[Set[str]],
    manifest_path: Path,
    csv_path: Path,
    decoder_bin: Path,
    overwrite: bool,
    var_cfg: Optional[dict] = None,
    shard_index: int = 0,
    num_shards: int = 1,
) -> int:
    """Phase 2 (GPU): decode existing .bin bitstreams from encode_manifest.csv and score frozen AI detectors."""
    from src.ai_detectors import create_detector, decode_yuv_to_rgb_frames, load_sfu_annotations

    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard settings: shard_index={shard_index}, num_shards={num_shards}")

    out_dir = Path(cfg["paths"]["out_dir"])
    tmp_yuv_dir = Path(cfg["paths"]["tmp_yuv_dir"]) if cfg["paths"].get("tmp_yuv_dir") else (out_dir / "tmp_yuv")
    ann_dir = Path(cfg["paths"]["ann_dir"])
    ann_fmt = cfg.get("annotations", {}).get("format", "auto")
    bt709_min_h = int(cfg.get("annotations", {}).get("bt709_min_height", 720))
    delete_rec_yuv = bool(cfg["execution"].get("delete_rec_yuv", True))
    device = _resolve_device(str(cfg["execution"].get("device", "cuda")))
    table_2b_keys = _get_table_2b_keys(var_cfg)

    m_rows = _load_manifest_rows(manifest_path)
    if not m_rows:
        print(f"[ERR] No encode manifest rows found at {manifest_path}")
        return 1

    if overwrite and csv_path.is_file():
        csv_path.unlink()
    existing, _ = _load_existing_state(csv_path)

    seq_map = {s["id"]: s for s in seq_cfg["sequences"]}
    mode_set = {m.upper() for m in modes}
    qp_set = {int(q) for q in qps}

    eval_items: List[dict] = []
    for row in m_rows:
        seq_id = str(row["Sequence"])
        mode_u = str(row["Config"]).upper()
        v_key = str(row["variant_key"])
        v_lbl = str(row["Biến thể thành phần"])
        qp = int(float(row["QP"]))
        if mode_u not in mode_set or qp not in qp_set:
            continue
        if seq_id not in seq_map:
            continue
        seq = seq_map[seq_id]
        if class_filter and seq["class"].upper() not in class_filter:
            continue
        if seq_filter and seq_id not in seq_filter and seq["name"] not in seq_filter:
            continue
        if var_filter and v_key not in var_filter:
            continue
        mode_models = _select_models_for_mode(
            cfg["models"],
            mode_u,
            model_filter,
            variant_key=v_key,
            table_2b_keys=table_2b_keys,
        )
        missing_models = [
            (mk, mc) for mk, mc in mode_models
            if (seq_id, mode_u, v_lbl, qp, mc["display_name"]) not in existing
        ]
        if not missing_models:
            continue
        eval_items.append({
            "seq": seq,
            "seq_id": seq_id,
            "mode": mode_u,
            "variant_key": v_key,
            "variant_label": v_lbl,
            "qp": qp,
            "num_frames": int(float(row["num_frames"])),
            "rec_chroma": int(float(row["rec_chroma"])),
            "bin_path": out_dir / str(row["bin_relpath"]),
            "bpp": float(row["Bitrate (bpp)"]),
            "enc_time_sec": float(row["Enc Time (s)"]),
            "psnr_y": float(row["PSNR (dB)"]),
            "models": missing_models,
        })

    # Balance shards by descending work weight (num_models * pixels)
    eval_items.sort(
        key=lambda it: (
            -len(it["models"]) * int(it["seq"]["width"]) * int(it["seq"]["height"]),
            it["seq_id"],
            it["mode"],
            it["variant_key"],
            it["qp"],
        )
    )
    if num_shards > 1:
        eval_items = [it for i, it in enumerate(eval_items) if i % num_shards == shard_index]
        print(f"[SHARD] Shard {shard_index}/{num_shards} -> {len(eval_items)} bitstream jobs")

    print(f"[EVAL-ONLY] Pending bitstream jobs: {len(eval_items)} | Device: {device}")
    if not eval_items:
        print("[DONE] All requested manifest items are already evaluated in", csv_path)
        return 0

    needed_models: Dict[str, dict] = {}
    for item in eval_items:
        for mk, mc in item["models"]:
            needed_models[mk] = mc

    print(f"[LOAD] Initializing {len(needed_models)} frozen detector(s) on {device}...")
    detectors = {mk: create_detector(mk, mc, device=device) for mk, mc in needed_models.items()}

    coco_cache: Dict[Tuple[str, int], object] = {}
    for item in eval_items:
        ck = (item["seq_id"], item["num_frames"])
        if ck not in coco_cache:
            coco_cache[ck] = load_sfu_annotations(ann_dir, item["seq"], item["num_frames"], ann_format=ann_fmt)

    csv_lock = threading.Lock()
    errors: List[str] = []
    start_time = time.perf_counter()

    for idx, item in enumerate(eval_items, 1):
        item_t0 = time.perf_counter()
        seq = item["seq"]
        stem = f"{item['seq_id']}__{item['mode']}__{item['variant_key']}__QP{item['qp']}"
        rec_yuv_path = tmp_yuv_dir / f"{stem}_eval_rec.yuv"
        try:
            bin_path: Path = item["bin_path"]
            if not bin_path.is_file() or bin_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing/empty bitstream: {bin_path}")
            decode_existing_bitstream(
                sequence_id=item["seq_id"],
                mode=item["mode"],
                variant_key=item["variant_key"],
                qp=item["qp"],
                width=int(seq["width"]),
                height=int(seq["height"]),
                num_frames=item["num_frames"],
                rec_chroma_format=item["rec_chroma"],
                bin_path=bin_path,
                rec_yuv_path=rec_yuv_path,
                decoder_bin=decoder_bin,
                cached_enc_time_sec=item["enc_time_sec"],
                bit_depth=int(seq.get("bit_depth", 8)),
            )
            coco_gt = coco_cache[(item["seq_id"], item["num_frames"])]
            rows_to_write = []
            can_reuse_rgb = len(item["models"]) > 1 and all(
                hasattr(detectors[mk], "evaluate_rgb_frames") for mk, _ in item["models"]
            )
            rgb_frames = None
            try:
                if can_reuse_rgb:
                    rgb_frames = decode_yuv_to_rgb_frames(
                        rec_yuv_path=rec_yuv_path,
                        width=int(seq["width"]),
                        height=int(seq["height"]),
                        num_frames=item["num_frames"],
                        chroma_format=item["rec_chroma"],
                        bit_depth=int(seq.get("bit_depth", 8)),
                        bt709_min_height=bt709_min_h,
                    )
                for mk, mc in item["models"]:
                    if rgb_frames is not None:
                        scores = detectors[mk].evaluate_rgb_frames(rgb_frames, coco_gt)
                    else:
                        scores = detectors[mk].evaluate_yuv_video(
                            rec_yuv_path=rec_yuv_path,
                            width=int(seq["width"]),
                            height=int(seq["height"]),
                            num_frames=item["num_frames"],
                            chroma_format=item["rec_chroma"],
                            bit_depth=int(seq.get("bit_depth", 8)),
                            coco_gt=coco_gt,
                            bt709_min_height=bt709_min_h,
                        )
                    map_str = f"{scores['mAP']:.5f}" if math.isfinite(scores["mAP"]) else "N/A"
                    aps_str = f"{scores['AP_S']:.5f}" if math.isfinite(scores["AP_S"]) else "N/A"
                    rows_to_write.append({
                        "Sequence": item["seq_id"],
                        "Config": item["mode"],
                        "Biến thể thành phần": item["variant_label"],
                        "QP": item["qp"],
                        "Bitrate (bpp)": f"{item['bpp']:.6f}",
                        "Enc Time (s)": f"{item['enc_time_sec']:.3f}",
                        "PSNR (dB)": f"{item['psnr_y']:.4f}",
                        "Model": mc["display_name"],
                        "mAP": map_str,
                        "AP_S (vật nhỏ)": aps_str,
                        "HOTA / IDSW": "N/A",
                    })
            finally:
                if rgb_frames is not None:
                    del rgb_frames
            _append_csv_rows(csv_path, rows_to_write, csv_lock)
            item_dt = time.perf_counter() - item_t0
            elapsed = time.perf_counter() - start_time
            eta = (elapsed / idx) * (len(eval_items) - idx)
            print(
                f"[{idx:>4}/{len(eval_items)}] EVAL {item['mode']} | {item['variant_key']:<14} | "
                f"{item['seq_id']:<26} | QP={item['qp']} | m={len(item['models'])} | t={item_dt:.1f}s | ETA={_format_duration(eta)}",
                flush=True,
            )
        except Exception as exc:
            msg = f"EVAL_ERR {item['seq_id']} | {item['mode']} | {item['variant_key']} | QP={item['qp']}: {exc}"
            errors.append(msg)
            print(f"[ERR] {msg}", flush=True)
        finally:
            if delete_rec_yuv and rec_yuv_path.exists():
                try:
                    rec_yuv_path.unlink()
                except OSError:
                    pass

    total_elapsed = time.perf_counter() - start_time
    print("=" * 80)
    print(f"EVAL-ONLY FINISHED in {_format_duration(total_elapsed)} | Errors: {len(errors)} | CSV: {csv_path}")
    if errors:
        err_log = out_dir / "errors_eval.log"
        err_log.write_text("\n".join(errors) + "\n", encoding="utf-8")
        print(f"Detailed errors saved to: {err_log}")
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VTM-23.0 VCM Component Ablation Benchmark Runner")
    parser.add_argument("--config", type=str, default=str(BENCH_ROOT / "config.yaml"))
    parser.add_argument("--mode", type=str, default="RA", choices=["RA", "AI", "LD", "all"],
                        help="Coding mode to run (default: RA). Recommended order: RA -> LD -> AI.")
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
    parser.add_argument("--encode-only", action="store_true",
                        help="Phase 1 (CPU-only): encode bitstreams + PSNR-Y into encode_manifest.csv (no PyTorch needed)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Phase 2 (GPU): decode .bin from encode_manifest.csv and score frozen AI detectors")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="0-based shard index for balanced multi-GPU --eval-only runs")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Total number of shards for balanced multi-GPU --eval-only runs")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing CSV and restart from scratch")
    return parser.parse_args()


def main() -> int:
    _setup_utf8_stdout()
    args = parse_args()

    if args.encode_only and args.eval_only:
        print("[ERR] Cannot combine --encode-only and --eval-only.")
        return 2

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
        return _run_check_env(
            cfg, seq_cfg, var_cfg, modes, class_filter,
            seq_filter=seq_filter, encode_only=args.encode_only, eval_only=args.eval_only,
        )

    vtm_dir = Path(cfg["paths"]["vtm_dir"])
    out_dir = Path(cfg["paths"]["out_dir"])
    csv_path = out_dir / "ket_qua_chi_tiet.csv"
    manifest_path = out_dir / "encode_manifest.csv"
    enc_bin, dec_bin = find_vtm_binaries(vtm_dir, cfg["paths"].get("encoder_bin"), cfg["paths"].get("decoder_bin"))
    supported_flags: Optional[Set[str]] = None

    if args.eval_only:
        if dec_bin is None:
            print(f"[ERR] DecoderApp binary not found under {vtm_dir / 'bin'} (required for --eval-only).")
            return 1
        return _execute_eval_only(
            cfg=cfg, seq_cfg=seq_cfg, modes=modes, class_filter=class_filter,
            seq_filter=seq_filter, var_filter=var_filter, qps=qps, model_filter=model_filter,
            manifest_path=manifest_path, csv_path=csv_path, decoder_bin=dec_bin, overwrite=args.overwrite,
            var_cfg=var_cfg, shard_index=args.shard_index, num_shards=args.num_shards,
        )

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
        _print_dry_run(jobs, modes, var_cfg, out_dir)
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
    vtm_git = get_vtm_git_info(vtm_dir)
    _save_run_metadata(out_dir, cfg, vtm_git, enc_bin, modes, len(jobs))

    if args.encode_only:
        return _execute_encode_only(
            jobs=jobs,
            cfg=cfg,
            manifest_path=manifest_path,
            decoder_bin=dec_bin,
            overwrite=args.overwrite,
            is_smoke_test=args.smoke_test,
        )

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
