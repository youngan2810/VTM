"""VTM-23.0 encoder/decoder wrapper, flag validation, and bitstream metrics."""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.yuv_metrics import extract_y_plane_yuv400


_TOTAL_TIME_RE = re.compile(r"Total Time:\s*([0-9]+(?:\.[0-9]+)?)\s*sec", re.IGNORECASE)
_FLAG_HELP_RE = re.compile(r"--([A-Za-z][A-Za-z0-9_-]*)")


@dataclass
class EncodeResult:
    sequence_id: str
    mode: str
    variant_key: str
    qp: int
    bin_path: Path
    rec_yuv_path: Path
    rec_chroma_format: int
    bin_bytes: int
    bpp: float
    enc_time_sec: float
    vtm_reported_time_sec: Optional[float]
    command: List[str]


def find_vtm_binaries(
    vtm_dir: str | Path,
    encoder_override: Optional[str] = None,
    decoder_override: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate VTM-23.0 EncoderApp and DecoderApp binaries (Windows Release first, then Linux)."""
    vtm_root = Path(vtm_dir)

    def _pick(override: Optional[str], names: Sequence[str]) -> Optional[Path]:
        if override:
            p = Path(override)
            return p if p.is_file() else None
        bin_root = vtm_root / "bin"
        if not bin_root.is_dir():
            return None
        candidates: List[Path] = []
        for name in names:
            candidates.extend(bin_root.rglob(name))
        if not candidates:
            return None
        # Prefer executable Release x64 builds over Debug builds (OS-aware)
        def _score(path: Path) -> Tuple[int, float]:
            s = str(path).lower()
            is_exec = 1 if (os.name == "nt" or os.access(path, os.X_OK)) else 0
            is_release = 2 if "release" in s else (0 if "debug" in s else 1)
            is_x64 = 1 if ("x86_64" in s or "x64" in s) else 0
            is_static = 1 if path.name.lower().endswith("static") else 0
            return (is_exec * 16 + is_release * 4 + is_x64 * 2 + is_static, path.stat().st_mtime)

        candidates.sort(key=_score, reverse=True)
        return candidates[0]

    enc_names = (
        ("EncoderApp.exe", "EncoderAppStatic.exe", "EncoderAppStatic", "EncoderApp")
        if os.name == "nt"
        else ("EncoderAppStatic", "EncoderApp", "EncoderApp.exe", "EncoderAppStatic.exe")
    )
    dec_names = (
        ("DecoderApp.exe", "DecoderAppStatic.exe", "DecoderAppStatic", "DecoderApp")
        if os.name == "nt"
        else ("DecoderAppStatic", "DecoderApp", "DecoderApp.exe", "DecoderAppStatic.exe")
    )
    enc = _pick(encoder_override, enc_names)
    dec = _pick(decoder_override, dec_names)
    return enc, dec


def get_vtm_git_info(vtm_dir: str | Path) -> Dict[str, str]:
    """Read git tag/describe and commit SHA from the VTM repository."""
    vtm_root = Path(vtm_dir)
    info = {"vtm_dir": str(vtm_root), "commit": "UNKNOWN", "describe": "UNKNOWN"}
    if not (vtm_root / ".git").exists():
        return info
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(vtm_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        describe = subprocess.check_output(
            ["git", "-C", str(vtm_root), "describe", "--tags", "--always"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        info["commit"] = commit
        info["describe"] = describe
    except Exception:
        pass
    return info


def probe_encoder_flags(encoder_bin: Path) -> Set[str]:
    """Run `EncoderApp --help` and extract all supported `--OptionName` flags."""
    try:
        proc = subprocess.run(
            [str(encoder_bin), "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception as exc:
        raise RuntimeError(f"Failed to probe flags from {encoder_bin}: {exc}") from exc

    flags = set(_FLAG_HELP_RE.findall(text))
    return flags


def resolve_variant_flags(
    raw_flags: Sequence[str],
    supported_flags: Optional[Set[str]],
    alias_map: Optional[Dict[str, List[str]]] = None,
) -> List[str]:
    """Resolve CLI flags against the binary's supported flags using optional aliases."""
    if not supported_flags:
        return list(raw_flags)
    alias_map = alias_map or {}
    supported_lower = {f.lower(): f for f in supported_flags}
    resolved: List[str] = []

    for token in raw_flags:
        if not token.startswith("--"):
            resolved.append(token)
            continue
        if "=" in token:
            name_part, value_part = token[2:].split("=", 1)
            suffix = f"={value_part}"
        else:
            name_part = token[2:]
            suffix = ""

        if name_part.lower() in supported_lower:
            resolved.append(f"--{supported_lower[name_part.lower()]}{suffix}")
            continue

        matched_alias = None
        for alias in alias_map.get(name_part, []):
            if alias.lower() in supported_lower:
                matched_alias = supported_lower[alias.lower()]
                break

        if matched_alias is not None:
            resolved.append(f"--{matched_alias}{suffix}")
        else:
            raise ValueError(
                f"Flag '--{name_part}' (from '{token}') is not supported by this VTM binary. "
                f"Check `EncoderApp --help` and update configs/vtm_variants.yaml."
            )
    return resolved


def resolve_variant_spec(
    variant: dict,
    chroma_mode: str = "chroma_400",
    chroma_qp_offset: int = 6,
    qpa_max_cu_dqp_subdiv: Optional[int] = None,
    vtm_dir: Optional[str | Path] = None,
) -> Tuple[List[str], int, int, bool]:
    """Return `(variant_flags, input_chroma, rec_chroma, needs_y400_input)` for a variant."""
    if variant.get("chroma_mode_dependent", False):
        if chroma_mode == "chroma_400":
            # Feed a true 4:0:0 monochrome input file and disable DualITree for clean VTM-23.0 conformance
            return ["--ChromaFormatIDC=400", "--DualITree=0"], 400, 400, True
        if chroma_mode == "qp_offset":
            off = int(chroma_qp_offset)
            return [f"--CbQpOffset={off}", f"--CrQpOffset={off}"], 420, 420, False
        raise ValueError(
            f"Invalid chroma_mode='{chroma_mode}'. Expected 'chroma_400' or 'qp_offset'."
        )

    scaling_rel = variant.get("scaling_list_file")
    if scaling_rel and vtm_dir is not None:
        scaling_path = Path(vtm_dir) / str(scaling_rel)
        if scaling_path.is_file():
            return ["--ScalingList=2", f"--ScalingListFile={scaling_path}"], 420, 420, False

    flags = list(variant.get("flags", []))
    if variant.get("key") == "qpa_on" and qpa_max_cu_dqp_subdiv is not None:
        flags.append(f"--MaxCuDQPSubdiv={int(qpa_max_cu_dqp_subdiv)}")
    return flags, 420, 420, False


def _merge_flag_overrides(base_flags: Iterable[str], override_flags: Iterable[str]) -> List[str]:
    """Merge `--Key=Val` flag lists so later flags override earlier identical keys."""
    ordered_keys: List[str] = []
    values: Dict[str, str] = {}
    positional: List[str] = []

    for token in list(base_flags) + list(override_flags):
        if token.startswith("--") and "=" in token:
            key = token.split("=", 1)[0].lower()
            if key not in values:
                ordered_keys.append(key)
            values[key] = token
        else:
            positional.append(token)

    return [values[k] for k in ordered_keys] + positional


def _inspect_cfg_ctu_safety(
    cfg_path: Path,
    variant_flags: Sequence[str],
    supported_flags: Optional[Set[str]] = None,
) -> List[str]:
    """Ensure VTM-23.0 BT/TT/QT limits never exceed CTUSize when running --CTUSize=64."""
    has_ctu_64 = any(f.lower() == "--ctusize=64" for f in variant_flags)
    if not has_ctu_64:
        return []

    supported_lower = {f.lower(): f for f in supported_flags} if supported_flags else None
    extra: List[str] = []
    seen_lower: Set[str] = set()

    # VTM-23.0's internal default for MaxBTNonISlice is 128 even when omitted from the .cfg file.
    if supported_lower is None or "maxbtnonislice" in supported_lower:
        canon_bt_non_i = supported_lower["maxbtnonislice"] if supported_lower else "MaxBTNonISlice"
        extra.append(f"--{canon_bt_non_i}=64")
        seen_lower.add("maxbtnonislice")

    if not cfg_path.is_file():
        return extra

    try:
        text = cfg_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return extra

    # Real VTM-23.0 .cfg partition parameters that must remain <= CTUSize (64)
    limits = [
        ("MaxBTNonISlice", 64),
        ("MaxBTLumaISlice", 64),
        ("MaxBTChromaISlice", 64),
        ("MaxTTNonISlice", 64),
        ("MaxTTLumaISlice", 64),
        ("MaxTTChromaISlice", 64),
        ("MinQTNonISlice", 64),
        ("MinQTLumaISlice", 64),
        ("MinQTChromaISlice", 64),
        ("MaxBtSize", 64),
        ("MaxTtSize", 64),
        ("Log2MaxTbSize", 6),
    ]
    for param, cap in limits:
        if param.lower() in seen_lower:
            continue
        match = re.search(rf"^\s*{param}\s*:\s*(\d+)", text, flags=re.MULTILINE | re.IGNORECASE)
        if match and int(match.group(1)) > cap:
            if supported_lower is not None and param.lower() not in supported_lower:
                continue
            canon = supported_lower[param.lower()] if supported_lower else param
            extra.append(f"--{canon}={cap}")
            seen_lower.add(param.lower())
    return extra


def build_encode_command(
    encoder_bin: str | Path,
    cfg_path: str | Path,
    input_yuv: str | Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    qp: int,
    bit_depth: int,
    input_chroma: int,
    mode_base_flags: Sequence[str],
    variant_flags: Sequence[str],
    bin_path: str | Path,
    rec_yuv_path: str | Path,
    threads: int = 1,
    ra_intra_period: Optional[int] = None,
    supported_flags: Optional[Set[str]] = None,
    alias_map: Optional[Dict[str, List[str]]] = None,
) -> List[str]:
    """Build a deterministic VTM-23.0 EncoderApp command line."""
    base = list(mode_base_flags)
    if ra_intra_period is not None:
        base = _merge_flag_overrides(base, [f"--IntraPeriod={int(ra_intra_period)}"])

    merged_raw = _merge_flag_overrides(base, variant_flags)
    extra_safety = _inspect_cfg_ctu_safety(Path(cfg_path), merged_raw, supported_flags=supported_flags)
    if extra_safety:
        merged_raw = _merge_flag_overrides(merged_raw, extra_safety)

    merged_resolved = resolve_variant_flags(merged_raw, supported_flags, alias_map)

    # Only pass --Threads when the binary actually exposes that option
    # (stock VTM-23.0 is strictly single-threaded and rejects --Threads=1!).
    threads_flag: List[str] = []
    if threads is not None and (supported_flags is None or "threads" in {f.lower() for f in supported_flags}):
        threads_flag = [f"--Threads={int(threads)}"]

    cmd = [
        str(encoder_bin),
        "-c",
        str(cfg_path),
        "-i",
        str(input_yuv),
        "-wdt",
        str(int(width)),
        "-hgt",
        str(int(height)),
        "-fr",
        str(int(fps)),
        "-f",
        str(int(num_frames)),
        f"--InputBitDepth={int(bit_depth)}",
        f"--OutputBitDepth={int(bit_depth)}",
        f"--InputChromaFormat={int(input_chroma)}",
        "-q",
        str(int(qp)),
    ]
    cmd.extend(threads_flag)
    cmd.extend(merged_resolved)
    cmd.extend(["-b", str(bin_path), "-o", str(rec_yuv_path)])
    return cmd


def compute_bpp(bin_bytes: int, width: int, height: int, num_frames: int) -> float:
    """Compute bits per pixel: (bytes * 8) / (width * height * num_frames)."""
    denom = float(width) * float(height) * float(num_frames)
    if denom <= 0:
        raise ValueError(f"Invalid pixel volume for bpp calculation: {width}x{height}x{num_frames}")
    return (float(bin_bytes) * 8.0) / denom


def run_encode_job(
    *,
    sequence_id: str,
    mode: str,
    variant_key: str,
    qp: int,
    width: int,
    height: int,
    num_frames: int,
    rec_chroma_format: int,
    command: List[str],
    bin_path: Path,
    rec_yuv_path: Path,
    bit_depth: int = 8,
    source_420_yuv: Optional[Path] = None,
    tmp_in400_yuv: Optional[Path] = None,
    needs_y400_input: bool = False,
    decoder_bin: Optional[Path] = None,
    use_decoder_app: bool = False,
    log_path: Optional[Path] = None,
) -> EncodeResult:
    """Run EncoderApp (and optionally DecoderApp), capturing runtime and bitstream stats."""
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    rec_yuv_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if needs_y400_input:
            if source_420_yuv is None or tmp_in400_yuv is None:
                raise ValueError("needs_y400_input=True requires source_420_yuv and tmp_in400_yuv.")
            extract_y_plane_yuv400(
                src_yuv_420=source_420_yuv,
                dst_yuv_400=tmp_in400_yuv,
                width=width,
                height=height,
                num_frames=num_frames,
                bit_depth=bit_depth,
            )

        t0 = time.perf_counter()
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
        )
        elapsed = time.perf_counter() - t0
    finally:
        if needs_y400_input and tmp_in400_yuv is not None and tmp_in400_yuv.exists():
            try:
                tmp_in400_yuv.unlink()
            except OSError:
                pass

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "CMD: " + " ".join(command) + "\n\n" + combined,
            encoding="utf-8",
            errors="replace",
        )

    if proc.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-25:])
        raise RuntimeError(
            f"VTM encode failed (rc={proc.returncode}) for {sequence_id} | {mode} | "
            f"{variant_key} | QP={qp}:\n{tail}"
        )

    if not bin_path.is_file() or bin_path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty bitstream: {bin_path}")

    if use_decoder_app:
        if decoder_bin is None or not decoder_bin.is_file():
            raise RuntimeError("use_decoder_app=True but DecoderApp binary was not found.")
        dec_cmd = [
            str(decoder_bin),
            "-b", str(bin_path),
            "-o", str(rec_yuv_path),
            f"--OutputBitDepth={int(bit_depth)}",
        ]
        dec_proc = subprocess.run(dec_cmd, capture_output=True, text=True, errors="replace")
        if dec_proc.returncode != 0:
            dec_tail = "\n".join(((dec_proc.stdout or "") + "\n" + (dec_proc.stderr or "")).splitlines()[-20:])
            raise RuntimeError(f"VTM decode failed (rc={dec_proc.returncode}) for {bin_path}:\n{dec_tail}")

    if not rec_yuv_path.is_file() or rec_yuv_path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty reconstructed YUV: {rec_yuv_path}")

    m = _TOTAL_TIME_RE.search(combined)
    vtm_time = float(m.group(1)) if m else None
    bin_bytes = os.path.getsize(bin_path)
    bpp = compute_bpp(bin_bytes, width, height, num_frames)

    return EncodeResult(
        sequence_id=sequence_id,
        mode=mode,
        variant_key=variant_key,
        qp=qp,
        bin_path=bin_path,
        rec_yuv_path=rec_yuv_path,
        rec_chroma_format=rec_chroma_format,
        bin_bytes=bin_bytes,
        bpp=bpp,
        enc_time_sec=elapsed,
        vtm_reported_time_sec=vtm_time,
        command=command,
    )


def decode_existing_bitstream(
    *,
    sequence_id: str,
    mode: str,
    variant_key: str,
    qp: int,
    width: int,
    height: int,
    num_frames: int,
    rec_chroma_format: int,
    bin_path: Path,
    rec_yuv_path: Path,
    decoder_bin: Path,
    cached_enc_time_sec: float,
    bit_depth: int = 8,
) -> EncodeResult:
    """Fast-path: decode an already-encoded .bin bitstream via DecoderApp to evaluate additional AI models."""
    rec_yuv_path.parent.mkdir(parents=True, exist_ok=True)
    dec_cmd = [
        str(decoder_bin),
        "-b", str(bin_path),
        "-o", str(rec_yuv_path),
        f"--OutputBitDepth={int(bit_depth)}",
    ]
    proc = subprocess.run(dec_cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines()[-20:])
        raise RuntimeError(f"DecoderApp reuse failed (rc={proc.returncode}) for {bin_path}:\n{tail}")
    if not rec_yuv_path.is_file() or rec_yuv_path.stat().st_size == 0:
        raise RuntimeError(f"DecoderApp produced missing/empty YUV: {rec_yuv_path}")

    bin_bytes = os.path.getsize(bin_path)
    bpp = compute_bpp(bin_bytes, width, height, num_frames)
    return EncodeResult(
        sequence_id=sequence_id,
        mode=mode,
        variant_key=variant_key,
        qp=qp,
        bin_path=bin_path,
        rec_yuv_path=rec_yuv_path,
        rec_chroma_format=rec_chroma_format,
        bin_bytes=bin_bytes,
        bpp=bpp,
        enc_time_sec=float(cached_enc_time_sec),
        vtm_reported_time_sec=None,
        command=dec_cmd,
    )
