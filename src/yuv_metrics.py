"""Streaming YUV 4:2:0 / 4:0:0 reader, BT.709/BT.601 RGB converter, and PSNR-Y metric."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


def _plane_dtype(bit_depth: int) -> np.dtype:
    return np.uint8 if bit_depth <= 8 else np.uint16


def iter_yuv_frames(
    path: str | Path,
    width: int,
    height: int,
    num_frames: int,
    chroma_format: int = 420,
    bit_depth: int = 8,
) -> Iterator[Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
    """Yield `(Y, U, V)` planes frame-by-frame to keep RAM usage low on 1080p/2K videos."""
    if chroma_format not in (400, 420):
        raise ValueError(f"Unsupported chroma_format={chroma_format}. Expected 420 or 400.")
    if chroma_format == 420 and (width % 2 != 0 or height % 2 != 0):
        raise ValueError(f"YUV 4:2:0 requires even dimensions, got {width}x{height}.")

    dtype = _plane_dtype(bit_depth)
    itemsize = np.dtype(dtype).itemsize
    y_count = width * height
    uv_w, uv_h = width // 2, height // 2
    uv_count = (uv_w * uv_h) if chroma_format == 420 else 0
    frame_bytes = (y_count + 2 * uv_count) * itemsize

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"YUV file not found: {path}")

    with open(path, "rb") as fh:
        for idx in range(num_frames):
            raw = fh.read(frame_bytes)
            if len(raw) < frame_bytes:
                raise EOFError(
                    f"Unexpected EOF in {path} at frame {idx}/{num_frames}: "
                    f"read {len(raw)} bytes, expected {frame_bytes} bytes."
                )
            y = np.frombuffer(raw, dtype=dtype, count=y_count, offset=0).reshape((height, width)).copy()
            if chroma_format == 420:
                u_off = y_count * itemsize
                v_off = (y_count + uv_count) * itemsize
                u = np.frombuffer(raw, dtype=dtype, count=uv_count, offset=u_off).reshape((uv_h, uv_w)).copy()
                v = np.frombuffer(raw, dtype=dtype, count=uv_count, offset=v_off).reshape((uv_h, uv_w)).copy()
            else:
                u, v = None, None
            yield y, u, v


def write_yuv_frames(
    path: str | Path,
    frames: Iterator[Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] | list,
    chroma_format: int = 420,
) -> None:
    """Write `(Y, U, V)` planes to a raw planar YUV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        for y, u, v in frames:
            fh.write(np.ascontiguousarray(y).tobytes())
            if chroma_format == 420:
                if u is None or v is None:
                    raise ValueError("U and V planes are required when chroma_format=420.")
                fh.write(np.ascontiguousarray(u).tobytes())
                fh.write(np.ascontiguousarray(v).tobytes())


def extract_y_plane_yuv400(
    src_yuv_420: str | Path,
    dst_yuv_400: str | Path,
    width: int,
    height: int,
    num_frames: int,
    bit_depth: int = 8,
) -> Path:
    """Stream the Y (luma) plane from a 4:2:0 YUV file into a temporary 4:0:0 monochrome file."""
    dst = Path(dst_yuv_400)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as out_fh:
        for y, _, _ in iter_yuv_frames(
            src_yuv_420,
            width=width,
            height=height,
            num_frames=num_frames,
            chroma_format=420,
            bit_depth=bit_depth,
        ):
            out_fh.write(np.ascontiguousarray(y).tobytes())
    return dst


def yuv400_to_rgb(y: np.ndarray, bit_depth: int = 8) -> np.ndarray:
    """Convert a luma-only (4:0:0) frame to 8-bit 3-channel RGB `(H, W, 3)`."""
    if bit_depth > 8:
        shift = bit_depth - 8
        y8 = np.clip(y >> shift, 0, 255).astype(np.uint8)
    else:
        y8 = y.astype(np.uint8, copy=False)
    return np.stack([y8, y8, y8], axis=-1)


def yuv420_to_rgb(
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    use_bt709: bool = True,
    bit_depth: int = 8,
) -> np.ndarray:
    """Convert planar limited-range YUV 4:2:0 to uint8 RGB `(H, W, 3)`."""
    h, w = y.shape
    scale = float(1 << (bit_depth - 8)) if bit_depth > 8 else 1.0

    y_f = y.astype(np.float32) / scale
    u_up = cv2.resize(u.astype(np.float32) / scale, (w, h), interpolation=cv2.INTER_LINEAR)
    v_up = cv2.resize(v.astype(np.float32) / scale, (w, h), interpolation=cv2.INTER_LINEAR)

    c = y_f - 16.0
    d = u_up - 128.0
    e = v_up - 128.0

    if use_bt709:
        # ITU-R BT.709 limited-range YCbCr -> RGB
        r = 1.16438356 * c + 1.79274107 * e
        g = 1.16438356 * c - 0.21324861 * d - 0.53290933 * e
        b = 1.16438356 * c + 2.11240179 * d
    else:
        # ITU-R BT.601 limited-range YCbCr -> RGB
        r = 1.16438356 * c + 1.59602678 * e
        g = 1.16438356 * c - 0.39176229 * d - 0.81296765 * e
        b = 1.16438356 * c + 2.01723214 * d

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def yuv_frame_to_rgb(
    y: np.ndarray,
    u: Optional[np.ndarray],
    v: Optional[np.ndarray],
    chroma_format: int,
    bit_depth: int = 8,
    bt709_min_height: int = 720,
) -> np.ndarray:
    """Dispatch YUV 4:2:0 or 4:0:0 conversion to uint8 RGB."""
    if chroma_format == 400 or u is None or v is None:
        return yuv400_to_rgb(y, bit_depth=bit_depth)
    return yuv420_to_rgb(y, u, v, use_bt709=(y.shape[0] >= bt709_min_height), bit_depth=bit_depth)


def compute_psnr_y(
    orig_yuv_path: str | Path,
    rec_yuv_path: str | Path,
    width: int,
    height: int,
    num_frames: int,
    orig_chroma: int = 420,
    rec_chroma: int = 420,
    bit_depth: int = 8,
) -> float:
    """Compute mean per-frame PSNR-Y (dB) between original and reconstructed YUV files."""
    max_val = float((1 << bit_depth) - 1)
    max_sq = max_val * max_val
    psnrs = []

    orig_it = iter_yuv_frames(orig_yuv_path, width, height, num_frames, chroma_format=orig_chroma, bit_depth=bit_depth)
    rec_it = iter_yuv_frames(rec_yuv_path, width, height, num_frames, chroma_format=rec_chroma, bit_depth=bit_depth)

    for (yo, _, _), (yr, _, _) in zip(orig_it, rec_it):
        diff = yo.astype(np.float64) - yr.astype(np.float64)
        mse = float(np.mean(diff * diff))
        if mse <= 1e-12:
            psnrs.append(99.99)
        else:
            psnrs.append(10.0 * math.log10(max_sq / mse))

    if len(psnrs) != num_frames:
        raise RuntimeError(f"Expected {num_frames} frames for PSNR-Y, got {len(psnrs)}.")
    return float(np.mean(psnrs))
