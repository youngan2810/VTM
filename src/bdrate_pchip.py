"""PCHIP-based BD-Rate computation strictly separated by coding mode (AI / LD / RA)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


def compute_bdrate_pchip(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
    min_points: int = 4,
) -> float:
    """Compute BD-Rate (%) using PCHIP interpolation of log10(rate) vs metric (mAP or PSNR).

    Negative value means the test variant uses LESS bitrate at equal accuracy/quality.
    Positive value means the test variant uses MORE bitrate at equal accuracy/quality.
    """
    ra = np.asarray(rate_anchor, dtype=np.float64)
    ma = np.asarray(metric_anchor, dtype=np.float64)
    rt = np.asarray(rate_test, dtype=np.float64)
    mt = np.asarray(metric_test, dtype=np.float64)

    mask_a = np.isfinite(ra) & np.isfinite(ma) & (ra > 0)
    mask_t = np.isfinite(rt) & np.isfinite(mt) & (rt > 0)
    ra, ma = ra[mask_a], ma[mask_a]
    rt, mt = rt[mask_t], mt[mask_t]

    if len(ra) < min_points or len(rt) < min_points:
        return float("nan")

    def _prepare(rates: np.ndarray, metrics: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Sort by ascending bitrate FIRST (QP high -> QP low) so noisy real detector
        # fluctuations at high bitrate never invert rate ordering.
        order = np.argsort(rates, kind="mergesort")
        r_sorted = rates[order]
        m_sorted = metrics[order]

        # Average duplicate bitrates if any
        uniq_r: List[float] = []
        uniq_m: List[float] = []
        i = 0
        n = len(r_sorted)
        while i < n:
            j = i + 1
            while j < n and abs(r_sorted[j] - r_sorted[i]) <= 1e-12:
                j += 1
            uniq_r.append(float(np.mean(r_sorted[i:j])))
            uniq_m.append(float(np.mean(m_sorted[i:j])))
            i = j

        # Keep Pareto-efficient strictly increasing metric frontier as rate increases
        pareto_m: List[float] = []
        pareto_lr: List[float] = []
        for r_val, m_val in zip(uniq_r, uniq_m):
            if not pareto_m or m_val > pareto_m[-1] + 1e-12:
                pareto_m.append(m_val)
                pareto_lr.append(float(np.log10(r_val)))

        return np.asarray(pareto_m, dtype=np.float64), np.asarray(pareto_lr, dtype=np.float64)

    ma_u, lra_u = _prepare(ra, ma)
    mt_u, lrt_u = _prepare(rt, mt)

    if len(ma_u) < 2 or len(mt_u) < 2:
        return float("nan")

    low = max(float(ma_u[0]), float(mt_u[0]))
    high = min(float(ma_u[-1]), float(mt_u[-1]))
    if high <= low + 1e-12:
        return float("nan")

    p_anchor = PchipInterpolator(ma_u, lra_u, extrapolate=False)
    p_test = PchipInterpolator(mt_u, lrt_u, extrapolate=False)

    int_anchor = float(p_anchor.integrate(low, high))
    int_test = float(p_test.integrate(low, high))
    avg_diff = (int_test - int_anchor) / (high - low)
    return float((10.0 ** avg_diff - 1.0) * 100.0)


def compute_mode_summary(
    df_mode: pd.DataFrame,
    anchor_label: str,
    model_name: str,
    variant_order: Sequence[str],
    min_points: int = 4,
) -> pd.DataFrame:
    """Compute per-variant macro-averaged BD-Rate, ΔPSNR, ΔAP_S, and Enc Time (%) for ONE mode.

    Raises ValueError if df_mode mixes multiple Config modes (AI / LD / RA).
    """
    if df_mode.empty:
        return pd.DataFrame()

    unique_modes = df_mode["Config"].dropna().unique().tolist()
    if len(unique_modes) != 1:
        raise ValueError(
            f"Refusing to mix coding modes in BD-Rate calculation! Got Config values: {unique_modes}"
        )
    mode_name = str(unique_modes[0])

    sub = df_mode[df_mode["Model"] == model_name].copy()
    if sub.empty:
        return pd.DataFrame()

    for col in ("QP", "Bitrate (bpp)", "Enc Time (s)", "PSNR (dB)", "mAP", "AP_S (vật nhỏ)"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    anchor_df = sub[sub["Biến thể thành phần"] == anchor_label]
    if anchor_df.empty:
        return pd.DataFrame()

    sequences = sorted(sub["Sequence"].unique().tolist())
    rows: List[Dict[str, object]] = []

    for var_label in variant_order:
        if var_label == anchor_label:
            rows.append({
                "Config": mode_name,
                "Model": model_name,
                "Biến thể thành phần": var_label,
                "BD-Rate (%)": 0.0,
                "BD-Rate PSNR (%)": 0.0,
                "ΔPSNR (dB)": 0.0,
                "ΔAP_S": 0.0,
                "ΔmAP": 0.0,
                "Enc Time (%)": 100.0,
                "Num Sequences": int(anchor_df["Sequence"].nunique()),
            })
            continue

        var_df = sub[sub["Biến thể thành phần"] == var_label]
        if var_df.empty:
            continue

        bdr_list: List[float] = []
        bdr_psnr_list: List[float] = []
        dpsnr_list: List[float] = []
        daps_list: List[float] = []
        dmap_list: List[float] = []
        etime_pct_list: List[float] = []

        for seq in sequences:
            a_seq = anchor_df[anchor_df["Sequence"] == seq].sort_values("QP")
            v_seq = var_df[var_df["Sequence"] == seq].sort_values("QP")
            if a_seq.empty or v_seq.empty:
                continue

            bdr = compute_bdrate_pchip(
                a_seq["Bitrate (bpp)"].to_numpy(),
                a_seq["mAP"].to_numpy(),
                v_seq["Bitrate (bpp)"].to_numpy(),
                v_seq["mAP"].to_numpy(),
                min_points=min_points,
            )
            if np.isfinite(bdr):
                bdr_list.append(bdr)

            bdr_p = compute_bdrate_pchip(
                a_seq["Bitrate (bpp)"].to_numpy(),
                a_seq["PSNR (dB)"].to_numpy(),
                v_seq["Bitrate (bpp)"].to_numpy(),
                v_seq["PSNR (dB)"].to_numpy(),
                min_points=min_points,
            )
            if np.isfinite(bdr_p):
                bdr_psnr_list.append(bdr_p)

            merged = pd.merge(
                a_seq[["QP", "PSNR (dB)", "mAP", "AP_S (vật nhỏ)", "Enc Time (s)"]],
                v_seq[["QP", "PSNR (dB)", "mAP", "AP_S (vật nhỏ)", "Enc Time (s)"]],
                on="QP",
                suffixes=("_a", "_v"),
            )
            if not merged.empty:
                dpsnr_val = float((merged["PSNR (dB)_v"] - merged["PSNR (dB)_a"]).mean())
                daps_val = float((merged["AP_S (vật nhỏ)_v"] - merged["AP_S (vật nhỏ)_a"]).mean())
                dmap_val = float((merged["mAP_v"] - merged["mAP_a"]).mean())
                if np.isfinite(dpsnr_val):
                    dpsnr_list.append(dpsnr_val)
                if np.isfinite(daps_val):
                    daps_list.append(daps_val)
                if np.isfinite(dmap_val):
                    dmap_list.append(dmap_val)
                valid_t = merged["Enc Time (s)_a"] > 0
                if valid_t.any():
                    ratio = (merged.loc[valid_t, "Enc Time (s)_v"] / merged.loc[valid_t, "Enc Time (s)_a"]) * 100.0
                    et_val = float(ratio.mean())
                    if np.isfinite(et_val):
                        etime_pct_list.append(et_val)

        rows.append({
            "Config": mode_name,
            "Model": model_name,
            "Biến thể thành phần": var_label,
            "BD-Rate (%)": float(np.mean(bdr_list)) if bdr_list else float("nan"),
            "BD-Rate PSNR (%)": float(np.mean(bdr_psnr_list)) if bdr_psnr_list else float("nan"),
            "ΔPSNR (dB)": float(np.mean(dpsnr_list)) if dpsnr_list else float("nan"),
            "ΔAP_S": float(np.mean(daps_list)) if daps_list else float("nan"),
            "ΔmAP": float(np.mean(dmap_list)) if dmap_list else float("nan"),
            "Enc Time (%)": float(np.mean(etime_pct_list)) if etime_pct_list else float("nan"),
            "Num Sequences": len(bdr_list),
        })

    return pd.DataFrame(rows)
