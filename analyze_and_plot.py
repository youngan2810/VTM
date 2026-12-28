#!/usr/bin/env python3
"""Analyze ket_qua_chi_tiet.csv and export Tables 2, 2b, 2c (Excel) + 3 PNG charts (300 dpi).

Strictly follows Section 5 of Thuc_Nghiem_VCM_Standard_Codec.pdf:
  - bang_tong_hop_bd_rate.xlsx:
      1. Bang_2_Tong_Hop         (all variants, separate BD-Rate columns for AI / LD / RA)
      2. Bang_2b_Doi_Chung_Model (RA cross-check: Faster R-CNN, YOLOv8x, RT-DETR)
      3. Bang_2c_Theo_QP         (RA + Faster R-CNN, QP 22-47 sensitivity & knee point)
      4. Chi_Tiet_Theo_Che_Do    (full per-mode breakdown for auditing)
  - 3 publication-quality PNG charts (300 dpi):
      1. Bieu_do_1_Rate_Accuracy_PSNR.png
      2. Bieu_do_2_BDRate_vs_EncTime.png
      3. Bieu_do_3_QP_Knee_Point.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import yaml

BENCH_ROOT = Path(__file__).resolve().parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from src.bdrate_pchip import compute_bdrate_pchip, compute_mode_summary


def _setup_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
    })


def _fmt_pct(val: float, plus: bool = True) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:+.2f}%" if plus else f"{val:.1f}%"


def _fmt_num(val: float, digits: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:+.{digits}f}"


def _classify_vcm_impact(
    bdr_ra: float,
    bdr_ai: float,
    bdr_ld: float,
    is_anchor: bool,
    variant_key: str = "",
) -> str:
    if is_anchor:
        return "Mốc chuẩn"
    vals = [v for v in (bdr_ra, bdr_ai, bdr_ld) if np.isfinite(v)]
    if not vals:
        return "Chưa có dữ liệu"
    primary = bdr_ra if np.isfinite(bdr_ra) else vals[0]
    if variant_key == "qpa_on":
        if primary <= -2.0:
            return "Bật có lợi rõ cho VCM (giảm bitrate)"
        if primary <= -0.5:
            return "Bật hơi có lợi cho VCM"
        if primary >= 2.0:
            return "Bật gây hại rõ cho VCM (nên giữ tắt)"
        if primary >= 0.5:
            return "Bật hơi bất lợi cho VCM"
        return "Ảnh hưởng trung tính (~0%)"
    if variant_key in ("scaling_hvs", "intraperiod_64", "ctu_64", "chroma_drop"):
        if primary <= -2.0:
            return "Có lợi rõ cho VCM (giảm bitrate)"
        if primary <= -0.5:
            return "Hơi có lợi cho VCM (giảm bitrate)"
        if primary >= 2.0:
            return "Bất lợi rõ cho VCM (nên giữ mặc định)"
        if primary >= 0.5:
            return "Hơi bất lợi cho VCM"
        return "Ảnh hưởng trung tính (~0%)"
    if primary <= -2.0:
        return "Gây hại mạnh cho VCM (tắt có lợi rõ)"
    if primary <= -0.5:
        return "Hơi bất lợi cho VCM (giảm bitrate khi tắt)"
    if primary >= 2.0:
        return "Hữu ích rõ cho VCM (nên giữ bật)"
    if primary >= 0.5:
        return "Hơi có ích cho VCM"
    return "Ảnh hưởng trung tính (~0%)"


def _classify_consistency(vals: Sequence[float]) -> str:
    valid = [float(v) for v in vals if np.isfinite(v)]
    if len(valid) < 2:
        return "Chưa đủ model đối chứng"
    all_neg = all(v < -0.3 for v in valid)
    all_pos = all(v > 0.3 for v in valid)
    all_neu = all(abs(v) <= 0.5 for v in valid)
    std = float(np.std(valid))
    if all_neu:
        return "Nhất quán (đều trung tính)"
    if (all_neg or all_pos) and std <= 2.0:
        return "Nhất quán cao (cùng chiều)"
    if all_neg or all_pos:
        return "Cùng chiều (khác biên độ)"
    return "Phân hóa theo kiến trúc model"


def _detect_knee_qp(qps: Sequence[int], values: Sequence[float]) -> Optional[int]:
    """Detect QP where accuracy starts dropping steepest (maximum negative drop per step)."""
    if len(qps) < 3:
        return None
    drops = []
    for i in range(1, len(qps)):
        dq = max(1, qps[i] - qps[i - 1])
        slope = (values[i] - values[i - 1]) / dq
        drops.append((slope, qps[i]))
    drops.sort(key=lambda x: x[0])
    return int(drops[0][1]) if drops[0][0] < 0 else None


def _build_table_2(
    summaries_by_mode: Dict[str, pd.DataFrame],
    variants: List[dict],
    anchor_label: str,
) -> pd.DataFrame:
    ref_mode = "RA" if "RA" in summaries_by_mode and not summaries_by_mode["RA"].empty else next(
        (m for m in ("AI", "LD") if m in summaries_by_mode and not summaries_by_mode[m].empty),
        None,
    )

    def _lookup(mode: str, var_label: str, col: str) -> float:
        df_m = summaries_by_mode.get(mode)
        if df_m is None or df_m.empty:
            return float("nan")
        hit = df_m[df_m["Biến thể thành phần"] == var_label]
        if hit.empty:
            return float("nan")
        return float(hit.iloc[0][col])

    rows = []
    for v in variants:
        label = v["label"]
        is_anchor = bool(v.get("is_anchor", False))
        bdr_ai = 0.0 if is_anchor else _lookup("AI", label, "BD-Rate (%)")
        bdr_ld = 0.0 if is_anchor else _lookup("LD", label, "BD-Rate (%)")
        bdr_ra = 0.0 if is_anchor else _lookup("RA", label, "BD-Rate (%)")

        # Mark N/A explicitly when variant does not apply to a mode (e.g., Affine/IntraPeriod64 in AI)
        v_modes = [m.upper() for m in v["modes"]]
        ai_str = "N/A" if "AI" not in v_modes else _fmt_pct(bdr_ai)
        ld_str = "N/A" if "LD" not in v_modes else _fmt_pct(bdr_ld)
        ra_str = "N/A" if "RA" not in v_modes else _fmt_pct(bdr_ra)

        dpsnr = 0.0 if is_anchor else (_lookup(ref_mode, label, "ΔPSNR (dB)") if ref_mode else float("nan"))
        daps = 0.0 if is_anchor else (_lookup(ref_mode, label, "ΔAP_S") if ref_mode else float("nan"))
        etime = 100.0 if is_anchor else (_lookup(ref_mode, label, "Enc Time (%)") if ref_mode else float("nan"))

        rows.append({
            "Thành phần thay đổi": label,
            "BD-Rate AI (%)": ai_str,
            "BD-Rate LD (%)": ld_str,
            "BD-Rate RA (%)": ra_str,
            "ΔPSNR (dB)": "0.00" if is_anchor else _fmt_num(dpsnr, digits=2),
            "ΔAP_S (vật nhỏ)": "0.000" if is_anchor else _fmt_num(daps, digits=3),
            "Thời gian nén (% vs. Anchor)": "100.0%" if is_anchor else _fmt_pct(etime, plus=False),
            "Kết luận tác động lên VCM": _classify_vcm_impact(bdr_ra, bdr_ai, bdr_ld, is_anchor, variant_key=v["key"]),
        })
    return pd.DataFrame(rows)


def _build_table_2b(
    df_ra: pd.DataFrame,
    variants: List[dict],
    anchor_label: str,
    model_names: Sequence[str],
    min_points: int = 4,
) -> pd.DataFrame:
    variant_order = [v["label"] for v in variants]
    summaries = {}
    for mname in model_names:
        if not df_ra.empty and (df_ra["Model"] == mname).any():
            summaries[mname] = compute_mode_summary(df_ra, anchor_label, mname, variant_order, min_points=min_points)
        else:
            summaries[mname] = pd.DataFrame()

    t2b_variants = [v for v in variants if v.get("in_table_2b", False)]
    rows = []
    for v in t2b_variants:
        label = v["label"]
        is_anchor = bool(v.get("is_anchor", False))
        vals = []
        row: Dict[str, str] = {"Thành phần thay đổi": label}
        for mname in model_names:
            col_name = f"BD-Rate {mname} (%)"
            if is_anchor:
                row[col_name] = "0.00%"
                vals.append(0.0)
            else:
                df_s = summaries[mname]
                hit = df_s[df_s["Biến thể thành phần"] == label] if not df_s.empty else pd.DataFrame()
                val = float(hit.iloc[0]["BD-Rate (%)"]) if not hit.empty else float("nan")
                row[col_name] = _fmt_pct(val)
                vals.append(val)
        row["Mức độ nhất quán giữa các model"] = (
            "Tuyệt đối (Mốc tham chiếu)" if is_anchor else _classify_consistency(vals)
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _build_table_2c(
    df_ra: pd.DataFrame,
    variants: List[dict],
    anchor_label: str,
    primary_model: str,
    qps: Sequence[int],
) -> pd.DataFrame:
    qps_sorted = sorted(int(q) for q in qps)
    sub = df_ra[df_ra["Model"] == primary_model].copy() if not df_ra.empty else pd.DataFrame()
    if not sub.empty:
        for col in ("QP", "mAP", "AP_S (vật nhỏ)", "PSNR (dB)"):
            sub[col] = pd.to_numeric(sub[col], errors="coerce")

    anchor_by_qp: Dict[int, Tuple[float, float]] = {}
    if not sub.empty:
        a_df = sub[sub["Biến thể thành phần"] == anchor_label]
        for q in qps_sorted:
            gq = a_df[a_df["QP"] == q]
            if not gq.empty:
                anchor_by_qp[q] = (float(gq["mAP"].mean()), float(gq["AP_S (vật nhỏ)"].mean()))

    t2c_variants = [v for v in variants if v.get("in_table_2c", False)]
    rows = []
    for v in t2c_variants:
        label = v["label"]
        is_anchor = bool(v.get("is_anchor", False))
        row: Dict[str, str] = {"Thành phần thay đổi": label}
        series_map: List[float] = []
        valid_qps: List[int] = []

        for q in qps_sorted:
            col = f"QP {q}"
            if sub.empty:
                row[col] = "N/A"
                continue
            gq = sub[(sub["Biến thể thành phần"] == label) & (sub["QP"] == q)]
            if gq.empty:
                row[col] = "N/A"
                continue
            m_val = float(gq["mAP"].mean())
            aps_val = float(gq["AP_S (vật nhỏ)"].mean())
            if is_anchor:
                aps_txt = f"{aps_val:.3f}" if np.isfinite(aps_val) else "N/A"
                row[col] = f"{m_val:.3f} / {aps_txt}"
                series_map.append(m_val)
                valid_qps.append(q)
            elif q in anchor_by_qp:
                dm = m_val - anchor_by_qp[q][0]
                da = aps_val - anchor_by_qp[q][1]
                da_txt = f"{da:+.3f}" if np.isfinite(da) else "N/A"
                row[col] = f"{dm:+.3f} / {da_txt}"
                series_map.append(dm)
                valid_qps.append(q)
            else:
                row[col] = "N/A"

        if is_anchor:
            knee = _detect_knee_qp(valid_qps, series_map)
            row["Nhận xét ngưỡng gãy / vùng nhạy QP"] = (
                f"Ngưỡng gãy mAP mạnh nhất tại QP {knee}" if knee is not None else "Chưa đủ điểm QP"
            )
        elif series_map:
            idx_max = int(np.argmax(np.abs(series_map)))
            peak_q = valid_qps[idx_max]
            peak_dm = series_map[idx_max]
            regime = "QP thấp" if peak_q <= 27 else ("QP trung bình" if peak_q <= 37 else "QP cao")
            direction = "tăng" if peak_dm > 0 else "giảm"
            row["Nhận xét ngưỡng gãy / vùng nhạy QP"] = (
                f"Nhạy nhất ở {regime} (QP {peak_q}: ΔmAP {peak_dm:+.3f}, {direction})"
            )
        else:
            row["Nhận xét ngưỡng gãy / vùng nhạy QP"] = "Chưa có dữ liệu"
        rows.append(row)
    return pd.DataFrame(rows)


def _style_worksheet(ws, header_fill_hex: str = "1F4E78") -> None:
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill("solid", fgColor=header_fill_hex)
    header_font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="0F172A")
    alt_fill = PatternFill("solid", fgColor="F8FAFC")

    ws.views.sheetView[0].showGridLines = True
    for col_idx, cell in enumerate(ws[1], start=1):
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 30

    for row_idx in range(2, ws.max_row + 1):
        is_alt = (row_idx % 2 == 1)
        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = Font(name="Calibri", size=10, bold=(row_idx == 2), color="0F172A")
            cell.border = border
            if row_idx == 2:
                cell.fill = PatternFill("solid", fgColor="E2E8F0")
            elif is_alt:
                cell.fill = alt_fill
            cell.alignment = Alignment(
                horizontal="left" if col_idx in (1, ws.max_column) else "center",
                vertical="center",
                wrap_text=True,
            )
        ws.row_dimensions[row_idx].height = 22

    # Auto-fit column widths nicely
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 13), 42)
    ws.freeze_panes = "B2"


def _export_excel(
    xlsx_path: Path,
    tbl2: pd.DataFrame,
    tbl2b: pd.DataFrame,
    tbl2c: pd.DataFrame,
    tbl_detail: pd.DataFrame,
) -> None:
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        tbl2.to_excel(writer, sheet_name="Bang_2_Tong_Hop", index=False)
        tbl2b.to_excel(writer, sheet_name="Bang_2b_Doi_Chung_Model", index=False)
        tbl2c.to_excel(writer, sheet_name="Bang_2c_Theo_QP", index=False)
        tbl_detail.to_excel(writer, sheet_name="Chi_Tiet_Theo_Che_Do", index=False)

        _style_worksheet(writer.sheets["Bang_2_Tong_Hop"], "1F4E78")
        _style_worksheet(writer.sheets["Bang_2b_Doi_Chung_Model"], "2C5E4F")
        _style_worksheet(writer.sheets["Bang_2c_Theo_QP"], "5B3E78")
        _style_worksheet(writer.sheets["Chi_Tiet_Theo_Che_Do"], "334155")


def _plot_1_rate_curves(
    df_ref: pd.DataFrame,
    mode_name: str,
    primary_model: str,
    variants: List[dict],
    out_path: Path,
) -> None:
    sub = df_ref[df_ref["Model"] == primary_model].copy()
    if sub.empty:
        return
    for col in ("QP", "Bitrate (bpp)", "mAP", "PSNR (dB)"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    featured_keys = ["anchor", "no_sao_alf", "no_dbf", "scaling_hvs", "chroma_drop", "mtt_depth_1", "qpa_on"]
    featured = [v for v in variants if v["key"] in featured_keys]
    palette = ["#0F172A", "#0284C7", "#DC2626", "#D97706", "#16A34A", "#7C3AED", "#EC4899"]
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2))
    for i, v in enumerate(featured):
        gv = sub[sub["Biến thể thành phần"] == v["label"]]
        if gv.empty:
            continue
        agg = gv.groupby("QP", as_index=False)[["Bitrate (bpp)", "mAP", "PSNR (dB)"]].mean().sort_values("Bitrate (bpp)")
        lw = 2.4 if v.get("is_anchor") else 1.7
        ls = "-" if v.get("is_anchor") else ("--" if i % 2 == 0 else "-.")
        ax1.plot(
            agg["Bitrate (bpp)"], agg["mAP"],
            color=palette[i % len(palette)], marker=markers[i % len(markers)],
            linewidth=lw, linestyle=ls, markersize=5.5, label=v["short_label"],
        )
        ax2.plot(
            agg["Bitrate (bpp)"], agg["PSNR (dB)"],
            color=palette[i % len(palette)], marker=markers[i % len(markers)],
            linewidth=lw, linestyle=ls, markersize=5.5, label=v["short_label"],
        )

    ax1.set_title(f"Rate – Accuracy (mAP) [{mode_name} | {primary_model}]")
    ax1.set_xlabel("Bitrate (bpp)")
    ax1.set_ylabel("mAP@0.5:0.95")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    ax2.set_title(f"Rate – PSNR-Y [{mode_name} | Thị giác người]")
    ax2.set_xlabel("Bitrate (bpp)")
    ax2.set_ylabel("PSNR-Y (dB)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Biểu đồ 1 — Đường cong Rate–Accuracy và Rate–PSNR (QP 22–47)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _repel_label_positions(points: List[Tuple[float, float, str]], x_span: float, y_span: float) -> List[Tuple[float, float]]:
    """Simple deterministic label-offset repeller to avoid overlapping text annotations."""
    sx = max(x_span, 1e-6)
    sy = max(y_span, 1e-6)
    # Initial offset slightly above-right in normalized coords
    pos = [[x / sx + 0.012, y / sy + 0.018] for x, y, _ in points]
    min_dx, min_dy = 0.14, 0.068

    for _ in range(180):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                dx = pos[i][0] - pos[j][0]
                dy = pos[i][1] - pos[j][1]
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    push_y = (min_dy - abs(dy)) * 0.35 + 0.004
                    push_x = (min_dx - abs(dx)) * 0.06
                    sgn_y = 1.0 if dy >= 0 else -1.0
                    sgn_x = 1.0 if dx >= 0 else -1.0
                    pos[i][1] += sgn_y * push_y
                    pos[j][1] -= sgn_y * push_y
                    pos[i][0] += sgn_x * push_x
                    pos[j][0] -= sgn_x * push_x
                    moved = True
        if not moved:
            break
    return [(px * sx, py * sy) for px, py in pos]


def _plot_2_bdrate_vs_time(
    summary_df: pd.DataFrame,
    mode_name: str,
    primary_model: str,
    variants: List[dict],
    out_path: Path,
) -> None:
    if summary_df.empty:
        return
    short_map = {v["label"]: v["short_label"] for v in variants}
    group_map = {v["label"]: v["group"] for v in variants}
    group_colors = {
        "Anchor": "#0F172A",
        "ILF": "#0284C7",
        "Transform": "#D97706",
        "Chroma": "#16A34A",
        "GOP": "#64748B",
        "Heavy": "#7C3AED",
        "Partition": "#DC2626",
        "QPA": "#EC4899",
    }

    valid = summary_df.dropna(subset=["BD-Rate (%)", "Enc Time (%)"]).copy()
    if valid.empty:
        return

    xs = valid["Enc Time (%)"].to_numpy(dtype=float)
    ys = valid["BD-Rate (%)"].to_numpy(dtype=float)
    labels = [short_map.get(lbl, lbl) for lbl in valid["Biến thể thành phần"]]
    groups = [group_map.get(lbl, "Other") for lbl in valid["Biến thể thành phần"]]

    x_min = min(float(xs.min()) - 10.0, 20.0)
    x_max = max(float(xs.max()) + 16.0, 118.0)
    y_min = min(float(ys.min()) - 4.2, -5.0)
    y_max = max(float(ys.max()) + 4.5, 5.0)

    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    # Highlight win-win quadrant (faster encode AND negative BD-Rate)
    ax.axvspan(x_min, 100.0, ymin=0.0, ymax=(0.0 - y_min) / max(1e-6, y_max - y_min), color="#DCFCE7", alpha=0.45, zorder=0)
    ax.axhline(0.0, color="#334155", linewidth=1.2, linestyle="--", zorder=1)
    ax.axvline(100.0, color="#334155", linewidth=1.2, linestyle="--", zorder=1)

    pts_for_labels = list(zip(xs.tolist(), ys.tolist(), labels))
    lbl_pos = _repel_label_positions(pts_for_labels, x_max - x_min, y_max - y_min)

    seen_groups = set()
    for (x, y, lbl), g, (lx, ly) in zip(pts_for_labels, groups, lbl_pos):
        col = group_colors.get(g, "#475569")
        leg_lbl = g if g not in seen_groups else None
        seen_groups.add(g)
        size = 110 if g == "Anchor" else 72
        marker = "*" if g == "Anchor" else "o"
        ax.scatter([x], [y], color=col, s=size, marker=marker, edgecolor="white", linewidth=0.9, zorder=3, label=leg_lbl)
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=(min(max(lx, x_min + 2), x_max - 2), min(max(ly, y_min + 1.2), y_max - 1.2)),
            fontsize=8.2,
            color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=1, shrinkB=4),
            zorder=4,
        )

    ax.text(
        x_min + 2.0, y_min + 0.9,
        "Vùng tối ưu: Nhanh hơn & Giảm bitrate (BD-Rate < 0%)",
        fontsize=8.5, color="#166534", fontweight="bold", alpha=0.9,
    )
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Thời gian nén (% so với Anchor VTM-23.0 = 100%)")
    ax.set_ylabel("BD-Rate (%) — âm là tốt cho VCM")
    ax.set_title(f"Biểu đồ 2 — Đánh đổi BD-Rate (%) theo Thời gian nén (%) [{mode_name} | {primary_model}]")
    ax.legend(
        title="Nhóm thành phần",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        borderaxespad=0.0,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_3_qp_sensitivity(
    df_ref: pd.DataFrame,
    mode_name: str,
    primary_model: str,
    variants: List[dict],
    anchor_label: str,
    out_path: Path,
) -> None:
    sub = df_ref[df_ref["Model"] == primary_model].copy()
    if sub.empty:
        return
    for col in ("QP", "mAP", "AP_S (vật nhỏ)", "PSNR (dB)"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    a_agg = (
        sub[sub["Biến thể thành phần"] == anchor_label]
        .groupby("QP", as_index=False)[["mAP", "AP_S (vật nhỏ)", "PSNR (dB)"]]
        .mean()
        .sort_values("QP")
    )
    if a_agg.empty:
        return

    qps = a_agg["QP"].to_numpy(dtype=int)
    knee_qp = _detect_knee_qp(qps.tolist(), a_agg["mAP"].to_numpy(dtype=float).tolist())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 7.2), sharex=True)

    l1, = ax1.plot(qps, a_agg["mAP"], "-o", color="#0F172A", lw=2.3, ms=6.2, label="Anchor mAP@0.5:0.95")
    l2, = ax1.plot(qps, a_agg["AP_S (vật nhỏ)"], "--s", color="#0284C7", lw=2.0, ms=5.8, label="Anchor AP_S (vật nhỏ)")
    ax1.set_ylabel("Độ chính xác máy (mAP / AP_S)")
    ax1_r = ax1.twinx()
    l3, = ax1_r.plot(qps, a_agg["PSNR (dB)"], ":^", color="#DC2626", lw=1.9, ms=5.8, label="Anchor PSNR-Y (dB)")
    ax1_r.set_ylabel("PSNR-Y (dB)", color="#DC2626")
    ax1_r.tick_params(axis="y", labelcolor="#DC2626")
    ax1_r.spines["top"].set_visible(False)

    if knee_qp is not None:
        ax1.axvline(knee_qp, color="#B45309", linestyle="--", lw=1.4, alpha=0.85)
        ax1.text(
            knee_qp + 0.35, float(a_agg["mAP"].max()) * 0.96,
            f"Ngưỡng gãy (QP {knee_qp})",
            fontsize=8.5, color="#B45309", fontweight="bold",
        )
        ax2.axvline(knee_qp, color="#B45309", linestyle="--", lw=1.4, alpha=0.65)

    ax1.set_title(f"Biểu đồ 3 — Đường cong mAP, AP_S, PSNR và ΔmAP theo mức QP [{mode_name} | {primary_model}]")
    ax1.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)], loc="lower left", frameon=True, facecolor="white")

    # Bottom panel: ΔmAP vs Anchor for Table 2c variants
    t2c_vars = [v for v in variants if v.get("in_table_2c", False) and not v.get("is_anchor", False)]
    palette = ["#0284C7", "#D97706", "#16A34A", "#DC2626", "#7C3AED", "#EC4899"]
    markers = ["o", "s", "^", "D", "v", "P"]
    a_map_dict = dict(zip(a_agg["QP"].astype(int), a_agg["mAP"].astype(float)))

    ax2.axhline(0.0, color="#334155", lw=1.2, linestyle="--")
    for i, v in enumerate(t2c_vars):
        gv = sub[sub["Biến thể thành phần"] == v["label"]]
        if gv.empty:
            continue
        v_agg = gv.groupby("QP", as_index=False)["mAP"].mean().sort_values("QP")
        xs, ys = [], []
        for _, row in v_agg.iterrows():
            q = int(row["QP"])
            if q in a_map_dict:
                xs.append(q)
                ys.append(float(row["mAP"]) - a_map_dict[q])
        if xs:
            ax2.plot(
                xs, ys,
                color=palette[i % len(palette)], marker=markers[i % len(markers)],
                lw=1.9, ms=5.8, label=v["short_label"],
            )

    ax2.set_xticks(qps)
    ax2.set_xlabel("Mức lượng tử hóa (QP)")
    ax2.set_ylabel("ΔmAP so với Anchor")
    ax2.legend(loc="best", frameon=True, facecolor="white", ncol=2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analysis(csv_path: Path, config_path: Path, out_dir: Path, min_points: int = 4) -> Dict[str, Path]:
    _configure_matplotlib()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    var_cfg = yaml.safe_load((BENCH_ROOT / "configs" / "vtm_variants.yaml").read_text(encoding="utf-8"))

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    variants = var_cfg["variants"]
    variant_order = [v["label"] for v in variants]
    anchor_label = next(v["label"] for v in variants if v.get("is_anchor", False))

    primary_model = cfg["models"]["faster_rcnn_x101"]["display_name"]
    all_model_names = [
        cfg["models"][k]["display_name"]
        for k in ("faster_rcnn_x101", "yolov8x", "rtdetr")
        if k in cfg["models"] and cfg["models"][k].get("enabled", True)
    ]

    # Strict mode separation: NEVER mix AI / LD / RA inside BD-Rate calculation
    summaries_by_mode: Dict[str, pd.DataFrame] = {}
    detail_frames: List[pd.DataFrame] = []
    for mode in ("AI", "LD", "RA"):
        df_m = df[df["Config"] == mode].copy()
        if not df_m.empty:
            s_m = compute_mode_summary(df_m, anchor_label, primary_model, variant_order, min_points=min_points)
            summaries_by_mode[mode] = s_m
            if not s_m.empty:
                detail_frames.append(s_m)

    df_ra = df[df["Config"] == "RA"].copy()
    ref_mode = "RA" if "RA" in summaries_by_mode and not summaries_by_mode["RA"].empty else next(iter(summaries_by_mode.keys()), "RA")
    df_ref = df[df["Config"] == ref_mode].copy()
    qps = sorted({int(q) for q in df_ref["QP"].dropna().unique().tolist()}) if not df_ref.empty else [int(q) for q in cfg["experiment"]["qps"]]

    tbl2 = _build_table_2(summaries_by_mode, variants, anchor_label)
    tbl2b = _build_table_2b(df_ra if not df_ra.empty else df_ref, variants, anchor_label, all_model_names, min_points=min_points)
    tbl2c = _build_table_2c(df_ra if not df_ra.empty else df_ref, variants, anchor_label, primary_model, qps)
    tbl_detail = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()

    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = out_dir / "bang_tong_hop_bd_rate.xlsx"
    _export_excel(xlsx_path, tbl2, tbl2b, tbl2c, tbl_detail)

    fig1_path = out_dir / "Bieu_do_1_Rate_Accuracy_PSNR.png"
    fig2_path = out_dir / "Bieu_do_2_BDRate_vs_EncTime.png"
    fig3_path = out_dir / "Bieu_do_3_QP_Knee_Point.png"

    _plot_1_rate_curves(df_ref, ref_mode, primary_model, variants, fig1_path)
    _plot_2_bdrate_vs_time(summaries_by_mode.get(ref_mode, pd.DataFrame()), ref_mode, primary_model, variants, fig2_path)
    _plot_3_qp_sensitivity(df_ref, ref_mode, primary_model, variants, anchor_label, fig3_path)

    return {
        "excel": xlsx_path,
        "fig1": fig1_path,
        "fig2": fig2_path,
        "fig3": fig3_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze ket_qua_chi_tiet.csv and export Excel + 300-dpi plots.")
    parser.add_argument("--config", type=str, default=str(BENCH_ROOT / "config.yaml"))
    parser.add_argument("--csv", type=str, default=None, help="Path to ket_qua_chi_tiet.csv")
    parser.add_argument("--out-dir", type=str, default=None, help="Output folder for Excel and PNG charts")
    parser.add_argument("--min-points", type=int, default=4, help="Minimum QP points required for BD-Rate (default: 4)")
    return parser.parse_args()


def main() -> int:
    _setup_utf8_stdout()
    args = parse_args()
    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    default_out = Path(cfg["paths"]["out_dir"])
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    csv_path = Path(args.csv) if args.csv else (default_out / "ket_qua_chi_tiet.csv")

    if not csv_path.is_file():
        print(f"[ERR] Input CSV not found: {csv_path}")
        return 1

    outputs = run_analysis(csv_path=csv_path, config_path=config_path, out_dir=out_dir, min_points=args.min_points)
    print("=" * 80)
    print("ANALYSIS COMPLETE — Exported deliverables:")
    for key, path in outputs.items():
        print(f"  - {key:<6}: {path}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
