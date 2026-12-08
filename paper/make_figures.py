#!/usr/bin/env python3
"""Generate publication-grade vector figures for AIBrix Hybrid KV-Cache report."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch
import numpy as np

INK = "#1E293B"
SLATE = "#64748B"
SLATE_DARK = "#475569"
LIGHT_SLATE = "#CBD5E1"
GRID = "#E2E8F0"
BG_SOFT = "#F8FAFC"
TEAL = "#0F766E"
TEAL_TINT = "#F0FDFA"
TEAL_MUTED = "#5D8687"
COBALT = "#2563EB"
COBALT_TINT = "#EFF6FF"
AMBER = "#D97706"
AMBER_TINT = "#FFFBEB"
TERRA = "#D95F3B"

# Exact numbers from python/aibrix_kvcache/tools/quickstart-evidence.json
RAW_TENSOR_BYTES = 12288
ROWS = [
    ("CPU zstd", 301, 513, 24, 838, 14.6635),
    ("IDENTITY", 12288, 524, 24, 12836, 0.9573),
]


def apply_editorial_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 9.5,
            "axes.titleweight": "regular",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.edgecolor": LIGHT_SLATE,
            "axes.linewidth": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SLATE,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.10, 1.07, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom", ha="left")


def check_text_overlaps(fig: plt.Figure, out_name: str) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(r)
    texts = [
        (t, t.get_window_extent(r))
        for t in fig.findobj(mpl.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    overlaps = []
    for i, (t1, b1) in enumerate(texts):
        if b1.x0 < fig_bbox.x0 - 2 or b1.x1 > fig_bbox.x1 + 2 or b1.y0 < fig_bbox.y0 - 2 or b1.y1 > fig_bbox.y1 + 2:
            overlaps.append(f"CLIPPED: {t1.get_text()!r}")
        for t2, b2 in texts[i + 1 :]:
            if b1.overlaps(b2):
                overlaps.append(f"OVERLAP: {t1.get_text()!r} vs {t2.get_text()!r}")
    if overlaps:
        raise RuntimeError(f"[{out_name}] Layout defects:\n  " + "\n  ".join(overlaps))


def _round_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.0,
    ls: str = "-",
    pad: float = 0.0,
    r: float = 1.6,
    zorder: int = 2,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = SLATE_DARK,
    lw: float = 1.4,
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_fig1_contract(pdf_path: Path, png_path: Path) -> None:
    apply_editorial_style()
    fig = plt.figure(figsize=(10.6, 4.45), dpi=300)
    ax = fig.add_axes([0.015, 0.03, 0.97, 0.94])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    # Equal-height rounded outer containers
    card_y, card_h = 1.5, 41.2
    left_x, left_w = 1.0, 46.2
    right_x, right_w = 50.8, 48.2
    _round_box(ax, left_x, card_y, left_w, card_h, fc=BG_SOFT, ec=LIGHT_SLATE, lw=1.1, r=1.8, zorder=1)
    _round_box(ax, right_x, card_y, right_w, card_h, fc=BG_SOFT, ec=LIGHT_SLATE, lw=1.1, r=1.8, zorder=1)

    # Panel titles centered cleanly inside equal-height outer panels
    ax.text(left_x + 2.4, 39.8, "a", fontsize=11, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(left_x + 5.2, 39.8, "Hybrid Record Wire Envelope", fontsize=10.5, fontweight="bold", color=INK, ha="left", va="center")

    ax.text(right_x + 2.4, 39.8, "b", fontsize=11, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(right_x + 5.2, 39.8, "MemoryConnector Contract & Scope Boundary", fontsize=10.5, fontweight="bold", color=INK, ha="left", va="center")

    # --- Left Panel: Wire Envelope Strips ---
    strip_x = left_x + 3.0
    seg1_w, seg2_w = 7.4, 9.6
    row1_y, row_h = 26.2, 7.6
    row2_y = 11.8

    # Row 1: IDENTITY (12,836 B)
    ax.text(strip_x, 35.1, "IDENTITY  (12,836 B total)", fontsize=8.4, fontweight="bold", color=INK, ha="left", va="bottom")
    _round_box(ax, strip_x, row1_y, seg1_w, row_h, fc=COBALT_TINT, ec=COBALT, lw=1.1, r=0.8, zorder=3)
    ax.text(strip_x + seg1_w * 0.5, row1_y + row_h * 0.5, "24 B\nHeader", fontsize=7.5, color=INK, fontweight="bold", ha="center", va="center", zorder=4)

    _round_box(ax, strip_x + seg1_w + 0.35, row1_y, seg2_w, row_h, fc=SLATE_DARK, ec=INK, lw=1.0, r=0.6, zorder=3)
    ax.text(strip_x + seg1_w + 0.35 + seg2_w * 0.5, row1_y + row_h * 0.5, "524 B\nMetadata", fontsize=7.5, color="white", fontweight="bold", ha="center", va="center", zorder=4)

    p1_w = 22.8
    _round_box(ax, strip_x + seg1_w + seg2_w + 0.7, row1_y, p1_w, row_h, fc=TEAL_MUTED, ec=INK, lw=1.0, r=0.8, zorder=3)
    ax.text(strip_x + seg1_w + seg2_w + 0.7 + p1_w * 0.5, row1_y + row_h * 0.5, "12,288 B\nRaw Tensor Payload", fontsize=7.8, color="white", fontweight="bold", ha="center", va="center", zorder=4)

    # Row 2: CPU zstd (838 B)
    ax.text(strip_x, 20.7, "CPU zstd  (838 B stored, 14.7× net)", fontsize=8.4, fontweight="bold", color=TEAL, ha="left", va="bottom")
    _round_box(ax, strip_x, row2_y, seg1_w, row_h, fc=COBALT_TINT, ec=COBALT, lw=1.1, r=0.8, zorder=3)
    ax.text(strip_x + seg1_w * 0.5, row2_y + row_h * 0.5, "24 B\nHeader", fontsize=7.5, color=INK, fontweight="bold", ha="center", va="center", zorder=4)

    _round_box(ax, strip_x + seg1_w + 0.35, row2_y, seg2_w, row_h, fc=SLATE_DARK, ec=INK, lw=1.0, r=0.6, zorder=3)
    ax.text(strip_x + seg1_w + 0.35 + seg2_w * 0.5, row2_y + row_h * 0.5, "513 B\nMetadata", fontsize=7.5, color="white", fontweight="bold", ha="center", va="center", zorder=4)

    p2_w = 9.4
    _round_box(ax, strip_x + seg1_w + seg2_w + 0.7, row2_y, p2_w, row_h, fc=TEAL, ec=INK, lw=1.0, r=0.8, zorder=3)
    ax.text(strip_x + seg1_w + seg2_w + 0.7 + p2_w * 0.5, row2_y + row_h * 0.5, "301 B\nPacked\nPayload", fontsize=7.3, color="white", fontweight="bold", ha="center", va="center", zorder=4)

    # Bracket & envelope equation cleanly at bottom of left panel
    bx0 = strip_x
    bx1 = strip_x + seg1_w + seg2_w + 0.7 + p2_w
    bmid = 0.5 * (bx0 + bx1)
    by = 9.8
    ax.plot([bx0, bx0, bmid - 0.8, bmid, bmid + 0.8, bx1, bx1], [by + 0.8, by, by, by - 0.9, by, by, by + 0.8], color=INK, lw=1.1, zorder=4)
    ax.text(bmid, 5.2, "stored_bytes = payload + metadata + 24", fontsize=8.3, fontweight="bold", color=INK, ha="center", va="center")

    # --- Right Panel: Verified CPU Contract vs Unresolved Gate ---
    sub_x, sub_w = right_x + 2.2, right_w - 4.4

    # Upper container: Verified CPU Lease Contract
    cpu_y, cpu_h = 13.6, 23.4
    _round_box(ax, sub_x, cpu_y, sub_w, cpu_h, fc=TEAL_TINT, ec=TEAL, lw=1.2, r=1.4, zorder=2)
    # Header band
    _round_box(ax, sub_x + 0.5, cpu_y + cpu_h - 3.6, sub_w - 1.0, 3.1, fc=TEAL, ec=TEAL, lw=0.0, r=1.0, zorder=3)
    ax.text(sub_x + sub_w * 0.5, cpu_y + cpu_h - 2.05, "Verified CPU Lease Contract", fontsize=8.6, fontweight="bold", color="white", ha="center", va="center", zorder=4)

    # Row 1 inside Verified Contract
    b_put_x, b_put_y, b_put_w, b_h = sub_x + 1.4, 26.8, 8.8, 5.2
    _round_box(ax, b_put_x, b_put_y, b_put_w, b_h, fc="white", ec=SLATE_DARK, lw=1.1, r=0.9, zorder=3)
    ax.text(b_put_x + b_put_w * 0.5, b_put_y + b_h * 0.5, "Put /\nAcquire", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    b_adm_x, b_adm_w = sub_x + 13.0, 15.6
    _round_box(ax, b_adm_x, b_put_y, b_adm_w, b_h, fc="white", ec=INK, lw=1.1, r=0.9, zorder=3)
    ax.text(b_adm_x + b_adm_w * 0.5, b_put_y + b_h * 0.65, "Admission Check", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(b_adm_x + b_adm_w * 0.5, b_put_y + b_h * 0.28, "(used + Δ ≤ cap)", fontsize=7.0, color=SLATE_DARK, ha="center", va="center", zorder=4)

    b_rej_x, b_rej_w = sub_x + 31.6, 10.6
    _round_box(ax, b_rej_x, b_put_y + 0.45, b_rej_w, b_h - 0.9, fc=SLATE_DARK, ec=INK, lw=1.0, r=2.0, zorder=3)
    ax.text(b_rej_x + b_rej_w * 0.5, b_put_y + b_h * 0.5, "Reject (OOM)", fontsize=7.3, fontweight="bold", color="white", ha="center", va="center", zorder=4)

    _arrow(ax, (b_put_x + b_put_w, b_put_y + b_h * 0.5), (b_adm_x, b_put_y + b_h * 0.5), color=SLATE_DARK)
    _arrow(ax, (b_adm_x + b_adm_w, b_put_y + b_h * 0.5), (b_rej_x, b_put_y + b_h * 0.5), color=TERRA, lw=1.6)

    # Row 2 inside Verified Contract: Evicted (Free) | Active Lease (Pinned) | LRU Pool (Evictable)
    r2_y, r2_h = 16.0, 5.4
    b_ev_x, b_ev_w = b_put_x, 9.4
    _round_box(ax, b_ev_x, r2_y, b_ev_w, r2_h, fc="white", ec=SLATE_DARK, lw=1.0, ls="--", r=0.9, zorder=3)
    ax.text(b_ev_x + b_ev_w * 0.5, r2_y + r2_h * 0.5, "Evicted\n(Free)", fontsize=7.4, fontweight="bold", color=SLATE_DARK, ha="center", va="center", zorder=4)

    b_act_x, b_act_w = b_adm_x + 1.2, 11.4
    _round_box(ax, b_act_x, r2_y, b_act_w, r2_h, fc="#CCFBF1", ec=TEAL, lw=1.2, r=0.9, zorder=3)
    ax.text(b_act_x + b_act_w * 0.5, r2_y + r2_h * 0.5, "Active Lease\n(Pinned)", fontsize=7.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    b_lru_x, b_lru_w = b_rej_x - 0.6, 11.2
    _round_box(ax, b_lru_x, r2_y, b_lru_w, r2_h, fc="white", ec=SLATE_DARK, lw=1.1, r=0.9, zorder=3)
    ax.text(b_lru_x + b_lru_w * 0.5, r2_y + r2_h * 0.5, "LRU Pool\n(Evictable)", fontsize=7.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    # Down arrow: Admission Check -> Active Lease (Pinned)
    _arrow(ax, (b_act_x + b_act_w * 0.45, b_put_y), (b_act_x + b_act_w * 0.45, r2_y + r2_h), color=TEAL, lw=1.6)

    # Release arrow: Active Lease -> LRU Pool
    _arrow(ax, (b_act_x + b_act_w, r2_y + r2_h * 0.5), (b_lru_x, r2_y + r2_h * 0.5), color=TEAL, lw=1.5)
    ax.text(0.5 * (b_act_x + b_act_w + b_lru_x), r2_y + r2_h * 0.5 + 1.25, "Release", fontsize=7.0, color=TEAL, fontweight="bold", ha="center", va="bottom")

    # Evict curved/elbow arrow strictly INSIDE teal box: bottom of LRU Pool -> bottom of Evicted (Free)
    ev_x0 = b_lru_x + b_lru_w * 0.5
    ev_y0 = r2_y
    ev_x1 = b_ev_x + b_ev_w * 0.5
    ax.plot([ev_x0, ev_x0], [ev_y0, 14.5], color=SLATE_DARK, lw=1.3, zorder=4)
    ax.plot([ev_x0, ev_x1], [14.5, 14.5], color=SLATE_DARK, lw=1.3, zorder=4)
    _arrow(ax, (ev_x1, 14.5), (ev_x1, r2_y), color=SLATE_DARK, lw=1.3)
    ax.text(b_act_x + b_act_w * 0.5, 14.8, "Evict (if readers == 0)", fontsize=6.9, color=SLATE_DARK, fontweight="bold", ha="center", va="bottom")

    # Lower container: Unresolved Whole-Model Gate
    gate_y, gate_h = 3.0, 8.8
    _round_box(ax, sub_x, gate_y, sub_w, gate_h, fc=AMBER_TINT, ec=AMBER, lw=1.3, ls="--", r=1.4, zorder=2)
    ax.text(sub_x + sub_w * 0.5, gate_y + gate_h - 1.9, "Unresolved Whole-Model Gate (Out of Verified Claim)", fontsize=8.3, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    pill_w, pill_h = 22.0, 3.8
    _round_box(ax, sub_x + (sub_w - pill_w) * 0.5, gate_y + 1.3, pill_w, pill_h, fc=AMBER, ec=AMBER, lw=0.0, r=1.8, zorder=3)
    ax.text(sub_x + sub_w * 0.5, gate_y + 1.3 + pill_h * 0.5, "256K Acceptance (FAIL / Pending)", fontsize=7.8, fontweight="bold", color="white", ha="center", va="center", zorder=4)

    check_text_overlaps(fig, pdf_path.name)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


def build_fig2(pdf_path: Path, png_path: Path) -> None:
    apply_editorial_style()
    fig = plt.figure(figsize=(10.6, 3.65), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.22, left=0.10, right=0.97, top=0.82, bottom=0.22)

    # Panel a: Absolute byte footprint + connected zoom inset for CPU zstd
    ax1 = fig.add_subplot(gs[0, 0])
    panel_letter(ax1, "a")
    ax1.set_title("CPU zstd cuts total stored footprint 15.3× vs. IDENTITY", loc="left", pad=15)

    y = np.array([0.0, 1.0])
    labels = [r[0] for r in ROWS]
    payload = np.array([r[1] for r in ROWS])
    meta = np.array([r[2] for r in ROWS])
    frame = np.array([r[3] for r in ROWS])
    total = np.array([r[4] for r in ROWS])

    h = 0.42
    ax1.barh(y, payload, height=h, color=TEAL, edgecolor="white", lw=0.6, label="Payload bytes")
    ax1.barh(y, meta, left=payload, height=h, color=COBALT, edgecolor="white", lw=0.6, label="Metadata bytes")
    ax1.barh(y, frame, left=payload + meta, height=h, color=AMBER, edgecolor="white", lw=0.6, label="24 B framing")

    ax1.axvline(RAW_TENSOR_BYTES, color=INK, ls="--", lw=1.0, zorder=4)
    ax1.text(RAW_TENSOR_BYTES + 180, 1.32, "Raw tensor (12.3 kB)", fontsize=6.8, color=INK, ha="left", va="bottom")

    ax1.text(total[1] + 240, 1.0, "12,836 B (0.96× net)", fontsize=7.2, color=INK, va="center", ha="left")
    ax1.text(total[0] + 240, 0.0, "838 B (14.7× net)", fontsize=7.2, color=TEAL, fontweight="bold", va="center", ha="left")

    ax1.set_xlim(0, 16600)
    ax1.set_ylim(-0.48, 1.48)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xticks([0, 4000, 8000, 12000, 16000])
    ax1.set_xticklabels(["0", "4k", "8k", "12k", "16k"])
    ax1.set_xlabel("Stored record size (bytes)")
    ax1.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.text(0.0, 1.01, "← smaller stored footprint", transform=ax1.transAxes, fontsize=6.8, color=SLATE, ha="left", va="bottom")

    # Zoom inset placed strictly left of x=12,288 dashed reference line (0.37..0.71 of x-span)
    ax_in = ax1.inset_axes([0.37, 0.12, 0.34, 0.34], zorder=10)
    ax_in.set_facecolor(BG_SOFT)
    ax_in.patch.set_alpha(1.0)
    for sp_name in ("bottom",):
        ax_in.spines[sp_name].set_color(LIGHT_SLATE)
    ax_in.barh([0], [301], height=0.48, color=TEAL, edgecolor="white", lw=0.6)
    ax_in.barh([0], [513], left=[301], height=0.48, color=COBALT, edgecolor="white", lw=0.6)
    ax_in.barh([0], [24], left=[814], height=0.48, color=AMBER, edgecolor="white", lw=0.6)
    ax_in.text(150, 0, "301 B", fontsize=6.5, color="white", fontweight="bold", ha="center", va="center")
    ax_in.text(557, 0, "513 B meta", fontsize=6.5, color="white", fontweight="bold", ha="center", va="center")
    ax_in.annotate("24 B\nframe", xy=(826, 0.24), xytext=(826, 0.56), fontsize=6.2, color=AMBER, fontweight="bold", ha="center", va="bottom",
                   arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.7, shrinkB=2))
    ax_in.set_xlim(0, 920)
    ax_in.set_ylim(-0.42, 0.88)
    ax_in.set_yticks([])
    ax_in.set_xticks([0, 400, 800])
    ax_in.tick_params(axis="x", labelsize=6.2, pad=2)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.spines["left"].set_visible(False)
    ax_in.set_title("Zoom: CPU zstd (838 B)", loc="left", fontsize=7.0, pad=2, color=TEAL)

    # Connector lines from y=0 bar (838 B) to zoom inset left edge
    con1 = ConnectionPatch(xyA=(838, -0.21), coordsA=ax1.transData, xyB=(0, 0), coordsB=ax_in.transAxes,
                           color=SLATE, lw=0.7, ls=":", zorder=8)
    con2 = ConnectionPatch(xyA=(838, 0.21), coordsA=ax1.transData, xyB=(0, 1), coordsB=ax_in.transAxes,
                           color=SLATE, lw=0.7, ls=":", zorder=8)
    fig.add_artist(con1)
    fig.add_artist(con2)

    ax1.legend(loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0.0, -0.20), handletextpad=0.35, columnspacing=1.0)

    # Panel b: 100% composition breakdown
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    panel_letter(ax2, "b")
    ax2.set_title("Fixed 537 B envelope dominates 64.1% of packed storage", loc="left", pad=15)

    p_pct = 100.0 * payload / total
    m_pct = 100.0 * meta / total
    f_pct = 100.0 * frame / total

    ax2.barh(y, p_pct, height=h, color=TEAL, edgecolor="white", lw=0.6)
    ax2.barh(y, m_pct, left=p_pct, height=h, color=COBALT, edgecolor="white", lw=0.6)
    ax2.barh(y, f_pct, left=p_pct + m_pct, height=h, color=AMBER, edgecolor="white", lw=0.6)

    # Clear, high-contrast segment labels
    ax2.text(p_pct[1] * 0.5, 1.0, f"{p_pct[1]:.1f}% payload", fontsize=7.2, color="white", fontweight="bold", ha="center", va="center")
    ax2.text(p_pct[0] * 0.5, 0.0, f"{p_pct[0]:.1f}%\npayload", fontsize=7.0, color="white", fontweight="bold", ha="center", va="center")
    ax2.text(p_pct[0] + m_pct[0] * 0.5, 0.0, f"{m_pct[0]:.1f}% metadata", fontsize=7.2, color="white", fontweight="bold", ha="center", va="center")

    ax2.annotate(f"4.1% meta + 0.2% frame", xy=(97.8, 1.21), xytext=(80, 1.38),
                 fontsize=6.5, color=COBALT, ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-", color=COBALT, lw=0.7, shrinkB=2))
    ax2.annotate(f"2.9% frame (24 B)", xy=(98.5, 0.21), xytext=(84, 0.42),
                 fontsize=6.5, color=AMBER, fontweight="bold", ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.7, shrinkB=2))

    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Share of stored record size")
    ax2.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelleft=False, length=0)

    check_text_overlaps(fig, pdf_path.name)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    build_fig1_contract(
        repo / "paper" / "figures" / "fig1_storage_contract.pdf",
        Path("/tmp/fig-preview/aibrix/fig1_storage_contract.png"),
    )
    build_fig2(
        repo / "paper" / "figures" / "fig2_envelope_accounting.pdf",
        Path("/tmp/fig-preview/aibrix/fig2_envelope_accounting.png"),
    )
    print("Generated aibrix fig1_storage_contract & fig2_envelope_accounting")
    return 0


if __name__ == "__main__":
    sys.exit(main())
