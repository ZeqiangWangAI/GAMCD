#!/usr/bin/env python3
"""Generate Modern Airy Pastel editable PPTX vector figures for Information Fusion.

Aesthetic: Pure white #FFFFFF canvas, floating white rounded cards with whisper-soft
diffuse OpenXML shadows, Avenir Next geometric typography, modern 4-hue pastel-accent
palette (Ocean Navy, Emerald Teal, Coral Rose, Slate Indigo), 60% less prose text,
and rich 300-DPI vector-illustrated clinical network graphs & neural prisms.

Produces under results/paper_artifacts_infusion/:
  1. graphical_abstract.pptx
  2. fig1_gamcd_framework_overview.pptx
  3. fig2_gamcd_net_architecture.pptx
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Paths & Modern Airy Pastel 4-Hue Palette (zero muddy beige/tan!)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "paper_artifacts_infusion"
THUMB_DIR = Path(__import__("tempfile").gettempdir()) / "gamcd_pptx_thumbs"
LOCKED_DCA_NPZ = (
    REPO_ROOT
    / "data/extracted/full_v1/locked_test/experiments_v2_fixed/ood_mimic_nsurg_to_other_text_mort.preds.npz"
)

HEX_WHITE = "#FFFFFF"
HEX_NAVY = "#1B365D"
HEX_SKY_BG = "#EDF4FC"
HEX_SKY_BDR = "#93C5FD"
HEX_ICE_ZONE = "#F4F8FD"

HEX_TEAL = "#0F8B79"
HEX_MINT_BG = "#E6F7F4"
HEX_MINT_BDR = "#6EE7B7"
HEX_MINT_ZONE = "#F1FBF9"

HEX_CORAL = "#E15249"
HEX_CORAL_DARK = "#B9322A"
HEX_BLUSH_BG = "#FDEEEC"
HEX_BLUSH_BDR = "#FCA5A5"
HEX_BLUSH_ZONE = "#FEF6F5"

HEX_INDIGO = "#4F5BD5"
HEX_LAV_BG = "#EEF0FE"
HEX_LAV_BDR = "#A5B4FC"
HEX_LAV_ZONE = "#F5F6FE"

HEX_INK = "#1E293B"
HEX_SLATE = "#475569"
HEX_MUTED = "#94A3B8"
HEX_HAIRLINE = "#E2E8F0"
HEX_SLATE_BG = "#F1F5F9"


def _rgb(h: str) -> RGBColor:
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


WHITE = _rgb(HEX_WHITE)
NAVY = _rgb(HEX_NAVY)
SKY_BG = _rgb(HEX_SKY_BG)
SKY_BDR = _rgb(HEX_SKY_BDR)
ICE_ZONE = _rgb(HEX_ICE_ZONE)

TEAL = _rgb(HEX_TEAL)
MINT_BG = _rgb(HEX_MINT_BG)
MINT_BDR = _rgb(HEX_MINT_BDR)
MINT_ZONE = _rgb(HEX_MINT_ZONE)

CORAL = _rgb(HEX_CORAL)
CORAL_DARK = _rgb(HEX_CORAL_DARK)
BLUSH_BG = _rgb(HEX_BLUSH_BG)
BLUSH_BDR = _rgb(HEX_BLUSH_BDR)
BLUSH_ZONE = _rgb(HEX_BLUSH_ZONE)

INDIGO = _rgb(HEX_INDIGO)
LAV_BG = _rgb(HEX_LAV_BG)
LAV_BDR = _rgb(HEX_LAV_BDR)
LAV_ZONE = _rgb(HEX_LAV_ZONE)

INK = _rgb(HEX_INK)
SLATE = _rgb(HEX_SLATE)
MUTED = _rgb(HEX_MUTED)
HAIRLINE = _rgb(HEX_HAIRLINE)
SLATE_BG = _rgb(HEX_SLATE_BG)

FONT_MAIN = "Avenir Next"
FONT_MATH = "STIX Two Math"
MATH_FALLBACK_CHARS = set("ℝ𝕀⊙⊕‖⟨⟩∥∈∪≤≥≠→−×·σγλβτφΔΣθ")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# High-Craft 300-DPI Vector Sub-Illustrations (Real Clinical Graphs & Prisms)
# ---------------------------------------------------------------------------
def make_ga_flip_graph(path: Path) -> Path:
    """Graphical Abstract mini clinical network: I10--N18 flipping Coral dashed -> Teal solid."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.1, 1.58))
    fig.subplots_adjust(wspace=0.28)

    for ax, title, tcol in [
        (ax1, "Billed ICD-10", HEX_CORAL),
        (ax2, "Dual-Ontology Text", HEX_TEAL),
    ]:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.6)
        ax.axis("off")
        ax.text(5.0, 6.20, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=tcol)

    nodes = [(1.7, 2.7, "I10\nHTN"), (8.3, 2.7, "N18\nCKD"), (5.0, 4.90, "I12\nCombo"), (5.0, 0.80, "I50\nHF")]
    # Left graph: negative dashed flip
    ax1.plot([1.7, 5.0], [2.7, 0.80], color=HEX_CORAL, lw=1.6, ls="--", alpha=0.65)
    ax1.plot([8.3, 5.0], [2.7, 4.90], color=HEX_MUTED, lw=1.3, alpha=0.65)
    ax1.plot([1.7, 5.0], [2.7, 4.90], color=HEX_CORAL, lw=1.3, ls=":", alpha=0.65)
    ax1.annotate("", xy=(7.1, 2.7), xytext=(2.9, 2.7),
                 arrowprops=dict(arrowstyle="<->", color=HEX_CORAL, lw=2.2, ls="--"))
    ax1.text(5.0, 3.12, "−4.44", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=HEX_CORAL,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    for x, y, lbl in nodes:
        fc = HEX_BLUSH_BG if lbl.startswith(("I10", "N18")) else HEX_SLATE_BG
        ec = HEX_CORAL if lbl.startswith(("I10", "N18")) else HEX_MUTED
        ax1.add_patch(mpatches.FancyBboxPatch((x - 1.05, y - 0.60), 2.1, 1.20, boxstyle="round,pad=0.05,rounding_size=0.32",
                                              facecolor=fc, edgecolor=ec, lw=1.4, zorder=4))
        ax1.text(x, y, lbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color=HEX_INK, zorder=5)

    # Right graph: restored solid positive Teal coupling
    ax2.plot([1.7, 5.0], [2.7, 0.80], color=HEX_TEAL, lw=2.0, alpha=0.8)
    ax2.plot([8.3, 5.0], [2.7, 4.90], color=HEX_TEAL, lw=1.4, alpha=0.6)
    ax2.plot([1.7, 5.0], [2.7, 4.90], color=HEX_TEAL, lw=1.4, alpha=0.6)
    ax2.annotate("", xy=(7.1, 2.7), xytext=(2.9, 2.7),
                 arrowprops=dict(arrowstyle="<->", color=HEX_TEAL, lw=2.4))
    ax2.text(5.0, 3.12, "+1.11", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=HEX_TEAL,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    for x, y, lbl in nodes:
        fc = HEX_MINT_BG if lbl.startswith(("I10", "N18")) else HEX_SKY_BG
        ec = HEX_TEAL if lbl.startswith(("I10", "N18")) else HEX_NAVY
        ax2.add_patch(mpatches.FancyBboxPatch((x - 1.05, y - 0.60), 2.1, 1.20, boxstyle="round,pad=0.05,rounding_size=0.32",
                                              facecolor=fc, edgecolor=ec, lw=1.4, zorder=4))
        ax2.text(x, y, lbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color=HEX_INK, zorder=5)

    return _save_fig(fig, path)


def make_ga_blindspot_bar(path: Path) -> Path:
    """Graphical Abstract sleek pastel horizontal progress bar (85.3% omitted vs 14.7% covered)."""
    fig, ax = plt.subplots(figsize=(3.9, 0.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.65, 1.35)
    ax.axis("off")

    # Background rounded track
    ax.add_patch(mpatches.FancyBboxPatch((0, 0.15), 100, 0.68, boxstyle="round,pad=0.0,rounding_size=0.30",
                                         facecolor=HEX_SLATE_BG, edgecolor=HEX_HAIRLINE, lw=0.8))
    # Omitted coral segment
    ax.add_patch(mpatches.FancyBboxPatch((0, 0.15), 85.3, 0.68, boxstyle="round,pad=0.0,rounding_size=0.30",
                                         facecolor=HEX_CORAL, edgecolor="none"))
    ax.text(42.6, 0.49, "85.3% Omitted from 53 Guidelines", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="white")
    ax.text(92.7, 1.08, "14.7% Covered", ha="center", va="center", fontsize=7.8, fontweight="bold", color=HEX_SLATE)
    ax.text(0.5, -0.35, "411 / 482 baseline pairs  ·  40 / 40 synergistic lethal dyads missed",
            ha="left", va="center", fontsize=7.8, fontweight="bold", color=HEX_CORAL_DARK)
    return _save_fig(fig, path)


def make_network_subgraph_icon(path: Path, accent: str, fill_tint: str, node_labels: list[str], crossed: bool = False) -> Path:
    """Real crisp node-edge clinical subgraph graphic (replaces pixelated 10x10 checkerboard!)."""
    fig, ax = plt.subplots(figsize=(1.45, 0.92))
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-0.2, 3.8)
    ax.axis("off")

    pts = [(1.0, 2.8), (3.0, 3.15), (5.0, 2.65), (1.7, 0.85), (4.4, 0.85)]
    edges = [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (3, 4)]
    if crossed:
        edges = [(0, 2), (3, 1), (0, 4)]

    for i, j in edges:
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        ax.plot([x1, x2], [y1, y2], color=accent, lw=1.5 if not crossed else 1.3,
                ls="--" if crossed else "-", alpha=0.65 if not crossed else 0.55, zorder=1)

    for idx, (x, y) in enumerate(pts):
        lbl = node_labels[idx] if idx < len(node_labels) else ""
        r = 0.56 if lbl else 0.34
        ax.add_patch(mpatches.Circle((x, y), r, facecolor=fill_tint, edgecolor=accent, lw=1.4, zorder=3))
        if lbl:
            ax.text(x, y, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color=HEX_INK, zorder=4)

    if crossed:
        ax.plot([0.3, 5.7], [0.2, 3.4], color=HEX_CORAL, lw=2.3, alpha=0.85, zorder=6)
        ax.plot([0.3, 5.7], [3.4, 0.2], color=HEX_CORAL, lw=2.3, alpha=0.85, zorder=6)

    return _save_fig(fig, path)


def make_ga_trifactor_split(path: Path) -> Path:
    """Graphical Abstract visual 3-way graph decomposition (one graph splitting into Teal/Coral/Crossed)."""
    fig, ax = plt.subplots(figsize=(4.15, 1.48))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    cards = [
        (0.15, 3.85, HEX_MINT_BG, HEX_TEAL, r"$\tilde{A}_{\mathrm{cons}}$", "Consensus", False),
        (4.35, 3.85, HEX_BLUSH_BG, HEX_CORAL, r"$\tilde{A}_{\mathrm{blind}}$", "Blind Spots", False),
        (8.55, 3.85, HEX_SLATE_BG, HEX_MUTED, r"$\times\;\tilde{A}_{\mathrm{spur}}$", "Blocked", True),
    ]
    for x0, w, bg, col, title, sub_lbl, is_x in cards:
        ax.add_patch(mpatches.FancyBboxPatch((x0, 0.15), w, 4.05, boxstyle="round,pad=0.05,rounding_size=0.35",
                                             facecolor=bg, edgecolor=col, lw=1.4, ls="--" if is_x else "-"))
        ax.text(x0 + w / 2, 3.68, title, ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=HEX_CORAL if is_x else col)
        ax.text(x0 + w / 2, 0.55, sub_lbl, ha="center", va="center", fontsize=8.3, fontweight="bold",
                color=HEX_SLATE if is_x else col)
        # Mini node-edge triad inside each card
        cx, cy = x0 + w / 2, 2.05
        tri = [(cx - 1.0, cy - 0.52), (cx, cy + 0.62), (cx + 1.0, cy - 0.52)]
        for a, b in [(0, 1), (1, 2), (0, 2)]:
            ax.plot([tri[a][0], tri[b][0]], [tri[a][1], tri[b][1]], color=col, lw=1.6, ls="--" if is_x else "-", alpha=0.8)
        for px, py in tri:
            ax.add_patch(mpatches.Circle((px, py), 0.25, facecolor="white", edgecolor=col, lw=1.4, zorder=4))
        if is_x:
            ax.plot([cx - 1.1, cx + 1.1], [cy - 0.65, cy + 0.72], color=HEX_CORAL, lw=2.0, alpha=0.85, zorder=5)
            ax.plot([cx - 1.1, cx + 1.1], [cy + 0.72, cy - 0.65], color=HEX_CORAL, lw=2.0, alpha=0.85, zorder=5)

    return _save_fig(fig, path)


def make_f1_source_icon(path: Path, kind: str) -> Path:
    """Clean modern flat pastel icons for Stage 1 source pills."""
    fig, ax = plt.subplots(figsize=(0.68, 0.68))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    if kind == "mimic":
        ax.add_patch(mpatches.FancyBboxPatch((0.8, 0.8), 8.4, 8.4, boxstyle="round,pad=0.1,rounding_size=2.0",
                                             facecolor=HEX_SKY_BG, edgecolor="none"))
        ax.add_patch(mpatches.Ellipse((5.0, 5.0), 5.6, 4.6, facecolor="white", edgecolor=HEX_NAVY, lw=1.6))
        ax.plot([5.0, 5.0], [3.0, 7.0], color=HEX_SKY_BDR, lw=1.1)
        ax.add_patch(mpatches.Ellipse((4.2, 5.1), 0.9, 1.8, angle=15, facecolor=HEX_SKY_BG, edgecolor=HEX_NAVY, lw=1.1))
        ax.add_patch(mpatches.Ellipse((5.8, 5.1), 0.9, 1.8, angle=-15, facecolor=HEX_SKY_BG, edgecolor=HEX_NAVY, lw=1.1))
    elif kind == "eicu":
        ax.add_patch(mpatches.FancyBboxPatch((0.8, 0.8), 8.4, 8.4, boxstyle="round,pad=0.1,rounding_size=2.0",
                                             facecolor=HEX_MINT_BG, edgecolor="none"))
        pts = [(5.0, 5.0), (2.7, 6.8), (7.3, 6.8), (2.7, 3.2), (7.3, 3.2)]
        for x, y in pts[1:]:
            ax.plot([5.0, x], [5.0, y], color=HEX_TEAL, lw=1.3, alpha=0.7)
            ax.add_patch(mpatches.Circle((x, y), 0.72, facecolor="white", edgecolor=HEX_TEAL, lw=1.3, zorder=3))
        ax.add_patch(mpatches.Circle((5.0, 5.0), 1.05, facecolor=HEX_TEAL, edgecolor="white", lw=1.2, zorder=4))
        ax.plot([4.5, 5.5], [5.0, 5.0], color="white", lw=1.6, zorder=5)
        ax.plot([5.0, 5.0], [4.5, 5.5], color="white", lw=1.6, zorder=5)
    elif kind == "pmc":
        ax.add_patch(mpatches.FancyBboxPatch((0.8, 0.8), 8.4, 8.4, boxstyle="round,pad=0.1,rounding_size=2.0",
                                             facecolor=HEX_SLATE_BG, edgecolor="none"))
        ax.add_patch(mpatches.FancyBboxPatch((2.6, 2.0), 4.8, 6.0, boxstyle="round,pad=0.1,rounding_size=0.6",
                                             facecolor="white", edgecolor=HEX_SLATE, lw=1.4))
        for y in [6.6, 5.4, 4.2, 3.0]:
            ax.plot([3.5, 6.5 if y != 3.0 else 5.5], [y, y], color=HEX_NAVY if y == 6.6 else HEX_MUTED, lw=1.6 if y == 6.6 else 1.2)
    else:  # guidelines
        ax.add_patch(mpatches.FancyBboxPatch((0.8, 0.8), 8.4, 8.4, boxstyle="round,pad=0.1,rounding_size=2.0",
                                             facecolor=HEX_LAV_BG, edgecolor="none"))
        pts = [(2.8, 7.0), (7.2, 7.0), (5.0, 4.7), (3.0, 2.6), (7.0, 2.6)]
        for a, b in [(0, 2), (1, 2), (2, 3), (2, 4)]:
            ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=HEX_INDIGO, lw=1.5)
        for x, y in pts:
            ax.add_patch(mpatches.Circle((x, y), 0.72, facecolor="white", edgecolor=HEX_INDIGO, lw=1.4, zorder=4))
    return _save_fig(fig, path)


def make_f1_token_funnel(path: Path) -> Path:
    """Modern pastel 4-step dual-ontology grounding pipeline (replaces boxy table)."""
    fig, ax = plt.subplots(figsize=(4.4, 0.88))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 2.3)
    ax.axis("off")

    steps = [
        (0.10, 2.40, "Clinical\nNotes", HEX_SLATE_BG, HEX_SLATE),
        (3.05, 3.15, "Qwen3.8-27B\n4-Slot NER", HEX_SKY_BG, HEX_NAVY),
        (6.75, 2.85, "BioLORD\nTop-15", HEX_LAV_BG, HEX_INDIGO),
        (10.15, 3.10, "ICD-10 + HPO\n(0 Halluc.)", HEX_MINT_BG, HEX_TEAL),
    ]
    for i, (x, w, lbl, bg, col) in enumerate(steps):
        ax.add_patch(mpatches.FancyBboxPatch((x, 0.25), w, 1.75, boxstyle="round,pad=0.04,rounding_size=0.35",
                                             facecolor=bg, edgecolor=col, lw=1.3))
        ax.text(x + w / 2, 1.12, lbl, ha="center", va="center", fontsize=7.1, fontweight="bold", color=col)
        if i < len(steps) - 1:
            nx = steps[i + 1][0]
            ax.annotate("", xy=(nx - 0.05, 1.12), xytext=(x + w + 0.05, 1.12),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=HEX_MUTED, lw=1.5))
    return _save_fig(fig, path)


def make_f1_flip_schematic(path: Path) -> Path:
    """Compact schematic node-edge flip graphic for Fig. 1 Stage 2."""
    fig, ax = plt.subplots(figsize=(3.9, 1.12))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 3.5)
    ax.axis("off")

    # Left: Coral dashed flip
    ax.add_patch(mpatches.FancyBboxPatch((0.10, 0.2), 4.80, 3.05, boxstyle="round,pad=0.04,rounding_size=0.35",
                                         facecolor=HEX_BLUSH_BG, edgecolor=HEX_BLUSH_BDR, lw=1.1))
    ax.text(2.50, 2.82, "Billed: 42 Flips", ha="center", va="center", fontsize=7.5, fontweight="bold", color=HEX_CORAL_DARK)
    ax.add_patch(mpatches.Circle((1.05, 1.25), 0.56, facecolor="white", edgecolor=HEX_CORAL, lw=1.4, zorder=4))
    ax.text(1.05, 1.25, "I10", ha="center", va="center", fontsize=7.1, fontweight="bold", color=HEX_INK, zorder=5)
    ax.add_patch(mpatches.Circle((3.95, 1.25), 0.56, facecolor="white", edgecolor=HEX_CORAL, lw=1.4, zorder=4))
    ax.text(3.95, 1.25, "N18", ha="center", va="center", fontsize=7.1, fontweight="bold", color=HEX_INK, zorder=5)
    ax.plot([1.65, 3.35], [1.25, 1.25], color=HEX_CORAL, lw=2.0, ls="--")
    ax.text(2.50, 1.88, "310× flip", ha="center", va="center", fontsize=6.9, fontweight="bold", color=HEX_CORAL)

    # Center arrow
    ax.annotate("", xy=(7.00, 1.70), xytext=(5.15, 1.70),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=HEX_NAVY, lw=2.0))
    ax.text(6.08, 2.38, "Text\nNorm", ha="center", va="center", fontsize=7.0, fontweight="bold", color=HEX_NAVY)

    # Right: Teal restored
    ax.add_patch(mpatches.FancyBboxPatch((7.20, 0.2), 4.90, 3.05, boxstyle="round,pad=0.04,rounding_size=0.35",
                                         facecolor=HEX_MINT_BG, edgecolor=HEX_MINT_BDR, lw=1.1))
    ax.text(9.65, 2.82, "Restored (13/13 Envs)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=HEX_TEAL)
    ax.add_patch(mpatches.Circle((8.15, 1.25), 0.56, facecolor="white", edgecolor=HEX_TEAL, lw=1.4, zorder=4))
    ax.text(8.15, 1.25, "I10", ha="center", va="center", fontsize=7.1, fontweight="bold", color=HEX_INK, zorder=5)
    ax.add_patch(mpatches.Circle((11.15, 1.25), 0.56, facecolor="white", edgecolor=HEX_TEAL, lw=1.4, zorder=4))
    ax.text(11.15, 1.25, "N18", ha="center", va="center", fontsize=7.1, fontweight="bold", color=HEX_INK, zorder=5)
    ax.plot([8.75, 10.55], [1.25, 1.25], color=HEX_TEAL, lw=2.3)
    ax.text(9.65, 1.88, "+1.11", ha="center", va="center", fontsize=7.1, fontweight="bold", color=HEX_TEAL)
    return _save_fig(fig, path)


def make_f1_real_dca(path: Path) -> Path:
    """Real frozen locked-test DCA mini-curve (MIMIC NSURG -> Other, n=3,526) in Coral vs Slate."""
    npz = np.load(LOCKED_DCA_NPZ, allow_pickle=True)
    y = npz["y"].astype(np.float64)
    p_erm = npz["probs__ERM"].astype(np.float64).mean(axis=0)
    p_sem = npz["probs__GAMCD_Sem"].astype(np.float64).mean(axis=0)

    pts = np.linspace(0.04, 0.35, 55)

    def _nb(p: np.ndarray) -> np.ndarray:
        n = len(y)
        return np.array([(((p >= t) & (y == 1)).sum() / n) - (((p >= t) & (y == 0)).sum() / n) * (t / (1.0 - t)) for t in pts])

    nb_erm = _nb(p_erm)
    nb_sem = _nb(p_sem)

    fig, ax = plt.subplots(figsize=(3.55, 1.38))
    ax.set_facecolor("white")
    ax.axhline(0.0, color=HEX_HAIRLINE, lw=0.9)
    ax.plot(pts * 100, nb_erm, color=HEX_MUTED, lw=1.6, ls="--", label="ERM")
    ax.plot(pts * 100, nb_sem, color=HEX_CORAL, lw=2.2, label="GAMCD+BioLORD")
    ax.fill_between(pts * 100, nb_erm, nb_sem, where=(nb_sem >= nb_erm), color=HEX_CORAL, alpha=0.14)

    ax.text(22.0, 0.019, "GAMCD+BioLORD", fontsize=7.4, fontweight="bold", color=HEX_CORAL)
    ax.text(25.0, 0.004, "ERM", fontsize=7.2, fontweight="bold", color=HEX_MUTED)
    ax.set_xlim(4, 35)
    ax.set_ylim(-0.002, 0.036)
    ax.set_xticks([10, 20, 30])
    ax.set_xticklabels(["10%", "20%", "30%"], fontsize=7.0, color=HEX_SLATE)
    ax.set_yticks([0.0, 0.015, 0.03])
    ax.set_yticklabels(["0", ".015", ".03"], fontsize=6.8, color=HEX_SLATE)
    ax.set_xlabel("Risk Threshold (Locked Test, n = 3,526)", fontsize=7.1, color=HEX_SLATE, labelpad=2)
    ax.set_ylabel("Net Benefit", fontsize=7.1, color=HEX_SLATE, labelpad=2)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(HEX_HAIRLINE)
        ax.spines[sp].set_linewidth(1.0)
    return _save_fig(fig, path)


def make_f2_token_strip(path: Path) -> Path:
    """Pastel token square strip for x in {0,1}^V (Sky ICD-10 + Coral HPO)."""
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(3.7, 0.92))
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 2.4)
    ax.axis("off")

    icd_on = {1, 3, 6, 8}
    for i in range(10):
        fc = HEX_SKY_BG if i in icd_on else HEX_SLATE_BG
        ec = HEX_NAVY if i in icd_on else HEX_HAIRLINE
        ax.add_patch(mpatches.FancyBboxPatch((0.2 + i * 0.96, 0.45), 0.72, 0.95, boxstyle="round,pad=0.02,rounding_size=0.14",
                                             facecolor=fc, edgecolor=ec, lw=1.1 if i in icd_on else 0.7))
        if i in icd_on:
            ax.text(0.56 + i * 0.96, 0.92, "1", ha="center", va="center", fontsize=6.5, fontweight="bold", color=HEX_NAVY)

    ax.plot([10.05, 10.05], [0.35, 1.55], color=HEX_MUTED, lw=1.0, ls=":")

    hpo_on = set(rng.choice(range(15), size=6, replace=False))
    for i in range(15):
        fc = HEX_BLUSH_BG if i in hpo_on else HEX_SLATE_BG
        ec = HEX_CORAL if i in hpo_on else HEX_HAIRLINE
        ax.add_patch(mpatches.FancyBboxPatch((10.45 + i * 1.00, 0.45), 0.74, 0.95, boxstyle="round,pad=0.02,rounding_size=0.14",
                                             facecolor=fc, edgecolor=ec, lw=1.1 if i in hpo_on else 0.7))
        if i in hpo_on:
            ax.text(10.82 + i * 1.00, 0.92, "1", ha="center", va="center", fontsize=6.5, fontweight="bold", color=HEX_CORAL)

    ax.text(4.8, 1.88, r"$V_{\mathrm{ICD}}$ (Diagnoses)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=HEX_NAVY)
    ax.text(17.8, 1.88, r"$V_{\mathrm{HPO}}$ (Neuro / Imaging Signs)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=HEX_CORAL)
    return _save_fig(fig, path)


def make_f2_sparsity_mask(path: Path) -> Path:
    """Clean dense -> sparse HPO dropout token graphic."""
    fig, ax = plt.subplots(figsize=(3.7, 0.96))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 2.8)
    ax.axis("off")

    dense_on = {0, 1, 3, 4, 6, 8, 9, 11, 13, 14}
    kept_on = {1, 6, 11}
    ax.text(0.1, 2.20, "Dense", fontsize=7.6, fontweight="bold", color=HEX_NAVY, va="center")
    for i in range(16):
        fc = HEX_SKY_BG if i in dense_on else HEX_SLATE_BG
        ec = HEX_NAVY if i in dense_on else HEX_HAIRLINE
        ax.add_patch(mpatches.FancyBboxPatch((4.2 + i * 1.08, 1.82), 0.78, 0.72, boxstyle="round,pad=0.02,rounding_size=0.14",
                                             facecolor=fc, edgecolor=ec, lw=1.0 if i in dense_on else 0.6))

    ax.annotate("", xy=(12.6, 1.02), xytext=(12.6, 1.76),
                arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.25", color=HEX_CORAL, lw=1.5))
    ax.text(13.2, 1.40, "18.5× density thinning", fontsize=7.1, fontweight="bold", color=HEX_CORAL, va="center")

    ax.text(0.1, 0.55, "Sparse", fontsize=7.6, fontweight="bold", color=HEX_CORAL, va="center")
    for i in range(16):
        if i in kept_on:
            fc, ec, ls = HEX_BLUSH_BG, HEX_CORAL, "-"
        elif i in dense_on:
            fc, ec, ls = "white", HEX_BLUSH_BDR, "--"
        else:
            fc, ec, ls = HEX_SLATE_BG, HEX_HAIRLINE, "-"
        ax.add_patch(mpatches.FancyBboxPatch((4.2 + i * 1.08, 0.18), 0.78, 0.72, boxstyle="round,pad=0.02,rounding_size=0.14",
                                             facecolor=fc, edgecolor=ec, lw=1.0, ls=ls))
    return _save_fig(fig, path)


def make_f2_prop1_geometry(path: Path) -> Path:
    """Modern airy vector-angle diagram for Proposition 1 (Teal aligned vs Coral 90° orthogonal)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.0, 1.65))
    fig.subplots_adjust(wspace=0.22)

    for ax, bg in [(ax1, HEX_MINT_ZONE), (ax2, HEX_BLUSH_ZONE)]:
        ax.set_xlim(-0.35, 1.55)
        ax.set_ylim(-0.38, 1.52)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(mpatches.FancyBboxPatch((-0.30, -0.34), 1.80, 1.82, boxstyle="round,pad=0.02,rounding_size=0.18",
                                             facecolor=bg, edgecolor="none", zorder=0))
        ax.plot([0, 1.25], [0, 0], color=HEX_HAIRLINE, lw=1.0, zorder=1)
        ax.plot([0, 0], [0, 1.25], color=HEX_HAIRLINE, lw=1.0, zorder=1)

    # Left: aligned Teal invariant columns
    ax1.annotate("", xy=(1.12, 0.72), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=HEX_TEAL, lw=2.3), zorder=3)
    ax1.annotate("", xy=(0.86, 1.04), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=HEX_NAVY, lw=2.3), zorder=3)
    ax1.add_patch(mpatches.Arc((0, 0), 0.65, 0.65, theta1=33, theta2=50, color=HEX_TEAL, lw=1.5))
    ax1.text(1.16, 0.66, r"$\mathbf{w}_u$", fontsize=9.0, color=HEX_TEAL, fontweight="bold")
    ax1.text(0.84, 1.15, r"$\mathbf{w}_v$", fontsize=9.0, color=HEX_NAVY, fontweight="bold")
    ax1.text(0.60, -0.22, r"Invariant $\tilde{A}_{\mathrm{inv}}$ (aligned)", ha="center", va="center",
             fontsize=7.6, fontweight="bold", color=HEX_TEAL)

    # Right: orthogonal 90° Coral spurious columns
    ax2.annotate("", xy=(1.15, 0.14), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=HEX_CORAL, lw=2.3), zorder=3)
    ax2.annotate("", xy=(-0.14, 1.15), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=HEX_CORAL, lw=2.3), zorder=3)
    sq = np.array([[0.24, 0.03], [0.21, 0.27], [-0.03, 0.24]])
    ax2.plot(sq[:, 0], sq[:, 1], color=HEX_CORAL, lw=1.4)
    ax2.text(0.36, 0.36, "90°", fontsize=8.5, color=HEX_CORAL, fontweight="bold")
    ax2.text(1.18, 0.15, r"$\mathbf{w}_u$", fontsize=9.0, color=HEX_CORAL, fontweight="bold")
    ax2.text(0.02, 1.18, r"$\mathbf{w}_v$", fontsize=9.0, color=HEX_CORAL, fontweight="bold")
    ax2.text(0.60, -0.22, r"Spurious $\tilde{A}_{\mathrm{spur}}$ ($\perp$)", ha="center", va="center",
             fontsize=7.6, fontweight="bold", color=HEX_CORAL)

    return _save_fig(fig, path)


def generate_all_assets(d: Path) -> dict[str, Path]:
    d.mkdir(parents=True, exist_ok=True)
    return {
        "ga_flip": make_ga_flip_graph(d / "ga_flip.png"),
        "ga_bar": make_ga_blindspot_bar(d / "ga_bar.png"),
        "ga_split": make_ga_trifactor_split(d / "ga_split.png"),
        "ic_mimic": make_f1_source_icon(d / "ic_mimic.png", "mimic"),
        "ic_eicu": make_f1_source_icon(d / "ic_eicu.png", "eicu"),
        "ic_pmc": make_f1_source_icon(d / "ic_pmc.png", "pmc"),
        "ic_guide": make_f1_source_icon(d / "ic_guide.png", "guide"),
        "f1_funnel": make_f1_token_funnel(d / "f1_funnel.png"),
        "f1_flip": make_f1_flip_schematic(d / "f1_flip.png"),
        "f1_dca": make_f1_real_dca(d / "f1_dca.png"),
        "net_cons": make_network_subgraph_icon(d / "net_cons.png", HEX_TEAL, HEX_MINT_BG, ["IVH", "G91", "I61", "I10", "N18"]),
        "net_blind": make_network_subgraph_icon(d / "net_blind.png", HEX_CORAL, HEX_BLUSH_BG, ["G93", "J96", "I48", "A41", "E87"]),
        "net_spur": make_network_subgraph_icon(d / "net_spur.png", HEX_MUTED, HEX_SLATE_BG, ["M48", "M51", "S06", "I12", ""], crossed=True),
        "f2_tokens": make_f2_token_strip(d / "f2_tokens.png"),
        "f2_drop": make_f2_sparsity_mask(d / "f2_drop.png"),
        "f2_prop1": make_f2_prop1_geometry(d / "f2_prop1.png"),
    }


# ---------------------------------------------------------------------------
# OpenXML Helpers (Soft Diffuse Shadows + Crisp Flat Pills + Rich Math Runs)
# ---------------------------------------------------------------------------
def new_slide_16x9() -> tuple[Presentation, Any]:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    return prs, slide


def _strip_theme_shadow(shape: Any) -> None:
    shape.shadow.inherit = False
    style = shape._element.find(qn("p:style"))
    if style is not None:
        eff = style.find(qn("a:effectRef"))
        if eff is not None:
            eff.set("idx", "0")
    sp_pr = shape._element.find(qn("p:spPr"))
    if sp_pr is not None:
        old = sp_pr.find(qn("a:effectLst"))
        if old is not None:
            sp_pr.remove(old)
        sp_pr.append(OxmlElement("a:effectLst"))


def _add_soft_shadow(shape: Any) -> None:
    """Whisper-soft diffuse elevation shadow matching modern ICLR / Nature cards."""
    _strip_theme_shadow(shape)
    sp_pr = shape._element.find(qn("p:spPr"))
    if sp_pr is None:
        return
    eff_lst = sp_pr.find(qn("a:effectLst"))
    if eff_lst is None:
        eff_lst = OxmlElement("a:effectLst")
        sp_pr.append(eff_lst)
    shdw = OxmlElement("a:outerShdw")
    shdw.set("blurRad", "101600")   # ~8pt soft diffuse blur
    shdw.set("dist", "25400")       # ~2pt subtle y-offset
    shdw.set("dir", "5400000")      # 90 deg downward
    shdw.set("algn", "ctr")
    shdw.set("rotWithShape", "0")
    srgb = OxmlElement("a:srgbClr")
    srgb.set("val", "0F172A")
    alpha = OxmlElement("a:alpha")
    alpha.set("val", "9500")        # 9.5% subtle slate opacity
    srgb.append(alpha)
    shdw.append(srgb)
    eff_lst.append(shdw)


def add_card(
    slide: Any, x: float, y: float, w: float, h: float,
    fill: RGBColor = WHITE, border: RGBColor | None = HAIRLINE, border_pt: float = 0.75,
    radius_in: float = 0.12, shadow: bool = True, dashed: bool = False,
    accent_left: RGBColor | None = None, accent_top: RGBColor | None = None,
) -> Any:
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if shadow:
        _add_soft_shadow(shp)
    else:
        _strip_theme_shadow(shp)
    shp.adjustments[0] = min(0.28, radius_in / max(min(w, h), 0.1))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is None or border_pt <= 0:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
        if dashed:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH

    if accent_left is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.015), Inches(y + 0.08), Inches(0.055), Inches(h - 0.16))
        _strip_theme_shadow(bar)
        bar.adjustments[0] = 0.5
        bar.fill.solid(); bar.fill.fore_color.rgb = accent_left
        bar.line.fill.background()

    if accent_top is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.10), Inches(y + 0.015), Inches(w - 0.20), Inches(0.048))
        _strip_theme_shadow(bar)
        bar.adjustments[0] = 0.5
        bar.fill.solid(); bar.fill.fore_color.rgb = accent_top
        bar.line.fill.background()
    return shp


def add_pill(
    slide: Any, x: float, y: float, w: float, h: float, text: str | list[Any],
    bg: RGBColor, fg: RGBColor, border: RGBColor | None = None, size: float = 8.4, bold: bool = True,
) -> Any:
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    _strip_theme_shadow(shp)
    shp.adjustments[0] = 0.5
    shp.fill.solid(); shp.fill.fore_color.rgb = bg
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border; shp.line.width = Pt(0.9)
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06); tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.01); tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    toks = [text] if isinstance(text, str) else text
    add_runs(p, toks, size=size, color=fg, bold=bold)
    return shp


def add_chevron(slide: Any, x: float, y: float, w: float, h: float, color: RGBColor) -> Any:
    shp = slide.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x), Inches(y), Inches(w), Inches(h))
    _strip_theme_shadow(shp)
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def add_oval(slide: Any, cx: float, cy: float, d: float, fill: RGBColor, border: RGBColor, pt: float = 1.6) -> Any:
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2), Inches(cy - d / 2), Inches(d), Inches(d))
    _add_soft_shadow(shp)
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = border; shp.line.width = Pt(pt)
    return shp


def _add_arrowhead(conn: Any, size: str = "med") -> None:
    ln = conn._element.spPr.find(qn("a:ln"))
    if ln is None:
        ln = OxmlElement("a:ln")
        conn._element.spPr.append(ln)
    tail = OxmlElement("a:tailEnd")
    tail.set("type", "triangle")
    tail.set("w", size); tail.set("len", size)
    ln.append(tail)


def add_arrow(
    slide: Any, pts: list[tuple[float, float]], color: RGBColor = NAVY, pt: float = 1.5,
    dashed: bool = False, arrow: bool = True, arrow_size: str = "med",
) -> None:
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]; x2, y2 = pts[i + 1]
        if abs(x2 - x1) < 1e-4 and abs(y2 - y1) < 1e-4:
            continue
        conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        _strip_theme_shadow(conn)
        conn.line.color.rgb = color
        conn.line.width = Pt(pt)
        if dashed:
            conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        ln = conn._element.spPr.find(qn("a:ln"))
        if ln is not None:
            ln.set("cap", "rnd")
        if arrow and i == len(pts) - 2:
            _add_arrowhead(conn, arrow_size)


def _split_math(text: str, explicit_font: str | None) -> list[tuple[str, str]]:
    if explicit_font:
        return [(text, explicit_font)]
    units: list[str] = []
    for ch in text:
        if unicodedata.combining(ch) != 0 and units:
            units[-1] += ch
        else:
            units.append(ch)
    chunks, cur, cur_m = [], [], None
    for u in units:
        is_m = any((c in MATH_FALLBACK_CHARS or unicodedata.combining(c) != 0) for c in u)
        if cur_m is None or is_m == cur_m:
            cur.append(u); cur_m = is_m
        else:
            chunks.append(("".join(cur), FONT_MATH if cur_m else FONT_MAIN))
            cur, cur_m = [u], is_m
    if cur:
        chunks.append(("".join(cur), FONT_MATH if cur_m else FONT_MAIN))
    return chunks


def add_runs(p: Any, tokens: list[Any], size: float = 8.5, color: RGBColor = INK, bold: bool = False, italic: bool = False) -> None:
    for tok in tokens:
        text, opts = (tok, {}) if isinstance(tok, str) else tok
        for chunk, fname in _split_math(text, opts.get("font")):
            run = p.add_run()
            run.text = chunk
            run.font.name = fname
            run.font.size = Pt(opts.get("size", size))
            run.font.color.rgb = opts.get("color", color)
            run.font.bold = opts.get("bold", bold)
            run.font.italic = opts.get("italic", italic)
            if opts.get("sub"):
                run.font._element.set("baseline", "-25000")
            elif opts.get("sup"):
                run.font._element.set("baseline", "30000")


def add_tb(
    slide: Any, x: float, y: float, w: float, h: float,
    paragraphs: list[tuple[list[Any], dict[str, Any]]],
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP, mlr: float = 0.04, mtb: float = 0.02,
    fill: RGBColor | None = None, border: RGBColor | None = None, border_pt: float = 0.0,
) -> Any:
    if fill is not None or border is not None:
        box = add_card(slide, x, y, w, h, fill=fill or WHITE, border=border, border_pt=border_pt, radius_in=0.08, shadow=False)
    else:
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        _strip_theme_shadow(box)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(mlr); tf.margin_right = Inches(mlr)
    tf.margin_top = Inches(mtb); tf.margin_bottom = Inches(mtb)
    for i, (toks, opts) in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", PP_ALIGN.LEFT)
        p.space_before = Pt(opts.get("sb", 0))
        p.space_after = Pt(opts.get("sa", 2.0))
        if "ls" in opts:
            p.line_spacing = opts["ls"]
        add_runs(p, toks, size=opts.get("size", 8.2), color=opts.get("color", INK),
                 bold=opts.get("bold", False), italic=opts.get("italic", False))
    return box


def add_pic_fit(slide: Any, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> Any:
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h; w = h * aspect
    else:
        w = max_w; h = w / aspect
    return slide.shapes.add_picture(str(img_path), Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2), Inches(w), Inches(h))


def sub(t: str, **kw: Any) -> tuple[str, dict[str, Any]]: return (t, {"sub": True, **kw})
def sup(t: str, **kw: Any) -> tuple[str, dict[str, Any]]: return (t, {"sup": True, **kw})
def b(t: str, **kw: Any) -> tuple[str, dict[str, Any]]: return (t, {"bold": True, **kw})
def it(t: str, **kw: Any) -> tuple[str, dict[str, Any]]: return (t, {"italic": True, **kw})


# ---------------------------------------------------------------------------
# 1. GRAPHICAL ABSTRACT (Modern Airy Executive 3-Column Layout, ALL text >= 11.5pt)
# ---------------------------------------------------------------------------
def build_graphical_abstract(out_path: Path, a: dict[str, Path]) -> None:
    prs, slide = new_slide_16x9()

    # Clean airy header
    add_tb(slide, 0.30, 0.18, 9.2, 0.44, [
        ([b("GAMCD", color=CORAL), b(": Guideline-Anchored Multi-Source Collinearity Debiasing", color=NAVY)], {"size": 16.5, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)
    add_pill(slide, 10.15, 0.23, 2.88, 0.34, "Information Fusion  ·  Clinical AI", SKY_BG, NAVY, SKY_BDR, size=11.0)

    # 3 airy zone panels (whisper pastel, no dark heavy frames)
    z1_x, z1_w = 0.28, 3.92
    z2_x, z2_w = 4.66, 4.10
    z3_x, z3_w = 9.22, 3.83
    zy, zh = 0.78, 6.46

    add_card(slide, z1_x, zy, z1_w, zh, fill=BLUSH_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.18, shadow=False)
    add_card(slide, z2_x, zy, z2_w, zh, fill=ICE_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.18, shadow=False)
    add_card(slide, z3_x, zy, z3_w, zh, fill=MINT_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.18, shadow=False)

    add_pill(slide, z1_x + 0.18, zy + 0.16, z1_w - 0.36, 0.40, "1 · STRUCTURAL CLINICAL CONFLICTS", BLUSH_BG, CORAL_DARK, BLUSH_BDR, size=11.5)
    add_pill(slide, z2_x + 0.18, zy + 0.16, z2_w - 0.36, 0.40, "2 · GAMCD THREE-TIER FUSION", SKY_BG, NAVY, SKY_BDR, size=11.5)
    add_pill(slide, z3_x + 0.18, zy + 0.16, z3_w - 0.36, 0.40, "3 · LOCKED-TEST IMPACT (n = 10,347)", MINT_BG, TEAL, MINT_BDR, size=11.5)

    # Bold smooth chevrons between panels
    add_chevron(slide, 4.26, 3.75, 0.34, 0.56, CORAL)
    add_chevron(slide, 8.82, 3.75, 0.34, 0.56, TEAL)

    # --- LEFT COLUMN: 2 crisp elevated white cards ---
    add_card(slide, z1_x + 0.16, 1.48, z1_w - 0.32, 2.95, fill=WHITE, border=HAIRLINE, radius_in=0.14, shadow=True, accent_top=CORAL)
    add_tb(slide, z1_x + 0.28, 1.62, z1_w - 0.56, 1.10, [
        ([b("310×", color=CORAL, size=24), b("  Billing Sign Reversal", color=NAVY, size=13.5)], {"sa": 4}),
        (["CMS Excludes1 inverts I10–N18 across 168 hospitals; 60.3% guideline HPO blindness"], {"size": 11.2, "color": SLATE, "ls": 1.12}),
    ])
    add_pic_fit(slide, a["ga_flip"], z1_x + 0.22, 2.74, z1_w - 0.44, 1.56)

    add_card(slide, z1_x + 0.16, 4.62, z1_w - 0.32, 2.44, fill=WHITE, border=HAIRLINE, radius_in=0.14, shadow=True, accent_top=NAVY)
    add_tb(slide, z1_x + 0.28, 4.76, z1_w - 0.56, 0.92, [
        ([b("85.3%", color=NAVY, size=24), b("  Guideline Blind Spots", color=CORAL_DARK, size=13.5)], {"sa": 3}),
        (["53 international guidelines miss most baseline comorbidity & lethal dyads"], {"size": 11.2, "color": SLATE, "ls": 1.12}),
    ])
    add_pic_fit(slide, a["ga_bar"], z1_x + 0.24, 5.82, z1_w - 0.48, 1.12)

    # --- CENTER COLUMN: 3 crisp Tier cards ---
    cx, cw = z2_x + 0.16, z2_w - 0.32
    add_card(slide, cx, 1.48, cw, 1.42, fill=WHITE, border=HAIRLINE, radius_in=0.14, shadow=True, accent_left=NAVY)
    add_pill(slide, cx + 0.18, 1.60, 2.45, 0.30, "TIER I · REPRESENTATION", SKY_BG, NAVY, None, size=10.0)
    add_tb(slide, cx + 0.18, 1.96, cw - 0.30, 0.88, [
        ([b("58,385 encounters", color=NAVY), " + ", b("53 guidelines", color=INDIGO), " → zero-hallucination ICD-10 + HPO (", b("T", color=NAVY), sub("0", bold=True, color=NAVY), " ≤ 24h | T", sub("1"), " > 24h)"],
         {"size": 11.2, "color": SLATE, "ls": 1.15}),
    ])
    add_arrow(slide, [(z2_x + z2_w / 2, 2.91), (z2_x + z2_w / 2, 3.16)], NAVY, pt=2.0, arrow_size="med")

    add_card(slide, cx, 3.18, cw, 2.22, fill=WHITE, border=HAIRLINE, radius_in=0.14, shadow=True, accent_left=CORAL)
    add_pill(slide, cx + 0.18, 3.30, 2.95, 0.30, "TIER II · KNOWLEDGE CONFLICT", BLUSH_BG, CORAL_DARK, None, size=10.0)
    add_tb(slide, cx + 0.18, 3.63, cw - 0.30, 0.34, [
        (["Empirical-Bayes Tri-Factor Split (13 Envs)"], {"size": 11.4, "color": INK, "bold": True, "sa": 0}),
    ])
    add_pic_fit(slide, a["ga_split"], cx + 0.16, 3.98, cw - 0.32, 1.34)
    add_arrow(slide, [(z2_x + z2_w / 2, 5.41), (z2_x + z2_w / 2, 5.66)], INDIGO, pt=2.0, arrow_size="med")

    add_card(slide, cx, 5.68, cw, 1.38, fill=WHITE, border=HAIRLINE, radius_in=0.14, shadow=True, accent_left=INDIGO)
    add_pill(slide, cx + 0.18, 5.80, 2.55, 0.30, "TIER III · NEURAL OOD", LAV_BG, INDIGO, None, size=10.0)
    add_tb(slide, cx + 0.18, 6.14, cw - 0.30, 0.84, [
        ([b("GAMCD-Net (+3 scalars)", color=NAVY), ": seen-subspace propagation + sparsity dropout + frozen ", b("BioLORD", color=INDIGO)],
         {"size": 11.2, "color": SLATE, "ls": 1.15}),
    ])

    # --- RIGHT COLUMN: 3 bold KPI elevation cards ---
    rx, rw = z3_x + 0.16, z3_w - 0.32
    kpis = [
        (1.48, TEAL, "r = 0.64–0.71", "Network Replication",
         "Zero-circularity unseen transfer (vs 0.38–0.48 billed; −0.34 spurious)"),
        (3.40, CORAL, "14 / 14 Wins", "Frozen Locked-Test AUPRC",
         "Pure GAMCD beats ERM across all 14 tasks & ranks #1 vs 13 SOTA methods"),
        (5.32, INDIGO, "+16.3%–80.6%", "Clinical Net Benefit",
         "Cross-dept +3.43% AUROC (P=0.0028) & 12/12 Age/Sex subgroup fairness"),
    ]
    for ky, col, hero, title, desc in kpis:
        add_card(slide, rx, ky, rw, 1.74, fill=WHITE, border=HAIRLINE, radius_in=0.14, shadow=True, accent_left=col)
        add_tb(slide, rx + 0.22, ky + 0.12, rw - 0.32, 1.52, [
            ([b(hero, color=col, size=24)], {"sa": 2}),
            ([b(title, color=NAVY, size=12.5)], {"sa": 3}),
            ([desc], {"size": 11.0, "color": SLATE, "ls": 1.14}),
        ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


# ---------------------------------------------------------------------------
# 2. FIGURE 1: GAMCD Three-Tier Multi-Source Fusion Storyboard (Modern Airy)
# ---------------------------------------------------------------------------
def build_fig1(out_path: Path, a: dict[str, Path]) -> None:
    prs, slide = new_slide_16x9()

    # Crisp clean title + modern pastel legend pills
    add_tb(slide, 0.24, 0.10, 7.6, 0.36, [
        ([b("GAMCD", color=CORAL), b(": Three-Tier Multi-Source Clinical Information Fusion", color=NAVY)], {"size": 13.0, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)
    add_pill(slide, 8.10, 0.15, 1.55, 0.26, "Consensus", MINT_BG, TEAL, MINT_BDR, size=8.0)
    add_pill(slide, 9.75, 0.15, 1.65, 0.26, "Blind Spot / Flip", BLUSH_BG, CORAL_DARK, BLUSH_BDR, size=8.0)
    add_pill(slide, 11.50, 0.15, 1.58, 0.26, "BioLORD / Guide", LAV_BG, INDIGO, LAV_BDR, size=8.0)

    # Top 3 Tier Ribbons (soft pastel pills)
    add_pill(slide, 0.24, 0.54, 6.08, 0.30, "TIER I · REPRESENTATION-LEVEL DUAL-ONTOLOGY FUSION", SKY_BG, NAVY, SKY_BDR, size=8.6)
    add_pill(slide, 6.60, 0.54, 3.12, 0.30, "TIER II · KNOWLEDGE CONFLICT RESOLUTION", BLUSH_BG, CORAL_DARK, BLUSH_BDR, size=8.6)
    add_pill(slide, 10.00, 0.54, 3.09, 0.30, "TIER III · NEURAL & SEMANTIC FUSION", LAV_BG, INDIGO, LAV_BDR, size=8.6)

    py, ph = 0.92, 5.90
    s1_x, s1_w = 0.24, 2.72
    s2_x, s2_w = 3.24, 3.08
    s3_x, s3_w = 6.60, 3.12
    s4_x, s4_w = 10.00, 3.09

    add_card(slide, s1_x, py, s1_w, ph, fill=ICE_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)
    add_card(slide, s2_x, py, s2_w, ph, fill=ICE_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)
    add_card(slide, s3_x, py, s3_w, ph, fill=BLUSH_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)
    add_card(slide, s4_x, py, s4_w, ph, fill=LAV_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)

    for sx, sw, hdr, col in [
        (s1_x, s1_w, "STAGE 1 · MULTI-SOURCE CORPUS", NAVY),
        (s2_x, s2_w, "STAGE 2 · ONTOLOGY GROUNDING", NAVY),
        (s3_x, s3_w, "STAGE 3 · TRI-FACTOR SPLIT", CORAL_DARK),
        (s4_x, s4_w, "STAGE 4 · GAMCD-NET & IMPACT", INDIGO),
    ]:
        add_tb(slide, sx + 0.08, py + 0.06, sw - 0.16, 0.28, [
            ([b(hdr, color=col)], {"size": 8.4, "align": PP_ALIGN.CENTER, "sa": 0}),
        ], valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)

    # ======================== STAGE 1: 4 sleek source cards ========================
    sources = [
        (1.32, "ic_mimic", NAVY, "MIMIC-IV Academic Center",
         "35,633 adm · 71,513 neuro-rad\n4 services · 5,337 locked test"),
        (2.68, "ic_eicu", TEAL, "eICU-CRD Multi-Center ICU",
         "21,717 stays · 167 US hospitals\n109 tr / 25 val / 33 unseen test"),
        (4.04, "ic_pmc", SLATE, "PMC-OA Case Literature",
         "1,035 neurosurgical narratives\n13th env (N_train = 38,705)"),
        (5.40, "ic_guide", INDIGO, "53 International Guidelines",
         "8 societies · 1,387 clauses\n2,607 consensus edges (60.3% HPO)"),
    ]
    for cy, ikey, col, title, body in sources:
        add_card(slide, s1_x + 0.12, cy, s1_w - 0.24, 1.20, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_left=col)
        add_pic_fit(slide, a[ikey], s1_x + 0.22, cy + 0.26, 0.62, 0.68)
        add_tb(slide, s1_x + 0.88, cy + 0.14, s1_w - 1.08, 0.96, [
            ([b(title, color=col)], {"size": 8.6, "sa": 3}),
            ([body], {"size": 7.6, "color": SLATE, "ls": 1.18}),
        ], valign=MSO_ANCHOR.MIDDLE, mlr=0.02, mtb=0.01)

    # ======================== STAGE 2: Temporal Firewall + Token Funnel + Flip ========================
    c2_x, c2_w = s2_x + 0.12, s2_w - 0.24

    # Card 2A: Temporal Firewall
    add_card(slide, c2_x, 1.32, c2_w, 1.48, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=NAVY)
    add_tb(slide, c2_x + 0.10, 1.42, c2_w - 0.20, 0.26, [
        ([b("Strict Temporal Firewall", color=NAVY)], {"size": 8.8, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], mlr=0, mtb=0)
    add_card(slide, c2_x + 0.10, 1.72, 1.24, 0.72, fill=SKY_BG, border=SKY_BDR, border_pt=0.8, radius_in=0.08, shadow=False)
    add_tb(slide, c2_x + 0.13, 1.74, 1.18, 0.68, [
        ([b("T", color=NAVY), sub("0", bold=True, color=NAVY), b(" ≤ 24h", color=NAVY)], {"size": 8.2, "align": PP_ALIGN.CENTER, "sa": 1}),
        (["HPI, PMH, CT/MRI"], {"size": 7.2, "color": SLATE, "align": PP_ALIGN.CENTER}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0.01, mtb=0.01)
    add_card(slide, c2_x + 1.50, 1.72, 1.24, 0.72, fill=SLATE_BG, border=HAIRLINE, border_pt=0.8, radius_in=0.08, shadow=False)
    add_tb(slide, c2_x + 1.53, 1.74, 1.18, 0.68, [
        ([b("T", color=SLATE), sub("1", bold=True, color=SLATE), b(" > 24h", color=SLATE)], {"size": 8.2, "align": PP_ALIGN.CENTER, "sa": 1}),
        (["New complications"], {"size": 7.2, "color": SLATE, "align": PP_ALIGN.CENTER}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0.01, mtb=0.01)
    add_arrow(slide, [(c2_x + 1.42, 1.70), (c2_x + 1.42, 2.48)], CORAL, pt=1.8, dashed=True, arrow=False)
    add_tb(slide, c2_x + 0.10, 2.48, c2_w - 0.20, 0.26, [
        ([b("Zero outcome or billing leakage", color=CORAL_DARK)], {"size": 7.6, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)

    add_arrow(slide, [(s2_x + s2_w / 2, 2.81), (s2_x + s2_w / 2, 3.02)], NAVY, pt=1.5, arrow_size="sm")

    # Card 2B: Two-Stage Zero-Hallucination Grounding
    add_card(slide, c2_x, 3.04, c2_w, 1.66, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=INDIGO)
    add_tb(slide, c2_x + 0.10, 3.14, c2_w - 0.20, 0.56, [
        ([b("Two-Stage Zero-Hallucination Grounding", color=NAVY)], {"size": 8.7, "sa": 2}),
        (["Gemma-4-31B cross-audit (ICD-3 F1 = 0.762) · 107,167 mapped terms"], {"size": 7.4, "color": SLATE, "ls": 1.1}),
    ])
    add_pic_fit(slide, a["f1_funnel"], c2_x + 0.08, 3.80, c2_w - 0.16, 0.80)

    add_arrow(slide, [(s2_x + s2_w / 2, 4.71), (s2_x + s2_w / 2, 4.92)], TEAL, pt=1.5, arrow_size="sm")

    # Card 2C: Unified Dual-Ontology Concept Space + Flip Restoration Graphic
    add_card(slide, c2_x, 4.94, c2_w, 1.72, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=TEAL)
    add_tb(slide, c2_x + 0.10, 5.04, c2_w - 0.20, 0.50, [
        ([b("Unified Space  V = V", color=NAVY), sub("ICD", bold=True, color=NAVY), b(" ∪ V", color=NAVY), sub("HPO", bold=True, color=CORAL)], {"size": 8.7, "sa": 2}),
        (["1,910 ICD-10 (3-char) + 19,144 HPO terms  (schematic)"], {"size": 7.4, "color": SLATE}),
    ])
    add_pic_fit(slide, a["f1_flip"], c2_x + 0.08, 5.58, c2_w - 0.16, 1.00)

    # ======================== STAGE 3: Tri-Factor Graph Split (Real Networks!) ========================
    c3_x, c3_w = s3_x + 0.12, s3_w - 0.24

    # Top Meta-Analysis Equation Card
    add_card(slide, c3_x, 1.32, c3_w, 1.08, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=NAVY)
    add_tb(slide, c3_x + 0.10, 1.40, c3_w - 0.20, 0.44, [
        ([b("Age × Sex Stratified Meta-Analysis (13 Envs)", color=NAVY)], {"size": 8.4, "align": PP_ALIGN.CENTER, "sa": 1}),
        (["Mantel–Haenszel θ̂", sub("uv"), sup("(e)"), "  +  DerSimonian–Laird (β̂", sub("uv"), ", τ̂", sup("2"), ", cv", sub("τ"), ")"],
         {"size": 7.4, "color": SLATE, "align": PP_ALIGN.CENTER}),
    ], mlr=0.01, mtb=0.01)
    add_tb(slide, c3_x + 0.14, 1.94, c3_w - 0.28, 0.36, [
        ([b("w", color=NAVY), sub("uv", color=NAVY), sup("EB", color=NAVY),
          " = β̂", sub("uv"), " / (1 + cv", sub("τ,uv"), sup("2"), ")   (Eq. 1)"],
         {"size": 8.2, "color": NAVY, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, fill=SKY_BG, border=SKY_BDR, border_pt=0.7)

    # 3 Disjoint Visual Subgraph Cards
    subgraphs = [
        (2.54, TEAL, MINT_BG, "net_cons", [b("A", color=TEAL), sub("cons", bold=True, color=TEAL), b(" · Consensus", color=TEAL)],
         "Guideline-confirmed\n679 all · 160 T₀ (50.5% HPO)"),
        (3.74, CORAL, BLUSH_BG, "net_blind", [b("A", color=CORAL), sub("blind", bold=True, color=CORAL), b(" · Blind Spots", color=CORAL)],
         "85.3% T₀ omitted\n40/40 lethal (RR ≤ 9.67×)"),
        (4.94, MUTED, SLATE_BG, "net_spur", [b("✕ A", color=CORAL_DARK), sub("spur", bold=True, color=CORAL_DARK), b(" · Spurious", color=SLATE)],
         "Blocked shortcuts\nI² = 98.2% · ext r = −0.34"),
    ]
    for sy, col, pill_bg, nkey, t_toks, desc in subgraphs:
        add_card(slide, c3_x, sy, c3_w, 1.06, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True,
                 accent_left=col, dashed=(nkey == "net_spur"))
        add_tb(slide, c3_x + 0.16, sy + 0.12, 1.62, 0.84, [
            (t_toks, {"size": 8.6, "sa": 3}),
            ([desc], {"size": 7.5, "color": SLATE, "ls": 1.18}),
        ], valign=MSO_ANCHOR.MIDDLE, mlr=0.02, mtb=0.01)
        add_pic_fit(slide, a[nkey], c3_x + 1.76, sy + 0.10, 1.04, 0.86)

    # Bottom Temporal Atlas Pill
    add_card(slide, c3_x, 6.12, c3_w, 0.54, fill=WHITE, border=HAIRLINE, radius_in=0.10, shadow=True, accent_left=CORAL)
    add_tb(slide, c3_x + 0.14, 6.14, c3_w - 0.22, 0.50, [
        ([b("T", color=NAVY), sub("0", bold=True, color=NAVY), b(" → T", color=NAVY), sub("1", bold=True, color=NAVY), b(" Temporal Atlas: ", color=NAVY),
          "21,583 edges · ", b("2,775 blind-spot cascades", color=CORAL_DARK)],
         {"size": 7.6, "color": SLATE, "ls": 1.12, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE)

    # ======================== STAGE 4: Neural Fusion + Real Locked-Test DCA ========================
    c4_x, c4_w = s4_x + 0.12, s4_w - 0.24

    # Card 4A: Seen-Subspace Dual-Path Propagation
    add_card(slide, c4_x, 1.32, c4_w, 1.50, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=NAVY)
    add_tb(slide, c4_x + 0.10, 1.40, c4_w - 0.20, 0.84, [
        ([b("GAMCD-Net Propagation (+3 Scalars)", color=NAVY)], {"size": 8.5, "sa": 3}),
        (["• Seen-subspace gating over Ã", sub("cons"), " & Ã", sub("blind")], {"size": 7.5, "color": SLATE, "sa": 2}),
        (["• Sparsity dropout (d̄ > 8) bridges 18.5× shift"], {"size": 7.5, "color": SLATE}),
    ])
    add_tb(slide, c4_x + 0.10, 2.34, c4_w - 0.20, 0.38, [
        ([b("x̃", color=NAVY), " = (x + sp(γ", sub("c"), ")φ(xÃ", sub("cons"), ") + sp(γ", sub("b"), ")φ(xÃ", sub("blind"), ")) ⊙ m", sub("seen")],
         {"size": 7.3, "color": NAVY, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, fill=SKY_BG, border=SKY_BDR, border_pt=0.7)

    add_arrow(slide, [(s4_x + s4_w / 2, 2.83), (s4_x + s4_w / 2, 3.04)], INDIGO, pt=1.5, arrow_size="sm")

    # Card 4B: Public Ontology Semantic Branch
    add_card(slide, c4_x, 3.06, c4_w, 1.04, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=INDIGO)
    add_tb(slide, c4_x + 0.10, 3.16, c4_w - 0.20, 0.88, [
        ([b("Public Ontology Semantic Fusion", color=INDIGO)], {"size": 8.6, "sa": 3}),
        (["Frozen ", b("BioLORD-2023-M", color=INDIGO), " (768 → 64, zero patient data)  +  internal temp. scaling  →  ", b("p̂", color=CORAL_DARK)],
         {"size": 7.6, "color": SLATE, "ls": 1.18}),
    ])

    add_arrow(slide, [(s4_x + s4_w / 2, 4.11), (s4_x + s4_w / 2, 4.32)], CORAL, pt=1.5, arrow_size="sm")

    # Card 4C: Real Locked-Test Validation + 3 Crisp KPI Pills
    add_card(slide, c4_x, 4.34, c4_w, 2.32, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=CORAL)
    add_tb(slide, c4_x + 0.10, 4.44, c4_w - 0.20, 0.26, [
        ([b("Frozen Locked-Test Impact (n = 10,347)", color=NAVY)], {"size": 8.5, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], mlr=0, mtb=0)
    add_pic_fit(slide, a["f1_dca"], c4_x + 0.10, 4.72, c4_w - 0.20, 1.18)
    # 3 compact KPI pills along bottom
    add_pill(slide, c4_x + 0.08, 6.00, 0.88, 0.52, "14/14\nAUPRC", MINT_BG, TEAL, MINT_BDR, size=7.3)
    add_pill(slide, c4_x + 1.00, 6.00, 0.90, 0.52, "+3.43%\nAUROC", BLUSH_BG, CORAL_DARK, BLUSH_BDR, size=7.3)
    add_pill(slide, c4_x + 1.94, 6.00, 0.84, 0.52, "12/12\nFairness", LAV_BG, INDIGO, LAV_BDR, size=7.3)

    # Clean bold chevrons between stages (zero cramped metro wires!)
    add_chevron(slide, 3.00, 3.65, 0.20, 0.42, NAVY)
    add_chevron(slide, 6.36, 3.65, 0.20, 0.42, CORAL)
    add_chevron(slide, 9.76, 3.65, 0.20, 0.42, INDIGO)

    # Bottom sleek governance bar
    add_card(slide, 0.24, 6.94, 12.85, 0.38, fill=SLATE_BG, border=HAIRLINE, border_pt=0.8, radius_in=0.16, shadow=False)
    add_tb(slide, 0.36, 6.96, 12.60, 0.34, [
        ([b("ZERO-LEAKAGE GOVERNANCE", color=NAVY),
          "  ·  Patient-disjoint MIMIC-IV (5,337) & 33 unseen eICU hospitals (5,010)  ·  One-time locked-test evaluation  ·  ",
          b("7.8 ms CPU batch inference", color=TEAL), "  ·  TRIPOD+AI"],
         {"size": 8.0, "color": SLATE, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


# ---------------------------------------------------------------------------
# 3. FIGURE 2: GAMCD-Net Internal Architecture & Prop. 1 Geometry (ICLR Oral)
# ---------------------------------------------------------------------------
def build_fig2(out_path: Path, a: dict[str, Path]) -> None:
    prs, slide = new_slide_16x9()

    add_tb(slide, 0.24, 0.10, 7.8, 0.36, [
        ([b("GAMCD-Net", color=CORAL), b(": Seen-Subspace Graph Propagation, Semantic Fusion & Prop. 1", color=NAVY)], {"size": 12.8, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)
    add_pill(slide, 8.30, 0.15, 1.48, 0.26, "Consensus", MINT_BG, TEAL, MINT_BDR, size=8.0)
    add_pill(slide, 9.88, 0.15, 1.54, 0.26, "Blind Spot", BLUSH_BG, CORAL_DARK, BLUSH_BDR, size=8.0)
    add_pill(slide, 11.52, 0.15, 1.56, 0.26, "BioLORD Sem.", LAV_BG, INDIGO, LAV_BDR, size=8.0)

    py, ph = 0.56, 6.24
    z1_x, z1_w = 0.22, 2.48
    z2_x, z2_w = 2.98, 3.62
    z3_x, z3_w = 6.96, 3.06
    z4_x, z4_w = 10.30, 2.81

    add_card(slide, z1_x, py, z1_w, ph, fill=ICE_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)
    add_card(slide, z2_x, py, z2_w, ph, fill=MINT_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)
    add_card(slide, z3_x, py, z3_w, ph, fill=LAV_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)
    add_card(slide, z4_x, py, z4_w, ph, fill=BLUSH_ZONE, border=HAIRLINE, border_pt=0.6, radius_in=0.16, shadow=False)

    for zx, zw, hdr, col in [
        (z1_x, z1_w, "1 · INPUT & SPARSITY", NAVY),
        (z2_x, z2_w, "2 · INVARIANT PROPAGATION", TEAL),
        (z3_x, z3_w, "3 · NEURAL & SEMANTIC FUSION", INDIGO),
        (z4_x, z4_w, "4 · OBJECTIVE & PROP. 1", CORAL_DARK),
    ]:
        add_tb(slide, zx + 0.06, py + 0.06, zw - 0.12, 0.28, [
            ([b(hdr, color=col)], {"size": 8.4, "align": PP_ALIGN.CENTER, "sa": 0}),
        ], valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)

    # ======================== ZONE 1: Input & Sparsity ========================
    c1_x, c1_w = z1_x + 0.12, z1_w - 0.24
    add_card(slide, c1_x, 0.98, c1_w, 1.72, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=NAVY)
    add_tb(slide, c1_x + 0.08, 1.06, c1_w - 0.16, 0.68, [
        ([b("Baseline Dual-Ontology x", color=NAVY)], {"size": 8.6, "sa": 2}),
        (["x ∈ {0, 1}", sup("V"), " · active V ∈ [212, 1284] (freq ≥ 40)"], {"size": 7.5, "color": SLATE}),
    ])
    add_pic_fit(slide, a["f2_tokens"], c1_x + 0.06, 1.80, c1_w - 0.12, 0.80)

    add_arrow(slide, [(c1_x + c1_w / 2, 2.71), (c1_x + c1_w / 2, 2.98)], CORAL, pt=1.5, dashed=True, arrow_size="sm")
    add_tb(slide, c1_x + c1_w / 2 + 0.06, 2.73, 0.95, 0.22, [([it("train (d̄ > 8)", color=CORAL)], {"size": 7.0, "sa": 0})], mlr=0, mtb=0)

    add_card(slide, c1_x, 3.00, c1_w, 2.40, fill=WHITE, border=BLUSH_BDR, border_pt=1.0, radius_in=0.12, shadow=True, dashed=True)
    add_tb(slide, c1_x + 0.08, 3.08, c1_w - 0.16, 1.32, [
        ([b("Adaptive Sparsity Dropout", color=CORAL_DARK)], {"size": 8.5, "sa": 3}),
        (["• Feature thinning p", sub("keep"), " ~ U(0.35, 1.0)"], {"size": 7.4, "color": SLATE, "sa": 2}),
        (["• 30% HPO block drop (parity on RawGraph/GuideOnly)"], {"size": 7.4, "color": SLATE, "sa": 2}),
        (["• Recomputes BioLORD ", b("s", color=INDIGO), " on masked x", sub("obs")], {"size": 7.4, "color": SLATE}),
    ])
    add_pic_fit(slide, a["f2_drop"], c1_x + 0.06, 4.46, c1_w - 0.12, 0.84)

    add_card(slide, c1_x, 5.58, c1_w, 1.06, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_left=SLATE)
    add_tb(slide, c1_x + 0.14, 5.66, c1_w - 0.20, 0.90, [
        ([b("Demographics  z ∈ ℝ", color=NAVY), sup("3", bold=True, color=NAVY)], {"size": 8.6, "sa": 3}),
        (["[(Age − 60)/20, 𝕀(Male), 𝕀(Female)]"], {"size": 7.4, "color": SLATE, "sa": 2}),
        ([it("Routed via bottom corridor to Block 1", color=MUTED)], {"size": 7.0}),
    ], valign=MSO_ANCHOR.MIDDLE)

    # ======================== ZONE 2: Dual-Path Propagation ========================
    p2_x, p2_w = z2_x + 0.12, 2.16
    g2_x, g2_w = z2_x + 2.48, 1.02

    # Identity skip pill
    add_card(slide, p2_x, 0.98, p2_w, 0.44, fill=WHITE, border=HAIRLINE, radius_in=0.10, shadow=True, accent_left=SLATE)
    add_tb(slide, p2_x + 0.12, 1.00, p2_w - 0.18, 0.40, [
        ([b("Identity Skip: ", color=SLATE), "observed ", b("x", color=NAVY)], {"size": 8.0, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE)

    # Consensus Graph Path (Teal + real network icon!)
    add_card(slide, p2_x, 1.56, p2_w, 1.72, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_left=TEAL)
    add_tb(slide, p2_x + 0.14, 1.64, p2_w - 0.22, 0.72, [
        ([b("Consensus Path  Ã", color=TEAL), sub("cons", bold=True, color=TEAL)], {"size": 8.6, "sa": 2}),
        ([b("sp(γ", color=NAVY), sub("c", color=NAVY), b(") · φ(x Ã", color=NAVY), sub("cons", color=NAVY), b(")", color=NAVY),
          "   init 0.35"], {"size": 7.6, "color": SLATE}),
    ])
    add_pic_fit(slide, a["net_cons"], p2_x + 0.14, 2.38, 1.15, 0.80)
    add_tb(slide, p2_x + 1.28, 2.42, 0.84, 0.74, [
        (["φ(r) = r / (‖r‖", sub("2"), "+1)"], {"size": 7.0, "color": SLATE, "sa": 2}),
        (["D", sup("−1/2"), "A", sub("cons"), "D", sup("−1/2")], {"size": 7.0, "color": MUTED}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0.01, mtb=0.01)

    # Blind-Spot Graph Path (Coral + real network icon!)
    add_card(slide, p2_x, 3.42, p2_w, 1.76, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_left=CORAL)
    add_tb(slide, p2_x + 0.14, 3.50, p2_w - 0.22, 0.72, [
        ([b("Blind-Spot Path  Ã", color=CORAL_DARK), sub("blind", bold=True, color=CORAL_DARK)], {"size": 8.6, "sa": 2}),
        ([b("sp(γ", color=NAVY), sub("b", color=NAVY), b(") · φ(x Ã", color=NAVY), sub("blind", color=NAVY), b(")", color=NAVY),
          "   init 0.35"], {"size": 7.6, "color": SLATE}),
    ])
    add_pic_fit(slide, a["net_blind"], p2_x + 0.14, 4.26, 1.15, 0.80)
    add_tb(slide, p2_x + 1.28, 4.30, 0.84, 0.74, [
        (["Empirical-Bayes"], {"size": 7.0, "color": CORAL_DARK, "bold": True, "sa": 2}),
        (["D", sup("−1/2"), "A", sub("blind"), "D", sup("−1/2")], {"size": 7.0, "color": MUTED}),
    ], valign=MSO_ANCHOR.MIDDLE, mlr=0.01, mtb=0.01)

    # Summation circle + Seen-Subspace Gate
    sum_cx, sum_cy = g2_x + g2_w / 2, 1.56
    add_oval(slide, sum_cx, sum_cy, 0.38, WHITE, NAVY, pt=1.6)
    add_tb(slide, sum_cx - 0.19, sum_cy - 0.19, 0.38, 0.38, [(["⊕"], {"size": 13.0, "color": NAVY, "bold": True, "align": PP_ALIGN.CENTER, "sa": 0})],
           valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)

    lx_c = p2_x + p2_w + 0.06
    lx_b = p2_x + p2_w + 0.13
    add_arrow(slide, [(p2_x + p2_w, 1.20), (sum_cx, 1.20), (sum_cx, sum_cy - 0.19)], SLATE, pt=1.3, arrow_size="sm")
    add_arrow(slide, [(p2_x + p2_w, 2.40), (lx_c, 2.40), (lx_c, sum_cy - 0.04), (sum_cx - 0.19, sum_cy - 0.04)], TEAL, pt=1.5, arrow_size="sm")
    add_arrow(slide, [(p2_x + p2_w, 4.25), (lx_b, 4.25), (lx_b, sum_cy + 0.06), (sum_cx - 0.17, sum_cy + 0.06)], CORAL, pt=1.5, arrow_size="sm")
    add_arrow(slide, [(sum_cx, sum_cy + 0.19), (sum_cx, 2.04)], NAVY, pt=1.5, arrow_size="sm")

    add_card(slide, g2_x, 2.06, g2_w, 3.12, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=NAVY)
    add_pill(slide, g2_x + 0.08, 2.18, g2_w - 0.16, 0.34, ["⊙ m", sub("seen")], SKY_BG, NAVY, SKY_BDR, size=8.4)
    add_tb(slide, g2_x + 0.06, 2.60, g2_w - 0.12, 2.48, [
        ([b("Seen-Subspace\nGate", color=NAVY)], {"size": 8.0, "align": PP_ALIGN.CENTER, "sa": 4}),
        (["count", sub("train"), " ≥ 10"], {"size": 7.5, "color": TEAL, "bold": True, "align": PP_ALIGN.CENTER, "sa": 6}),
        (["Blocks untrained target columns; projects target HPO into source subspace."], {"size": 7.1, "color": SLATE, "ls": 1.15}),
    ], mlr=0.02, mtb=0.01)

    # Bottom Excluded Spurious Card
    add_card(slide, p2_x, 5.58, z2_w - 0.24, 1.06, fill=WHITE, border=MUTED, border_pt=1.0, radius_in=0.12, shadow=False, dashed=True)
    add_tb(slide, p2_x + 0.10, 5.66, 0.34, 0.90, [(["✕"], {"size": 17.0, "color": CORAL, "bold": True, "align": PP_ALIGN.CENTER, "sa": 0})],
           valign=MSO_ANCHOR.MIDDLE, mlr=0, mtb=0)
    add_tb(slide, p2_x + 0.44, 5.64, z2_w - 0.78, 0.94, [
        ([b("Excluded Spurious  Ã", color=SLATE), sub("spur", bold=True, color=SLATE), " = D", sup("−1/2"), "A", sub("spur"), "D", sup("−1/2")],
         {"size": 8.1, "sa": 2}),
        (["Sign-flip / cv", sub("τ"), " ≥ 1.0 · Blocked from forward pass; enters L", sub("orth"), " & Prop. 1 only"],
         {"size": 7.3, "color": MUTED, "ls": 1.12}),
    ], valign=MSO_ANCHOR.MIDDLE)

    # ======================== ZONE 3: Neural & Semantic Fusion ========================
    c3_x, c3_w = z3_x + 0.12, z3_w - 0.34

    # Block 1 Card
    add_card(slide, c3_x, 0.98, c3_w, 1.56, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=NAVY)
    add_tb(slide, c3_x + 0.10, 1.08, c3_w - 0.20, 0.34, [
        ([b("BaseClinicalNet Block 1", color=NAVY), "  [x̃, z] ∈ ℝ", sup("V+3")], {"size": 8.5, "sa": 0}),
    ], mlr=0, mtb=0)
    # Sleek stacked neural slabs inside card
    add_pill(slide, c3_x + 0.12, 1.44, c3_w - 0.24, 0.34, ["Linear(V+3 → 128)   [W ∈ ℝ", sup("128×V"), "]"], SKY_BG, NAVY, SKY_BDR, size=7.6)
    add_pill(slide, c3_x + 0.12, 1.84, c3_w - 0.24, 0.28, "LayerNorm  →  GELU  →  Dropout(0.25)", SLATE_BG, SLATE, None, size=7.3, bold=False)
    add_tb(slide, c3_x + 0.12, 2.18, c3_w - 0.24, 0.28, [
        ([b("Output:  h", color=NAVY), sub("1", bold=True, color=NAVY), b(" ∈ ℝ", color=NAVY), sup("128", bold=True, color=NAVY)],
         {"size": 8.0, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE)

    # Frozen BioLORD Ontology Branch
    add_card(slide, c3_x, 2.80, c3_w, 1.84, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=INDIGO)
    add_tb(slide, c3_x + 0.10, 2.90, c3_w - 0.20, 0.44, [
        ([b("Frozen BioLORD-2023-M Branch", color=INDIGO)], {"size": 8.5, "sa": 1}),
        ([it("Optional · Zero Patient Data · 21,054 public ICD/HPO defs", color=MUTED)], {"size": 7.1}),
    ], mlr=0, mtb=0)
    add_pill(slide, c3_x + 0.12, 3.42, c3_w - 0.24, 0.32, ["L2-Mean Pool: s ∈ ℝ", sup("768"), " (from masked x", sub("obs"), ")"], LAV_BG, INDIGO, LAV_BDR, size=7.4)
    add_pill(slide, c3_x + 0.12, 3.82, c3_w - 0.24, 0.32, "Linear(768 → 64) → LayerNorm → GELU → Drop", SLATE_BG, SLATE, None, size=7.2, bold=False)
    add_tb(slide, c3_x + 0.12, 4.22, c3_w - 0.24, 0.32, [
        ([b("Output:  h", color=INDIGO), sub("sem", bold=True, color=INDIGO), b(" ∈ ℝ", color=INDIGO), sup("64", bold=True, color=INDIGO)],
         {"size": 8.0, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE)

    # Intermediate Fusion & Calibrated Head
    add_card(slide, c3_x, 4.92, c3_w, 1.72, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=CORAL)
    add_tb(slide, c3_x + 0.10, 5.02, c3_w - 0.20, 0.28, [
        ([b("Intermediate Fusion & Calibrated Head", color=NAVY)], {"size": 8.4, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], mlr=0, mtb=0)
    add_pill(slide, c3_x + 0.12, 5.34, c3_w - 0.24, 0.30, ["Concat [h", sub("1"), " ∥ h", sub("sem"), "] ∈ ℝ", sup("192"), "  (or ℝ", sup("128"), ")"], SKY_BG, NAVY, SKY_BDR, size=7.5)
    add_pill(slide, c3_x + 0.12, 5.70, c3_w - 0.24, 0.30, "Block 2 (128) → Linear(1) → Internal Temp. T", SLATE_BG, SLATE, None, size=7.3, bold=False)
    add_pill(slide, c3_x + 0.18, 6.10, c3_w - 0.36, 0.42, "Calibrated Risk:  p̂ = σ(logit / T) ∈ (0, 1)", BLUSH_BG, CORAL_DARK, BLUSH_BDR, size=8.4)

    # Intra-Zone 3 merge connectors
    h1_x = c3_x + c3_w + 0.12
    add_arrow(slide, [(c3_x + c3_w, 2.30), (h1_x, 2.30), (h1_x, 5.48), (c3_x + c3_w, 5.48)], NAVY, pt=1.5, arrow_size="sm")
    add_tb(slide, h1_x - 0.11, 3.60, 0.22, 0.26, [([b("h", color=NAVY), sub("1", bold=True, color=NAVY)], {"size": 7.4, "align": PP_ALIGN.CENTER, "sa": 0})],
           valign=MSO_ANCHOR.MIDDLE, fill=LAV_ZONE, mlr=0, mtb=0)
    add_arrow(slide, [(c3_x + c3_w / 2, 4.65), (c3_x + c3_w / 2, 4.91)], INDIGO, pt=1.5, arrow_size="sm")

    # ======================== ZONE 4: Objective & Proposition 1 ========================
    c4_x, c4_w = z4_x + 0.10, z4_w - 0.20

    # Top Card: Complete Normalized Eq. (4) Objective
    add_card(slide, c4_x, 0.98, c4_w, 2.48, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=NAVY)
    add_tb(slide, c4_x + 0.08, 1.06, c4_w - 0.16, 0.40, [
        ([b("Normalized Training Objective", color=NAVY)], {"size": 8.6, "sa": 1}),
        ([it("6-epoch linear anneal (Eq. 4)", color=MUTED)], {"size": 7.2}),
    ], mlr=0, mtb=0)
    add_tb(slide, c4_x + 0.08, 1.50, c4_w - 0.16, 0.54, [
        ([b("L", color=NAVY), sub("total", bold=True, color=NAVY), " = L", sub("BCE"), " + λ", sub("vrex"), "Var", sub("e"), "(L", sub("e"), ")"],
         {"size": 7.7, "align": PP_ALIGN.CENTER, "sa": 1}),
        (["+ λ", sub("inv"), "L", sub("inv"), "(W) + λ", sub("orth"), "L", sub("orth"), "(W)"],
         {"size": 7.7, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, fill=SKY_BG, border=SKY_BDR, border_pt=0.7)
    add_tb(slide, c4_x + 0.08, 2.12, c4_w - 0.16, 1.28, [
        ([b("L", color=TEAL), sub("inv", color=TEAL), "(W) = [Σ(Ã", sub("inv"), ")", sub("uv"), "(1−cos(w", sub("u"), ",w", sub("v"), "))]/[Σ(Ã", sub("inv"), ")", sub("uv"), "+ε]"],
         {"size": 6.95, "color": INK, "sa": 3, "ls": 1.08}),
        (["Ã", sub("inv"), " = Ã", sub("cons"), " + σ(α)Ã", sub("blind"), "   (λ", sub("inv"), "=0.03)"],
         {"size": 7.2, "color": TEAL, "bold": True, "sa": 4}),
        ([b("L", color=CORAL), sub("orth", color=CORAL), "(W) = [Σ(Ã", sub("spur"), ")", sub("uv"), "cos", sup("2"), "(w", sub("u"), ",w", sub("v"), ")]/[Σ(Ã", sub("spur"), ")", sub("uv"), "+ε]"],
         {"size": 6.95, "color": INK, "sa": 3, "ls": 1.08}),
        (["λ", sub("orth"), "=0.015 · λ", sub("vrex"), "=0.15 (0 if |E|=1)"], {"size": 7.1, "color": SLATE}),
    ], mlr=0.02, mtb=0.01)

    # Bottom Card: Proposition 1 Exact Geometry
    add_card(slide, c4_x, 3.62, c4_w, 3.02, fill=WHITE, border=HAIRLINE, radius_in=0.12, shadow=True, accent_top=CORAL)
    add_tb(slide, c4_x + 0.08, 3.70, c4_w - 0.16, 0.28, [
        ([b("Proposition 1 · Covariance Shift", color=CORAL_DARK)], {"size": 8.6, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], mlr=0, mtb=0)
    add_tb(slide, c4_x + 0.08, 4.00, c4_w - 0.16, 0.56, [
        ([b("tr(Cov", color=NAVY), sub("e2", color=NAVY), b("(Wx) − Cov", color=NAVY), sub("e1", color=NAVY), b("(Wx))", color=NAVY)],
         {"size": 7.4, "align": PP_ALIGN.CENTER, "sa": 1}),
        (["= Σ", sub("u"), "‖w", sub("u"), "‖", sub("2"), sup("2"), "ΔΣ", sub("uu"), " + Σ", sub("u≠v"), "⟨w", sub("u"), ",w", sub("v"), "⟩ΔΣ", sub("uv")],
         {"size": 7.4, "color": NAVY, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, fill=BLUSH_BG, border=BLUSH_BDR, border_pt=0.7)
    add_pic_fit(slide, a["f2_prop1"], c4_x + 0.06, 4.60, c4_w - 0.12, 1.12)
    add_tb(slide, c4_x + 0.08, 5.74, c4_w - 0.16, 0.86, [
        (["• Off-diagonal ", b("ΔΣ", color=CORAL), sub("uv", color=CORAL), " on A", sub("spur"), " drives OOD drift"], {"size": 7.2, "color": SLATE, "sa": 2.5, "ls": 1.1}),
        (["• Blocking A", sub("spur"), " + propagating Ã", sub("inv"), " preserves norms ‖w", sub("u"), "‖", sub("2")], {"size": 7.2, "color": SLATE, "ls": 1.1}),
    ], mlr=0.02, mtb=0.01)

    # ======================== INTER-ZONE CLEAN FLOW ARROWS ========================
    # Zone 1 -> Zone 2
    b12_x = 2.83
    add_arrow(slide, [(c1_x + c1_w, 1.84), (b12_x, 1.84)], NAVY, pt=1.4, arrow=False)
    add_tb(slide, 2.58, 1.60, 0.28, 0.22, [([it("eval", color=NAVY)], {"size": 6.6, "align": PP_ALIGN.CENTER, "sa": 0})], mlr=0, mtb=0)
    add_arrow(slide, [(c1_x + c1_w, 4.20), (b12_x, 4.20)], CORAL, pt=1.4, dashed=True, arrow=False)
    add_arrow(slide, [(b12_x, 1.20), (b12_x, 4.20)], NAVY, pt=1.4, arrow=False)
    add_arrow(slide, [(b12_x, 1.20), (p2_x, 1.20)], SLATE, pt=1.4, arrow_size="sm")
    add_arrow(slide, [(b12_x, 2.40), (p2_x, 2.40)], TEAL, pt=1.5, arrow_size="sm")
    add_arrow(slide, [(b12_x, 4.20), (p2_x, 4.20)], CORAL, pt=1.5, arrow_size="sm")

    # Unbroken Indigo x_obs corridor from Zone 1 post-dropout -> Zone 3 BioLORD (ZERO floating badge!)
    xobs_y = 5.36
    xobs_up_x = 6.84
    add_arrow(slide, [(b12_x, 4.20), (b12_x, xobs_y), (xobs_up_x, xobs_y), (xobs_up_x, 3.68), (c3_x, 3.68)],
              INDIGO, pt=1.6, arrow_size="med")
    add_tb(slide, 3.85, xobs_y - 0.13, 2.35, 0.26, [
        ([b("x", color=INDIGO), sub("obs", bold=True, color=INDIGO), " (post-dropout → BioLORD)"],
         {"size": 7.3, "color": INDIGO, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, fill=MINT_ZONE, mlr=0.02, mtb=0)

    # Zone 2 Gate -> Zone 3 Block 1 (x̃)
    add_arrow(slide, [(g2_x + g2_w, 2.04), (c3_x, 2.04)], NAVY, pt=1.7, arrow_size="med")
    add_tb(slide, 6.56, 1.76, 0.44, 0.26, [([b("x̃ ∈ ℝ", color=NAVY), sup("V", color=NAVY)], {"size": 7.5, "align": PP_ALIGN.CENTER, "sa": 0})], mlr=0, mtb=0)

    # Bottom Slate Demographics Corridor z -> Block 1 (clean break at xobs_y)
    z_y = 7.08
    z_up_x = 6.72
    add_arrow(slide, [(c1_x + c1_w / 2, 6.65), (c1_x + c1_w / 2, z_y), (z_up_x, z_y), (z_up_x, xobs_y + 0.08)],
              SLATE, pt=1.4, arrow=False)
    add_arrow(slide, [(z_up_x, xobs_y - 0.08), (z_up_x, 2.36), (c3_x, 2.36)],
              SLATE, pt=1.4, arrow_size="med")
    add_tb(slide, 3.60, z_y - 0.14, 2.45, 0.28, [
        ([b("Demographics skip:  z ∈ ℝ", color=SLATE), sup("3", bold=True, color=SLATE)], {"size": 7.6, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.MIDDLE, fill=WHITE, mlr=0.03, mtb=0)

    # Zone 3 Block 1 W -> Zone 4 Objective
    add_arrow(slide, [(c3_x + c3_w, 1.60), (c4_x, 1.60)], NAVY, pt=1.4, dashed=True, arrow_size="med")
    add_tb(slide, 9.88, 1.18, 0.44, 0.40, [
        ([b("W", color=NAVY)], {"size": 7.6, "align": PP_ALIGN.CENTER, "sa": 0}),
        (["cols"], {"size": 6.6, "color": SLATE, "align": PP_ALIGN.CENTER, "sa": 0}),
    ], valign=MSO_ANCHOR.BOTTOM, mlr=0, mtb=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


def main() -> None:
    assets = generate_all_assets(THUMB_DIR)
    for fn, builder in [
        ("graphical_abstract.pptx", build_graphical_abstract),
        ("fig1_gamcd_framework_overview.pptx", build_fig1),
        ("fig2_gamcd_net_architecture.pptx", build_fig2),
    ]:
        out_p = OUT_DIR / fn
        builder(out_p, assets)
        print(f"Generated: {out_p}")


if __name__ == "__main__":
    main()
