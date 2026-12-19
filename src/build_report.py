"""Generate a polished Spotter ML Assessment report (DOCX) and refresh model_comparison.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCORER_CHART = ROOT / "scorer_results" / "candidate_december.png"
OUT_DOCX = ROOT / "Spotter_ML_Assessment_Report.docx"

TEAL_HEX = "064A56"
TEAL_RGB = RGBColor(0x06, 0x4A, 0x56)
DARK_RGB = RGBColor(0x1E, 0x29, 0x2E)
MUTED_RGB = RGBColor(0x52, 0x65, 0x6C)


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def refresh_model_comparison(metrics: dict) -> None:
    m = metrics["temporal_holdout_sep_oct"]
    order = [
        ("Baseline_Ridge", "Baseline\nRidge"),
        ("Trap_HGB_with_quote_signal", "Trap HGB\n(quote_sig)"),
        ("HGB_MAE_direct", "Direct HGB\n(no trend)"),
        ("Parametric_Huber_log", "Stage 1\nHuber"),
        ("Hybrid_2Stage_log", "2-Stage\nHybrid"),
        ("Final_Hybrid_Ensemble", "Final 3-Stage\nEnsemble"),
    ]
    labels = [lbl for _, lbl in order]
    maes = [m[k]["MAE_clean"] for k, _ in order]
    mapes = [m[k]["MAPE_clean"] for k, _ in order]
    colors = ["#9FB5BA", "#D95D39", "#78909C", "#4F8A94", "#236B77", "#064A56"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=160)
    b1 = axes[0].bar(labels, maes, color=colors, edgecolor="white")
    axes[0].set_title("Clean-Load MAE ($, Sep–Oct Holdout)", fontweight="bold")
    axes[0].tick_params(axis="x", labelsize=8.5, rotation=12)
    axes[0].grid(axis="y", color="#E0E6E8", linewidth=0.8)
    axes[0].spines[["top", "right"]].set_visible(False)
    for rect, val in zip(b1, maes):
        axes[0].text(rect.get_x() + rect.get_width() / 2, val + 1.0, f"${val:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    b2 = axes[1].bar(labels, mapes, color=colors, edgecolor="white")
    axes[1].set_title("Clean-Load MAPE (%, Sep–Oct Holdout)", fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=8.5, rotation=12)
    axes[1].grid(axis="y", color="#E0E6E8", linewidth=0.8)
    axes[1].spines[["top", "right"]].set_visible(False)
    for rect, val in zip(b2, mapes):
        axes[1].text(rect.get_x() + rect.get_width() / 2, val + 0.05, f"{val:.2f}%", ha="center", fontsize=8.5, fontweight="bold")

    fig.suptitle("Temporal Holdout Performance Progression (Train: Jan–Aug → Validate: Sep–Oct)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = TEAL_RGB
        run.font.name = "Calibri"


def add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.size = Pt(10)
    r1.font.color.rgb = DARK_RGB
    r2 = p.add_run(body)
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK_RGB
    p.paragraph_format.space_after = Pt(3)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], highlight_last: bool = False) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_shading(cell, TEAL_HEX)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.RIGHT
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows):
        is_last = highlight_last and r_idx == len(rows) - 1
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            if is_last:
                set_cell_shading(cell, "E6F2F4")
            elif r_idx % 2 == 1:
                set_cell_shading(cell, "F6F9FA")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(val)
            run.bold = is_last
            run.font.size = Pt(8.8)
            run.font.color.rgb = DARK_RGB


def add_figure(doc: Document, path: Path, caption: str, width_in: float = 6.35) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = MUTED_RGB


def main() -> None:
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    refresh_model_comparison(metrics)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    # Normal style font
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = DARK_RGB

    # Title Banner
    p_kicker = doc.add_paragraph()
    rk = p_kicker.add_run("SPOTTER  |  MACHINE LEARNING ENGINEER ASSESSMENT")
    rk.bold = True
    rk.font.size = Pt(9)
    rk.font.color.rgb = TEAL_RGB
    p_kicker.paragraph_format.space_after = Pt(2)

    p_title = doc.add_paragraph()
    rt = p_title.add_run("Freight Rate Prediction: Validation Strategy, Findings & Final Model Report")
    rt.bold = True
    rt.font.size = Pt(20)
    rt.font.color.rgb = DARK_RGB
    p_title.paragraph_format.space_after = Pt(4)

    p_sub = doc.add_paragraph()
    rs = p_sub.add_run(
        "Training set: 48,000 loads (Jan–Oct 2025)   •   Validation set: 12,000 loads (Nov–Dec 2025)   •   "
        "December scenario: Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb"
    )
    rs.font.size = Pt(9.2)
    rs.font.color.rgb = MUTED_RGB
    p_sub.paragraph_format.space_after = Pt(10)

    # Executive Summary Box
    tbl = doc.add_table(rows=1, cols=4)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpis = [
        ("1.24%", "Sep–Oct Holdout\nClean MAPE ($29.05 MAE)"),
        ("1.22%–1.35%", "Expanding-Window CV\nClean MAPE (Jul–Oct)"),
        ("1.42%", "Unseen-City Stress Test\n(8 Held-Out Cities)"),
        ("$837.53 → $882.74", "Dec 1–31 Forecast\n(Weekly + Q4 Surge)"),
    ]
    for i, (big, label) in enumerate(kpis):
        cell = tbl.rows[0].cells[i]
        set_cell_shading(cell, "EDF5F6")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rb = p.add_run(big + "\n")
        rb.bold = True
        rb.font.size = Pt(13)
        rb.font.color.rgb = TEAL_RGB
        rl = p.add_run(label)
        rl.font.size = Pt(8)
        rl.font.color.rgb = MUTED_RGB

    # 1. Data-Quality Audit & Key EDA Findings
    add_heading(doc, "1. Key Findings & Data-Quality Issues Addressed", level=1)
    p = doc.add_paragraph(
        "Before modeling, we audited train-test.csv (48,000 rows, Jan–Oct 2025), validation.csv (12,000 rows, Nov–Dec 2025), "
        "and december-chart-inputs.csv (31 rows, Dec 1–31). Five structural findings drove every modeling decision:"
    )
    add_bullet(
        doc,
        "Adversarial / regime-shifted feature (quote_signal): ",
        "In Jan, Feb, Mar, Jun, and Sep, quote_signal is nearly identical to rate/mile (r ≈ +0.997 on inliers). "
        "In Apr, May, Jul, and Oct, it is inverted (r ≈ −0.995). In Aug — and across BOTH validation months (Nov & Dec) — "
        "it becomes uncorrelated noise (|r| < 0.04 with distance, equipment, weight, and market_index). It is also absent from "
        "december-chart-inputs.csv. Action: dropped quote_signal completely.",
    )
    add_bullet(
        doc,
        "Sign-flipped & missing weight: ",
        "292 training rows and 145 validation rows contain negative weights (mirroring the valid 5,000–47,500 lb range). "
        "Taking abs(weight) restores the exact distribution and positive correlation with rate/mile (+0.158 vs +0.178 on clean months). "
        "An additional 300 train and 165 validation weights are missing. Action: apply abs(weight) and impute missing values with the training median.",
    )
    add_bullet(
        doc,
        "Missing market_index & regime shocks: ",
        "374 train and 249 validation rows are missing market_index. Within-day standard deviation is ~0.025 across ~160–200 daily loads, "
        "so imputing with the same-date daily mean is substantially cleaner than a global median. More importantly, deseasonalized daily "
        "market_index exhibits three sharp permanent step shocks — Apr 16 (+0.11), Jul 25 (−0.17), and Oct 03 (+0.12) — with zero jumps in Nov–Dec. "
        "The rate response to these permanent shocks (+0.43 $/mi per unit) is nearly double the smooth/weekly sensitivity (+0.25 $/mi per unit).",
    )
    add_bullet(
        doc,
        "Target outliers (~1.4% of train loads): ",
        "On clean months where quote_signal reveals true rate/mile, 0.67% of posted_rate values are corrupted downward (0.18×–0.42×) "
        "and 0.75% upward (2.25×–5.10×). Action: train Stage 1 with HuberRegressor and Stage 2 with MAE (L1) loss, and trim extreme residuals "
        "before computing Stage 3 city/lane offsets. Metrics are reported on both all loads and clean inliers (ratio within [0.70, 1.40]).",
    )
    add_bullet(
        doc,
        "Unseen cities & lanes in validation: ",
        "Validation introduces 8 unseen cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) "
        "and 736 unseen lanes not present in training. Action: avoid unregularized city one-hot dummies that break on unseen hubs; "
        "use smooth lat/lon geography in Stages 1–2 and Empirical-Bayes shrunk offsets in Stage 3 (shrinking unseen cities/lanes gracefully to 0).",
    )
    add_bullet(
        doc,
        "Linear time trend & equipment-specific quarter-end surge: ",
        "After controlling for market_index, non-quarter-end rates climb linearly at ~+$0.041/mi per 100 days (linear R² = 0.913 vs annual sin/cos R² = 0.699). "
        "Additionally, the final ~25 days of Q1 (Mar), Q2 (Jun), and Q3 (Sep) show a steep equipment-dependent surge — peaking near +$0.055/mi (Dry Van), "
        "+$0.125/mi (Reefer), and +$0.187/mi (Flatbed) on quarter-end day — before resetting to zero on day 1 of the next quarter.",
    )

    add_figure(doc, FIGURES_DIR / "quote_signal_drift.png", "Figure 1. quote_signal correlation flips sign between months in training and collapses to uncorrelated noise in Aug, Nov, and Dec.")
    add_figure(doc, FIGURES_DIR / "market_index_shocks.png", "Figure 2. Daily mean market_index showing the strong 7-day cycle (Thu peak / Sun trough) and three permanent step shocks prior to Nov 1.")
    add_figure(doc, FIGURES_DIR / "quarter_end_surge.png", "Figure 3. Consistent equipment-specific rate-per-mile surge across Q1–Q3 as days remaining until quarter end approaches zero.")

    # 2. Validation & Split Strategy
    add_heading(doc, "2. Train / Validation Split Strategy", level=1)
    doc.add_paragraph(
        "A random train/test split is invalid for this problem for three reasons: (1) it leaks same-day market shocks and "
        "allows quote_signal to memorize corrupted monthly regimes, (2) tree models fail to expose their inability to extrapolate "
        "a linear time trend, and (3) random splits hide generalization failures on unseen cities and lanes. Instead, we designed "
        "a three-part validation framework mirroring the exact production forecast (Jan–Oct → Nov–Dec):"
    )
    add_bullet(
        doc,
        "Primary 2-Month Temporal Holdout (Train: Jan 1–Aug 31 → Validate: Sep 1–Oct 31): ",
        "Matches the exact 2-month horizon of Nov–Dec, includes one quarter-end month (Sep), one post-quarter-end month (Oct), "
        "and tests out-of-sample generalization across an unseen market regime shock (Oct 03).",
    )
    add_bullet(
        doc,
        "4-Fold Expanding-Window Temporal CV (Jul, Aug, Sep, Oct): ",
        "Verifies stability across four distinct future months, including both shock months (Jul, Oct) and quarter-end (Sep).",
    )
    add_bullet(
        doc,
        "Unseen-City Stress Test (8 Held-Out Cities): ",
        "Holds out 8 entire cities from training (Albany, Bakersfield, Chattanooga, Dallas, Lubbock, New York, Salt Lake City, Syracuse) "
        "and evaluates exclusively on loads touching those cities — directly mirroring the 8 unseen cities in validation.csv.",
    )

    # 3. Model Architecture & Results
    add_heading(doc, "3. Modeling Approach & Validation Results", level=1)
    doc.add_paragraph(
        "Pure tree models cannot extrapolate the linear time trend beyond Oct 31, while pure linear models miss non-linear "
        "distance/weight/spatial interactions. Our final solution is a 50/50 ensemble of two 3-Stage Hybrid Trend-Decomposed "
        "models (one trained in log-RPM space for multiplicative pricing, one in linear RPM space), then multiplied by distance:"
    )
    add_bullet(
        doc,
        "Stage 1 — Robust Parametric Base (HuberRegressor): ",
        "Fits linear time trend, decomposed market_index terms (mi_smooth, mi_jump, mi_weekly, mi_dev), equipment-specific "
        "quarter-end ramps, distance/weight curves, and global lat/lon slopes — ensuring clean extrapolation into Nov–Dec.",
    )
    add_bullet(
        doc,
        "Stage 2 — Non-Linear Spatial Residual Booster (HistGradientBoostingRegressor, MAE loss): ",
        "Predicts Stage 1 residuals using pure spatial geometry (pickup/delivery lat/lon, haversine distance, circuity, "
        "midpoint, bearing sin/cos), distance, weight, equipment, dow, mi_weekly, and mi_dev. Deliberately excludes raw time t "
        "and raw city IDs so it extrapolates stably and generalizes to unseen cities.",
    )
    add_bullet(
        doc,
        "Stage 3 — Empirical-Bayes City & Lane Offsets: ",
        "Applies heavily shrunk residual offsets (k_city = 25, k_lane = 12, trimmed to |r| ≤ 0.25) for pickup city, delivery city, "
        "and (pickup, delivery) lane. Captures persistent lane premiums on seen routes while shrinking smoothly to 0 on unseen cities/lanes.",
    )

    # Table 1: Temporal holdout comparison
    t_res = metrics["temporal_holdout_sep_oct"]
    rows_t = []
    name_map = [
        ("Baseline_Ridge", "Baseline Ridge (cleaned, basic)"),
        ("Trap_HGB_with_quote_signal", "Trap HGB (with quote_signal)"),
        ("HGB_MAE_direct", "Direct HGB (MAE loss, no trend decomp)"),
        ("Parametric_Huber_log", "Stage 1 Only: HuberRegressor (log-RPM)"),
        ("Hybrid_2Stage_log", "2-Stage Hybrid (pure spatial, log-RPM)"),
        ("Hybrid_3Stage_log_EB", "3-Stage Hybrid (log-RPM + EB offsets)"),
        ("Hybrid_3Stage_rpm_EB", "3-Stage Hybrid (RPM + EB offsets)"),
        ("Final_Hybrid_Ensemble", "Final 3-Stage Hybrid Ensemble (50/50)"),
    ]
    for key, label in name_map:
        r = t_res[key]
        rows_t.append([
            label,
            f"${r['MAE_all']:.2f}",
            f"${r['RMSE_all']:.2f}",
            f"${r['MAE_clean']:.2f}",
            f"{r['MAPE_clean']:.2f}%",
            f"{r['R2_all']:.4f}",
        ])
    p_tbl1 = doc.add_paragraph()
    p_tbl1.add_run("Table 1. Primary 2-Month Temporal Holdout (Train: Jan–Aug → Validate: Sep–Oct, n = 9,523)").bold = True
    add_table(doc, ["Model", "MAE (All)", "RMSE (All)", "MAE (Clean)", "MAPE (Clean)", "R² (All)"], rows_t, highlight_last=True)

    # Table 2: Expanding CV & Unseen city
    p_tbl2 = doc.add_paragraph()
    p_tbl2.paragraph_format.space_before = Pt(8)
    p_tbl2.add_run("Table 2. Expanding-Window Temporal CV & Unseen-City Stress Test (Final Ensemble)").bold = True
    rows_cv = []
    for label, r in metrics["expanding_window_cv"].items():
        rows_cv.append([f"Expanding Fold: {label}", f"${r['MAE_all']:.2f}", f"${r['MAE_clean']:.2f}", f"{r['MAPE_clean']:.2f}%", f"{r['R2_all']:.4f}"])
    uc = metrics["unseen_city_stress_test"]["metrics"]["Final_Hybrid_Ensemble"]
    rows_cv.append(["Unseen-City Test (8 held-out cities)", f"${uc['MAE_all']:.2f}", f"${uc['MAE_clean']:.2f}", f"{uc['MAPE_clean']:.2f}%", f"{uc['R2_all']:.4f}"])
    add_table(doc, ["Evaluation Split", "MAE (All)", "MAE (Clean)", "MAPE (Clean)", "R² (All)"], rows_cv, highlight_last=False)

    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_before = Pt(4)
    rn = p_note.add_run(
        "Note: Raw city one-hot dummies were also evaluated and rejected after degrading unseen-city clean MAE from ~$38 to ~$54 (2.08% MAPE). "
        "Note also that clean-load error (~1.24% MAPE) approaches the dataset's intrinsic noise floor (~1.0%). "
        "In the Sep–Oct holdout, September (quarter-end) achieved $29.62 clean MAE (1.26% MAPE) and October (post-quarter) achieved $28.51 (1.23% MAPE)."
    )
    rn.italic = True
    rn.font.size = Pt(8.7)
    rn.font.color.rgb = MUTED_RGB

    add_figure(doc, FIGURES_DIR / "model_comparison.png", "Figure 4. Clean-load MAE and MAPE progression on the 2-month temporal holdout (Sep–Oct 2025).")
    add_figure(doc, FIGURES_DIR / "residual_diagnostics.png", "Figure 5. Actual vs predicted rates and symmetric zero-centered residual distribution on Sep–Oct inliers.")

    # 4. Official Scorer Chart: Fixed December 2025 Scenario
    doc.add_page_break()
    add_heading(doc, "4. Fixed December 2025 Prediction Chart (score.py)", level=1)
    dec_s = metrics["december_chart_summary"]
    doc.add_paragraph(
        "Because december-chart-inputs.csv omits coordinates, market_index, and quote_signal, inference populates "
        "Lexington and Fort Wayne coordinates from the deterministic city lookup table, sets mi_dev = 0 (neutral load-level "
        "expectation), and pulls the denoised daily market_index components (mi_smooth, mi_weekly, mi_jump) for Dec 1–31 "
        "from validation.csv (~195 loads/day). The official chart produced by score.py is embedded below:"
    )
    add_figure(doc, SCORER_CHART, "Figure 6. Official scorer_results/candidate_december.png — Lexington to Fort Wayne | 360 mi | Dry Van | 32,000 lb.", width_in=6.55)

    p_dec = doc.add_paragraph()
    p_dec.add_run("December 2025 forecast highlights: ").bold = True
    p_dec.add_run(
        f"Dec 1 starts at ${dec_s['dec_01']:.2f}, mid-month Dec 15 reaches ${dec_s['dec_15']:.2f}, and quarter-end Dec 31 peaks at "
        f"${dec_s['dec_31']:.2f} (overall range ${dec_s['min']:.2f}–${dec_s['max']:.2f}, mean ${dec_s['mean']:.2f}). "
        "The curve cleanly captures three real market drivers learned from Jan–Oct data: (1) the strong 7-day weekly rhythm "
        "(Thursday peaks, Sunday troughs), (2) the gentle upward linear trend, and (3) the Q4 quarter-end Dry Van surge over the final ~25 days."
    )

    # 5. Final Output Verification & Reproducibility
    add_heading(doc, "5. Final Deliverables & Reproducibility", level=1)
    vp = metrics["validation_predictions_summary"]
    add_bullet(
        doc,
        "validation_predictions.csv: ",
        f"12,000 rows matching TE-000001 to TE-012000, exact header load_id,predicted_rate, zero nulls, all positive "
        f"(min ${vp['min']:.2f}, median ${vp['median']:.2f}, mean ${vp['mean']:.2f}, max ${vp['max']:.2f}).",
    )
    add_bullet(
        doc,
        "december-chart-inputs.csv: ",
        "31 rows (2025-12-01 to 2025-12-31) with exact required 7 columns and positive predicted_rate values.",
    )
    add_bullet(
        doc,
        "Official scorer validation: ",
        "Executed `python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv` — passed with 0 errors and generated scorer_results/candidate_december.png.",
    )
    add_bullet(
        doc,
        "How to reproduce: ",
        "Install dependencies with `python -m pip install -r requirements.txt`, run `python src/train_and_predict.py` to execute validation, retrain on all 48,000 rows, and regenerate outputs/charts, then run `score.py` to verify.",
    )

    doc.save(OUT_DOCX)
    print(f"Saved report: {OUT_DOCX}")


if __name__ == "__main__":
    main()
