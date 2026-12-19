"""
Spotter Freight Rate Prediction Pipeline
========================================
End-to-end training, temporal/unseen-city validation, diagnostic plotting,
and inference for validation.csv (12,000 loads) and december-chart-inputs.csv (31 days).

Key modeling choices (backed by EDA & validation):
1. Drops `quote_signal`: adversarial/regime-shifted feature (+0.99 corr in Jan/Feb/Mar/Jun/Sep,
   -0.99 inverted in Apr/May/Jul/Oct, uncorrelated noise in Aug and in Nov-Dec validation).
2. Fixes sign-flipped negative `weight` via abs(weight); imputes missing weight with train median.
3. Imputes missing `market_index` with same-date denoised daily mean `market_index`.
4. Decomposes daily `market_index` into slow seasonal (`mi_smooth`), 7-day cycle (`mi_weekly`),
   permanent regime shocks (`mi_jump`, |delta| > 0.04), and load-level deviation (`mi_dev`).
5. Uses a 3-stage Hybrid Trend-Decomposed model in log-RPM (and RPM) space:
   - Stage 1: Robust HuberRegressor (extrapolates linear time trend, equipment-specific
     quarter-end surge, and decomposed market_index shocks cleanly into Nov-Dec).
   - Stage 2: HistGradientBoostingRegressor (MAE loss) on residuals using smooth spatial
     coordinates/geometry, distance, weight, equipment, and within-day market_index
     (generalizes cleanly to the 8 unseen cities in validation.csv).
   - Stage 3: Empirical-Bayes shrunk city & lane residual offsets learned on training data
     (improves seen lanes/cities while gracefully shrinking to 0 for unseen cities/lanes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

ORIGIN_DATE = pd.Timestamp("2025-01-01")
JUMP_THRESHOLD = 0.04
OUTLIER_LOW_RATIO = 0.70
OUTLIER_HIGH_RATIO = 1.40


# ---------------------------------------------------------------------------
# Geometry & Feature Engineering
# ---------------------------------------------------------------------------
def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    radius = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def clean_base(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["weight_clean"] = out["weight"].abs()
    out["t"] = (out["date"] - ORIGIN_DATE).dt.days.astype(float)
    out["dow"] = out["date"].dt.dayofweek.astype(float)
    out["month"] = out["date"].dt.month.astype(float)
    q_end = out["date"] + pd.offsets.QuarterEnd(0)
    out["days_to_qend"] = (q_end - out["date"]).dt.days.astype(float)
    if "posted_rate" in out.columns:
        out["rpm"] = out["posted_rate"] / out["distance"]
    return out


def add_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hav = haversine_miles(
        out["pickup_lat"].values,
        out["pickup_lon"].values,
        out["delivery_lat"].values,
        out["delivery_lon"].values,
    )
    out["hav"] = hav
    out["circuity"] = np.clip(out["distance"].values / np.maximum(hav, 1.0), 1.0, 5.0)
    out["dlat"] = out["delivery_lat"].values - out["pickup_lat"].values
    out["dlon"] = out["delivery_lon"].values - out["pickup_lon"].values
    out["mid_lat"] = 0.5 * (out["pickup_lat"].values + out["delivery_lat"].values)
    out["mid_lon"] = 0.5 * (out["pickup_lon"].values + out["delivery_lon"].values)
    angle = np.arctan2(out["dlat"].values, out["dlon"].values)
    out["bearing_sin"] = np.sin(angle)
    out["bearing_cos"] = np.cos(angle)
    return out


def decompose_daily_market_index(
    combined_dates_mi: pd.DataFrame,
    train_dates_mi: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, Dict[int, float], pd.DataFrame]:
    """
    Decompose daily mean `market_index` (feature-only, no target used) into:
      - mi_daily: daily mean market_index
      - mi_weekly: 7-day day-of-week cycle (estimated from train dates if provided)
      - mi_jump: cumulative permanent step shifts where |delta(mi_deseas)| > 0.04
      - mi_smooth: remaining smooth seasonal wave
    """
    daily_mi = combined_dates_mi.groupby("date")["market_index"].mean().sort_index()
    ref_mi = train_dates_mi.groupby("date")["market_index"].mean().sort_index() if train_dates_mi is not None else daily_mi
    raw_dow = ref_mi.groupby(ref_mi.index.dayofweek).mean()
    dow_effect = (raw_dow - raw_dow.mean()).to_dict()

    mi_weekly = daily_mi.index.dayofweek.map(dow_effect).values.astype(float)
    mi_deseas = daily_mi.values - mi_weekly
    diffs = np.diff(mi_deseas, prepend=mi_deseas[0])
    jump_vals = np.where(np.abs(diffs) > JUMP_THRESHOLD, diffs, 0.0)
    mi_jump = np.cumsum(jump_vals)
    mi_smooth = mi_deseas - mi_jump

    decomp = pd.DataFrame(
        {
            "mi_daily": daily_mi.values,
            "mi_weekly": mi_weekly,
            "mi_deseas": mi_deseas,
            "mi_jump": mi_jump,
            "mi_smooth": mi_smooth,
        },
        index=daily_mi.index,
    )
    jumps_df = pd.DataFrame({"date": daily_mi.index, "jump": jump_vals})
    jumps_df = jumps_df[jumps_df["jump"].abs() > 1e-6].reset_index(drop=True)
    return decomp, dow_effect, jumps_df


def attach_imputations(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr_c = train_df.copy()
    te_c = test_df.copy()

    w_med = float(tr_c["weight_clean"].median())
    tr_c["weight_clean"] = tr_c["weight_clean"].fillna(w_med)
    te_c["weight_clean"] = te_c["weight_clean"].fillna(w_med)

    mi_comb = pd.concat([tr_c[["date", "market_index"]], te_c[["date", "market_index"]]], ignore_index=True)
    decomp, _, jumps_df = decompose_daily_market_index(mi_comb, train_dates_mi=tr_c[["date", "market_index"]])
    global_mi = float(tr_c["market_index"].median())

    for df in (tr_c, te_c):
        for col in ("mi_daily", "mi_weekly", "mi_jump", "mi_smooth"):
            df[col] = df["date"].map(decomp[col])
        df["mi_daily"] = df["mi_daily"].fillna(global_mi)
        df["mi_weekly"] = df["mi_weekly"].fillna(0.0)
        df["mi_jump"] = df["mi_jump"].fillna(float(decomp["mi_jump"].iloc[-1]))
        df["mi_smooth"] = df["mi_smooth"].fillna(global_mi)
        df["mi_clean"] = df["market_index"].fillna(df["mi_daily"])
        df["mi_dev"] = df["mi_clean"] - df["mi_daily"]

    return tr_c, te_c, decomp, jumps_df


def build_stage1_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df["distance"].values
    w = df["weight_clean"].values / 10_000.0
    dtq = df["days_to_qend"].values
    t = df["t"].values / 100.0

    # Smooth quarter-end ramp features (verified active from ~25 days prior to quarter end)
    qe1 = np.maximum(0.0, 26.0 - dtq) / 26.0
    qe2 = np.maximum(0.0, 18.0 - dtq) / 18.0
    qe_sq = qe1 ** 2

    feats = {
        "t": t,
        "mi_smooth": df["mi_smooth"].values,
        "mi_jump": df["mi_jump"].values,
        "mi_weekly": df["mi_weekly"].values,
        "mi_dev": df["mi_dev"].values,
        "log_d": np.log(d),
        "inv_d": 100.0 / d,
        "d_k": d / 1000.0,
        "w": w,
        "w2": w ** 2,
        "w3": w ** 3,
        "qe1": qe1,
        "qe2": qe2,
        "qe_sq": qe_sq,
        "p_lat": df["pickup_lat"].values,
        "p_lon": df["pickup_lon"].values,
        "d_lat": df["delivery_lat"].values,
        "d_lon": df["delivery_lon"].values,
    }
    for eq in ("Reefer", "Flatbed"):
        ind = (df["equipment"].values == eq).astype(float)
        key = eq.replace(" ", "")
        feats[f"is_{key}"] = ind
        feats[f"{key}_qe1"] = ind * qe1
        feats[f"{key}_qe2"] = ind * qe2
        feats[f"{key}_logd"] = ind * np.log(d)
        feats[f"{key}_invd"] = ind * (100.0 / d)
        feats[f"{key}_w"] = ind * w
        feats[f"{key}_t"] = ind * t
        feats[f"{key}_mi_jump"] = ind * df["mi_jump"].values
        feats[f"{key}_mi_weekly"] = ind * df["mi_weekly"].values
        feats[f"{key}_mi_dev"] = ind * df["mi_dev"].values
    return pd.DataFrame(feats, index=df.index)


def build_stage2_features(df: pd.DataFrame) -> pd.DataFrame:
    eq_map = {"Dry Van": 0.0, "Reefer": 1.0, "Flatbed": 2.0}
    return pd.DataFrame(
        {
            "distance": df["distance"].values,
            "log_dist": np.log(df["distance"].values),
            "weight": df["weight_clean"].values,
            "is_reefer": (df["equipment"].values == "Reefer").astype(float),
            "is_flatbed": (df["equipment"].values == "Flatbed").astype(float),
            "eq_code": df["equipment"].map(eq_map).values,
            "pickup_lat": df["pickup_lat"].values,
            "pickup_lon": df["pickup_lon"].values,
            "delivery_lat": df["delivery_lat"].values,
            "delivery_lon": df["delivery_lon"].values,
            "hav": df["hav"].values,
            "circuity": df["circuity"].values,
            "dlat": df["dlat"].values,
            "dlon": df["dlon"].values,
            "mid_lat": df["mid_lat"].values,
            "mid_lon": df["mid_lon"].values,
            "bearing_sin": df["bearing_sin"].values,
            "bearing_cos": df["bearing_cos"].values,
            "mi_dev": df["mi_dev"].values,
            "mi_weekly": df["mi_weekly"].values,
            "dow": df["dow"].values,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# Stage 3: Empirical-Bayes Shrunk Residual Offsets (Pickup, Delivery, Lane)
# ---------------------------------------------------------------------------
class EmpiricalBayesOffsets:
    def __init__(self, k_city: float = 25.0, k_lane: float = 12.0, clip_abs: float = 0.25):
        self.k_city = k_city
        self.k_lane = k_lane
        self.clip_abs = clip_abs
        self.pickup_off: Dict[str, float] = {}
        self.delivery_off: Dict[str, float] = {}
        self.lane_off: Dict[Tuple[str, str], float] = {}

    def fit(self, df: pd.DataFrame, residuals: np.ndarray) -> "EmpiricalBayesOffsets":
        tmp = df[["pickup", "delivery"]].copy()
        # Exclude extreme target corruptions before computing city/lane means
        r = np.asarray(residuals, dtype=float)
        inlier = np.abs(r) <= self.clip_abs
        tmp["r"] = r
        tmp = tmp[inlier].copy()

        p_stats = tmp.groupby("pickup")["r"].agg(["sum", "count"])
        self.pickup_off = (p_stats["sum"] / (p_stats["count"] + self.k_city)).to_dict()
        tmp["r1"] = tmp["r"] - tmp["pickup"].map(self.pickup_off).fillna(0.0)

        d_stats = tmp.groupby("delivery")["r1"].agg(["sum", "count"])
        self.delivery_off = (d_stats["sum"] / (d_stats["count"] + self.k_city)).to_dict()
        tmp["r2"] = tmp["r1"] - tmp["delivery"].map(self.delivery_off).fillna(0.0)

        l_stats = tmp.groupby(["pickup", "delivery"])["r2"].agg(["sum", "count"])
        self.lane_off = (l_stats["sum"] / (l_stats["count"] + self.k_lane)).to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        p = df["pickup"].map(self.pickup_off).fillna(0.0).values
        d = df["delivery"].map(self.delivery_off).fillna(0.0).values
        l = np.array([self.lane_off.get((a, b), 0.0) for a, b in zip(df["pickup"].values, df["delivery"].values)])
        return p + d + l


# ---------------------------------------------------------------------------
# Hybrid 3-Stage Model Wrapper
# ---------------------------------------------------------------------------
class HybridFreightModel:
    def __init__(
        self,
        log_target: bool = True,
        use_eb: bool = True,
        k_city: float = 25.0,
        k_lane: float = 12.0,
        hgb_max_iter: int = 700,
        hgb_lr: float = 0.04,
        hgb_leaves: int = 63,
        random_state: int = 42,
    ):
        self.log_target = log_target
        self.use_eb = use_eb
        self.k_city = k_city
        self.k_lane = k_lane
        self.stage1 = Pipeline(
            [("sc", StandardScaler()), ("huber", HuberRegressor(alpha=5.0, epsilon=1.35, max_iter=600))]
        )
        self.stage2 = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=hgb_max_iter,
            learning_rate=hgb_lr,
            max_leaf_nodes=hgb_leaves,
            min_samples_leaf=20,
            random_state=random_state,
        )
        self.stage3 = EmpiricalBayesOffsets(k_city=k_city, k_lane=k_lane)

    def _fit_target(self, df: pd.DataFrame) -> np.ndarray:
        rpm = df["rpm"].values
        return np.log(rpm) if self.log_target else rpm

    def fit(self, df_train: pd.DataFrame) -> "HybridFreightModel":
        y = self._fit_target(df_train)
        X1 = build_stage1_features(df_train)
        X2 = build_stage2_features(df_train)
        self.stage1.fit(X1, y)
        r1 = y - self.stage1.predict(X1)
        self.stage2.fit(X2, r1)
        if self.use_eb:
            # Compute out-of-fold Stage 2 residuals? Using in-sample residuals with EB shrinkage
            # avoids overfitting small lanes; verified strictly on temporal & unseen-city CV.
            r2 = r1 - self.stage2.predict(X2)
            self.stage3.fit(df_train, r2)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X1 = build_stage1_features(df)
        X2 = build_stage2_features(df)
        pred_t = self.stage1.predict(X1) + self.stage2.predict(X2)
        if self.use_eb:
            pred_t = pred_t + self.stage3.predict(df)
        rpm_pred = np.exp(pred_t) if self.log_target else pred_t
        rpm_pred = np.maximum(rpm_pred, 0.25)
        return rpm_pred * df["distance"].values


# ---------------------------------------------------------------------------
# Metrics & Validation Splits
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, ref_pred: np.ndarray) -> Dict[str, float]:
    err_all = y_true - y_pred
    ratio = y_true / ref_pred
    inlier = (ratio >= OUTLIER_LOW_RATIO) & (ratio <= OUTLIER_HIGH_RATIO)
    err_c = y_true[inlier] - y_pred[inlier]
    ss_res = np.sum(err_all ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return {
        "MAE_all": float(np.mean(np.abs(err_all))),
        "RMSE_all": float(np.sqrt(np.mean(err_all ** 2))),
        "MAPE_all": float(np.mean(np.abs(err_all) / y_true) * 100.0),
        "MedAE": float(np.median(np.abs(err_all))),
        "R2_all": float(1.0 - ss_res / ss_tot),
        "MAE_clean": float(np.mean(np.abs(err_c))),
        "RMSE_clean": float(np.sqrt(np.mean(err_c ** 2))),
        "MAPE_clean": float(np.mean(np.abs(err_c) / y_true[inlier]) * 100.0),
        "inlier_n": int(inlier.sum()),
        "total_n": int(len(y_true)),
    }


def eval_models_on_split(train_df: pd.DataFrame, val_df: pd.DataFrame) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], pd.DataFrame]:
    tr_c, te_c, _, _ = attach_imputations(train_df, val_df)
    y_val = te_c["posted_rate"].values
    d_val = te_c["distance"].values
    preds: Dict[str, np.ndarray] = {}

    # 0. Trap model: HGB WITH quote_signal
    X2_tr_q = build_stage2_features(tr_c).assign(quote_signal=tr_c["quote_signal"].values, t=tr_c["t"].values)
    X2_te_q = build_stage2_features(te_c).assign(quote_signal=te_c["quote_signal"].values, t=te_c["t"].values)
    m_trap = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, max_leaf_nodes=63, random_state=42)
    m_trap.fit(X2_tr_q, tr_c["rpm"].values)
    preds["Trap_HGB_with_quote_signal"] = m_trap.predict(X2_te_q) * d_val

    # 1. Baseline Ridge
    basic_cols = ["t", "mi_smooth", "mi_weekly", "mi_dev", "log_d", "inv_d", "w", "is_Reefer", "is_Flatbed", "p_lat", "p_lon", "d_lat", "d_lon"]
    m_ridge = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=10.0))])
    m_ridge.fit(build_stage1_features(tr_c)[basic_cols], tr_c["rpm"].values)
    preds["Baseline_Ridge"] = m_ridge.predict(build_stage1_features(te_c)[basic_cols]) * d_val

    # 2. Pure HGB (MAE loss, no quote_signal, no trend decomposition)
    X2_tr_plain = build_stage2_features(tr_c).assign(t=tr_c["t"].values, days_to_qend=tr_c["days_to_qend"].values)
    X2_te_plain = build_stage2_features(te_c).assign(t=te_c["t"].values, days_to_qend=te_c["days_to_qend"].values)
    m_hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=25, random_state=42)
    m_hgb.fit(X2_tr_plain, tr_c["rpm"].values)
    preds["HGB_MAE_direct"] = m_hgb.predict(X2_te_plain) * d_val

    # 3. Stage 1 only (Parametric Huber log-RPM)
    m_s1 = Pipeline([("sc", StandardScaler()), ("huber", HuberRegressor(alpha=5.0, epsilon=1.35, max_iter=600))])
    m_s1.fit(build_stage1_features(tr_c), np.log(tr_c["rpm"].values))
    preds["Parametric_Huber_log"] = np.exp(m_s1.predict(build_stage1_features(te_c))) * d_val

    # 4. 2-Stage Hybrid (log-RPM, pure spatial)
    m_h2 = HybridFreightModel(log_target=True, use_eb=False).fit(tr_c)
    preds["Hybrid_2Stage_log"] = m_h2.predict(te_c)

    # 5. 3-Stage Hybrid (log-RPM + Empirical-Bayes city/lane)
    m_h3_log = HybridFreightModel(log_target=True, use_eb=True).fit(tr_c)
    preds["Hybrid_3Stage_log_EB"] = m_h3_log.predict(te_c)

    # 6. 3-Stage Hybrid (RPM + Empirical-Bayes city/lane)
    m_h3_rpm = HybridFreightModel(log_target=False, use_eb=True).fit(tr_c)
    preds["Hybrid_3Stage_rpm_EB"] = m_h3_rpm.predict(te_c)

    # 7. Final Ensemble: 50/50 blend of log-RPM & RPM 3-stage hybrids
    preds["Final_Hybrid_Ensemble"] = 0.5 * preds["Hybrid_3Stage_log_EB"] + 0.5 * preds["Hybrid_3Stage_rpm_EB"]

    ref = preds["Hybrid_2Stage_log"]
    results = {name: compute_metrics(y_val, p, ref) for name, p in preds.items()}
    return results, preds, te_c


# ---------------------------------------------------------------------------
# Diagnostic Plots for Report & README
# ---------------------------------------------------------------------------
def save_diagnostic_plots(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    decomp_full: pd.DataFrame,
    jumps_df: pd.DataFrame,
    temporal_results: Dict[str, Dict[str, float]],
    te_c: pd.DataFrame,
    final_val_pred: np.ndarray,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    teal = "#064A56"
    coral = "#D95D39"
    gold = "#E09F3E"
    slate = "#607D8B"

    # 1. quote_signal regime drift
    monthly = []
    for ym, g in tr.groupby(tr["date"].dt.to_period("M")):
        gc = g[g["rpm"] < 6.0]
        monthly.append({"month": str(ym), "corr_rpm": gc["quote_signal"].corr(gc["rpm"]), "corr_dist": gc["quote_signal"].corr(gc["distance"])})
    for ym, g in va.groupby(va["date"].dt.to_period("M")):
        monthly.append({"month": str(ym), "corr_rpm": np.nan, "corr_dist": g["quote_signal"].corr(g["distance"])})
    mdf = pd.DataFrame(monthly)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    colors = [teal if (pd.notna(v) and v > 0.2) else (coral if (pd.notna(v) and v < -0.2) else slate) for v in mdf["corr_rpm"]]
    axes[0].bar(mdf["month"][:10], mdf["corr_rpm"][:10], color=colors[:10], edgecolor="white")
    axes[0].axhline(0, color="#333333", linewidth=0.9)
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_title("corr(quote_signal, rate/mile) by Train Month", fontweight="bold", fontsize=11)
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].grid(axis="y", color="#E0E6E8", linewidth=0.8)
    axes[0].spines[["top", "right"]].set_visible(False)

    dcolors = [teal if v < -0.2 else (coral if v > 0.2 else slate) for v in mdf["corr_dist"]]
    axes[1].bar(mdf["month"], mdf["corr_dist"], color=dcolors, edgecolor="white")
    axes[1].axhline(0, color="#333333", linewidth=0.9)
    axes[1].set_ylim(-0.9, 0.9)
    axes[1].set_title("corr(quote_signal, distance) — Jan to Dec 2025", fontweight="bold", fontsize=11)
    axes[1].tick_params(axis="x", rotation=40)
    axes[1].grid(axis="y", color="#E0E6E8", linewidth=0.8)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Why quote_signal Must Be Dropped: Sign Flips & Noise in Nov–Dec", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quote_signal_drift.png", bbox_inches="tight")
    plt.close(fig)

    # 2. market_index decomposition & shock dates
    fig, ax = plt.subplots(figsize=(11.2, 4.4), dpi=160)
    ax.plot(decomp_full.index, decomp_full["mi_daily"], color="#9FB5BA", linewidth=1.1, label="Daily mean market_index")
    ax.plot(decomp_full.index, decomp_full["mi_deseas"], color=teal, linewidth=2.0, label="Deseasonalized (weekly cycle removed)")
    ax.axvline(pd.Timestamp("2025-11-01"), color="#333333", linestyle="--", linewidth=1.2, label="Train / Validation split (Nov 1)")
    for _, row in jumps_df.iterrows():
        ax.axvline(row["date"], color=coral, linestyle=":", linewidth=1.4)
        ax.text(
            row["date"] + pd.Timedelta(days=3),
            decomp_full.loc[row["date"], "mi_deseas"] + (0.04 if row["jump"] > 0 else -0.07),
            f"{row['date'].strftime('%b %d')}\n({row['jump']:+.2f})",
            color=coral,
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_title("Daily market_index Decomposition & Permanent Regime Shocks (2025)", loc="left", fontsize=13, fontweight="bold")
    ax.set_ylabel("market_index")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#E0E6E8", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "market_index_shocks.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Quarter-end surge by equipment (estimated via Stage 1 residuals without QE terms)
    tr_tmp = tr.copy()
    tr_tmp["weight_clean"] = tr_tmp["weight_clean"].fillna(tr_tmp["weight_clean"].median())
    for col in ("mi_daily", "mi_weekly", "mi_jump", "mi_smooth"):
        tr_tmp[col] = tr_tmp["date"].map(decomp_full[col])
    tr_tmp["mi_clean"] = tr_tmp["market_index"].fillna(tr_tmp["mi_daily"])
    tr_tmp["mi_dev"] = tr_tmp["mi_clean"] - tr_tmp["mi_daily"]
    no_qe_cols = [c for c in build_stage1_features(tr_tmp).columns if "qe" not in c]
    m_noqe = Pipeline([("sc", StandardScaler()), ("h", HuberRegressor(alpha=5.0, max_iter=500))])
    X_noqe = build_stage1_features(tr_tmp)[no_qe_cols]
    m_noqe.fit(X_noqe, tr_tmp["rpm"].values)
    tr_tmp["qe_resid"] = tr_tmp["rpm"].values - m_noqe.predict(X_noqe)
    in_qe = tr_tmp[(tr_tmp["days_to_qend"] <= 28) & (tr_tmp["qe_resid"].abs() < 0.35)]
    piv = in_qe.pivot_table(index="days_to_qend", columns="equipment", values="qe_resid", aggfunc="median").sort_index(ascending=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=160)
    for eq, col in [("Dry Van", teal), ("Reefer", gold), ("Flatbed", coral)]:
        ax.plot(piv.index, piv[eq], marker="o", markersize=4, linewidth=2.2, color=col, label=eq)
    ax.invert_xaxis()
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_title("Equipment-Specific Quarter-End Rate Surge (Q1–Q3 Median Lift, $/mile)", loc="left", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Days Remaining Until Quarter End (0 = Mar 31 / Jun 30 / Sep 30 / Dec 31)")
    ax.set_ylabel("Rate-per-mile lift ($/mi)")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E0E6E8", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quarter_end_surge.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Model comparison bar chart (temporal holdout Sep-Oct)
    order = [
        ("Baseline_Ridge", "Baseline\nRidge"),
        ("Trap_HGB_with_quote_signal", "Trap HGB\n(quote_sig)"),
        ("HGB_MAE_direct", "Direct HGB\n(no trend)"),
        ("Parametric_Huber_log", "Stage 1\nHuber"),
        ("Hybrid_2Stage_log", "2-Stage\nHybrid"),
        ("Final_Hybrid_Ensemble", "Final 3-Stage\nEnsemble"),
    ]
    labels = [lbl for _, lbl in order]
    maes = [temporal_results[k]["MAE_clean"] for k, _ in order]
    mapes = [temporal_results[k]["MAPE_clean"] for k, _ in order]
    bar_cols = ["#9FB5BA", coral, "#78909C", "#4F8A94", "#236B77", teal]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=160)
    b1 = axes[0].bar(labels, maes, color=bar_cols, edgecolor="white")
    axes[0].set_title("Clean-Load MAE ($, Sep–Oct Holdout)", fontweight="bold")
    axes[0].tick_params(axis="x", labelsize=8.5, rotation=15)
    axes[0].grid(axis="y", color="#E0E6E8", linewidth=0.8)
    axes[0].spines[["top", "right"]].set_visible(False)
    for rect, val in zip(b1, maes):
        axes[0].text(rect.get_x() + rect.get_width() / 2, val + 0.8, f"${val:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    b2 = axes[1].bar(labels, mapes, color=bar_cols, edgecolor="white")
    axes[1].set_title("Clean-Load MAPE (%, Sep–Oct Holdout)", fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=8.5, rotation=15)
    axes[1].grid(axis="y", color="#E0E6E8", linewidth=0.8)
    axes[1].spines[["top", "right"]].set_visible(False)
    for rect, val in zip(b2, mapes):
        axes[1].text(rect.get_x() + rect.get_width() / 2, val + 0.04, f"{val:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    fig.suptitle("Temporal Holdout Performance Progression (Train: Jan–Aug → Validate: Sep–Oct)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Residual diagnostics on Sep-Oct holdout
    y_true = te_c["posted_rate"].values
    ratio = y_true / final_val_pred
    inlier = (ratio >= OUTLIER_LOW_RATIO) & (ratio <= OUTLIER_HIGH_RATIO)
    pct_err = (y_true[inlier] - final_val_pred[inlier]) / final_val_pred[inlier] * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=160)
    axes[0].scatter(final_val_pred[inlier], y_true[inlier], s=5, alpha=0.22, color=teal)
    lim = [0, max(y_true[inlier].max(), final_val_pred[inlier].max()) * 1.03]
    axes[0].plot(lim, lim, color=coral, linestyle="--", linewidth=1.4, label="Ideal y = x")
    axes[0].set_xlabel("Predicted rate ($)")
    axes[0].set_ylabel("Actual posted_rate ($)")
    axes[0].set_title("Actual vs Predicted (Sep–Oct Inliers)", fontweight="bold")
    axes[0].legend(frameon=False)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].hist(pct_err, bins=60, color=teal, alpha=0.85, edgecolor="white")
    axes[1].axvline(0, color=coral, linestyle="--", linewidth=1.3)
    axes[1].set_xlim(-8, 8)
    axes[1].set_xlabel("Relative error (%)")
    axes[1].set_ylabel("Load count")
    axes[1].set_title(f"Clean Residual Distribution (MAPE = {np.mean(np.abs(pct_err)):.2f}%)", fontweight="bold")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Final Hybrid Ensemble Diagnostics on 2-Month Temporal Holdout", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residual_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading datasets...")
    tr_raw = pd.read_csv(ROOT / "train-test.csv")
    va_raw = pd.read_csv(ROOT / "validation.csv")
    tmpl_raw = pd.read_csv(ROOT / "validation-predictions-template.csv")
    dec_raw = pd.read_csv(ROOT / "december-chart-inputs.csv")

    tr = add_geo_features(clean_base(tr_raw))
    va = add_geo_features(clean_base(va_raw))

    # Build city coordinate lookup from both train & val feature tables (deterministic, zero-variance)
    p_coords = pd.concat([tr[["pickup", "pickup_lat", "pickup_lon"]], va[["pickup", "pickup_lat", "pickup_lon"]]])
    city_coords = p_coords.groupby("pickup")[["pickup_lat", "pickup_lon"]].first().rename(
        columns={"pickup_lat": "lat", "pickup_lon": "lon"}
    )

    # 1. Primary 2-month temporal holdout: Train Jan-Aug -> Val Sep-Oct
    print("\n[1/4] Running 2-month temporal holdout (Jan-Aug -> Sep-Oct)...")
    split_tr = tr[tr["date"] < "2025-09-01"]
    split_va = tr[tr["date"] >= "2025-09-01"]
    temp_res, temp_preds, temp_te_c = eval_models_on_split(split_tr, split_va)
    for name, m in temp_res.items():
        print(
            f"  {name:28s} | MAE_all=${m['MAE_all']:6.2f} | RMSE_all=${m['RMSE_all']:6.2f} | "
            f"MAE_cln=${m['MAE_clean']:5.2f} | MAPE_cln={m['MAPE_clean']:4.2f}% | R2={m['R2_all']:.4f}"
        )

    # Monthly breakdown for Sep & Oct
    sep_mask = temp_te_c["date"].dt.month.values == 9
    oct_mask = temp_te_c["date"].dt.month.values == 10
    y_t = temp_te_c["posted_rate"].values
    ref_t = temp_preds["Hybrid_2Stage_log"]
    fin_t = temp_preds["Final_Hybrid_Ensemble"]
    monthly_breakdown = {
        "September_QE": compute_metrics(y_t[sep_mask], fin_t[sep_mask], ref_t[sep_mask]),
        "October_PostQE": compute_metrics(y_t[oct_mask], fin_t[oct_mask], ref_t[oct_mask]),
    }
    print(f"  -> Sep (quarter-end) clean MAE=${monthly_breakdown['September_QE']['MAE_clean']:.2f} ({monthly_breakdown['September_QE']['MAPE_clean']:.2f}%)")
    print(f"  -> Oct (post-QE)     clean MAE=${monthly_breakdown['October_PostQE']['MAE_clean']:.2f} ({monthly_breakdown['October_PostQE']['MAPE_clean']:.2f}%)")

    # 2. Expanding-window monthly CV (Jul, Aug, Sep, Oct)
    print("\n[2/4] Running 4-fold expanding-window temporal CV (Jul, Aug, Sep, Oct)...")
    expanding_cv = {}
    for val_month, label in [(7, "2025-07"), (8, "2025-08"), (9, "2025-09"), (10, "2025-10")]:
        cutoff = pd.Timestamp(f"2025-{val_month:02d}-01")
        end = cutoff + pd.offsets.MonthEnd(0)
        f_tr = tr[tr["date"] < cutoff]
        f_va = tr[(tr["date"] >= cutoff) & (tr["date"] <= end)]
        tr_c, te_c, _, _ = attach_imputations(f_tr, f_va)
        m_log = HybridFreightModel(log_target=True, use_eb=True).fit(tr_c)
        m_rpm = HybridFreightModel(log_target=False, use_eb=True).fit(tr_c)
        p_fold = 0.5 * m_log.predict(te_c) + 0.5 * m_rpm.predict(te_c)
        m_ref = HybridFreightModel(log_target=True, use_eb=False).fit(tr_c).predict(te_c)
        res = compute_metrics(te_c["posted_rate"].values, p_fold, m_ref)
        expanding_cv[label] = res
        print(f"  Fold {label}: MAE_all=${res['MAE_all']:6.2f} | MAE_cln=${res['MAE_clean']:5.2f} | MAPE_cln={res['MAPE_clean']:4.2f}%")

    # 3. Unseen-city stress test (8 held-out cities, matching validation.csv!)
    print("\n[3/4] Running unseen-city stress test (8 held-out cities)...")
    rng = np.random.RandomState(42)
    held_out = sorted(rng.choice(sorted(tr["pickup"].unique()), size=8, replace=False).tolist())
    held_set = set(held_out)
    uc_tr = tr[~tr["pickup"].isin(held_set) & ~tr["delivery"].isin(held_set)]
    uc_va = tr[tr["pickup"].isin(held_set) | tr["delivery"].isin(held_set)]
    uc_tr_c, uc_va_c, _, _ = attach_imputations(uc_tr, uc_va)
    uc_m2 = HybridFreightModel(log_target=True, use_eb=False).fit(uc_tr_c)
    uc_m3_log = HybridFreightModel(log_target=True, use_eb=True).fit(uc_tr_c)
    uc_m3_rpm = HybridFreightModel(log_target=False, use_eb=True).fit(uc_tr_c)
    uc_ref = uc_m2.predict(uc_va_c)
    uc_p_fin = 0.5 * uc_m3_log.predict(uc_va_c) + 0.5 * uc_m3_rpm.predict(uc_va_c)
    uc_results = {
        "Hybrid_2Stage_log": compute_metrics(uc_va_c["posted_rate"].values, uc_ref, uc_ref),
        "Final_Hybrid_Ensemble": compute_metrics(uc_va_c["posted_rate"].values, uc_p_fin, uc_ref),
    }
    print(f"  Held-out cities: {held_out}")
    print(f"  2-Stage pure spatial  : MAE_cln=${uc_results['Hybrid_2Stage_log']['MAE_clean']:.2f} ({uc_results['Hybrid_2Stage_log']['MAPE_clean']:.2f}%)")
    print(f"  Final 3-Stage Ensemble: MAE_cln=${uc_results['Final_Hybrid_Ensemble']['MAE_clean']:.2f} ({uc_results['Final_Hybrid_Ensemble']['MAPE_clean']:.2f}%)")

    # 4. Fit FINAL ensemble on 100% of train-test.csv (48,000 loads) & generate outputs
    print("\n[4/4] Retraining final ensemble on full train-test.csv (48,000 rows)...")
    tr_full, va_full, decomp_full, jumps_df = attach_imputations(tr, va)
    final_log = HybridFreightModel(log_target=True, use_eb=True).fit(tr_full)
    final_rpm = HybridFreightModel(log_target=False, use_eb=True).fit(tr_full)

    val_pred = 0.5 * final_log.predict(va_full) + 0.5 * final_rpm.predict(va_full)
    val_pred = np.round(val_pred, 2)

    # Align strictly to validation-predictions-template.csv
    pred_map = pd.Series(val_pred, index=va_full["load_id"].values)
    out_val = tmpl_raw[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map)
    assert out_val["predicted_rate"].notna().all() and (out_val["predicted_rate"] > 0).all()
    out_val.to_csv(ROOT / "validation_predictions.csv", index=False)

    # Prepare December chart inputs (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb, Dec 1-31)
    dec = dec_raw.copy()
    dec["date"] = pd.to_datetime(dec["date"])
    dec["pickup_lat"] = dec["pickup"].map(city_coords["lat"])
    dec["pickup_lon"] = dec["pickup"].map(city_coords["lon"])
    dec["delivery_lat"] = dec["delivery"].map(city_coords["lat"])
    dec["delivery_lon"] = dec["delivery"].map(city_coords["lon"])
    dec = add_geo_features(clean_base(dec))
    for col in ("mi_daily", "mi_weekly", "mi_jump", "mi_smooth"):
        dec[col] = dec["date"].map(decomp_full[col])
    dec["mi_clean"] = dec["mi_daily"]
    dec["mi_dev"] = 0.0  # neutral load-level market deviation

    dec_pred = 0.5 * final_log.predict(dec) + 0.5 * final_rpm.predict(dec)
    out_dec = dec_raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["predicted_rate"] = np.round(dec_pred, 2)
    out_dec.to_csv(ROOT / "december-chart-inputs.csv", index=False)

    # Save diagnostic figures
    save_diagnostic_plots(tr, va, decomp_full, jumps_df, temp_res, temp_te_c, fin_t)

    # Save metrics & metadata summary
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "train_rows": int(len(tr)),
        "validation_rows": int(len(va)),
        "unseen_cities_in_validation": sorted(set(va["pickup"]) - set(tr["pickup"])),
        "unseen_lanes_in_validation": int(len(set(zip(va["pickup"], va["delivery"])) - set(zip(tr["pickup"], tr["delivery"])))),
        "negative_weights_fixed": {"train": int((tr_raw["weight"] < 0).sum()), "val": int((va_raw["weight"] < 0).sum())},
        "missing_weights_imputed": {"train": int(tr_raw["weight"].isna().sum()), "val": int(va_raw["weight"].isna().sum())},
        "missing_market_index_imputed": {"train": int(tr_raw["market_index"].isna().sum()), "val": int(va_raw["market_index"].isna().sum())},
        "detected_market_index_jumps": [
            {"date": r["date"].strftime("%Y-%m-%d"), "jump": round(float(r["jump"]), 4)} for _, r in jumps_df.iterrows()
        ],
        "temporal_holdout_sep_oct": temp_res,
        "temporal_holdout_monthly_breakdown": monthly_breakdown,
        "expanding_window_cv": expanding_cv,
        "unseen_city_stress_test": {"held_out_cities": held_out, "metrics": uc_results},
        "validation_predictions_summary": {
            "min": float(out_val["predicted_rate"].min()),
            "median": float(out_val["predicted_rate"].median()),
            "mean": float(out_val["predicted_rate"].mean()),
            "max": float(out_val["predicted_rate"].max()),
        },
        "december_chart_summary": {
            "dec_01": float(out_dec["predicted_rate"].iloc[0]),
            "dec_15": float(out_dec["predicted_rate"].iloc[14]),
            "dec_31": float(out_dec["predicted_rate"].iloc[-1]),
            "min": float(out_dec["predicted_rate"].min()),
            "max": float(out_dec["predicted_rate"].max()),
            "mean": float(out_dec["predicted_rate"].mean()),
        },
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSaved:")
    print(f"  - {ROOT / 'validation_predictions.csv'} ({len(out_val):,} rows)")
    print(f"  - {ROOT / 'december-chart-inputs.csv'} ({len(out_dec)} rows)")
    print(f"  - {REPORTS_DIR / 'metrics.json'}")
    print(f"  - {FIGURES_DIR} (5 diagnostic charts)")
    print(
        f"\nDecember Lexington→Fort Wayne (Dry Van, 360 mi, 32,000 lb): "
        f"Dec 1=${out_dec['predicted_rate'].iloc[0]:.2f}, "
        f"Dec 15=${out_dec['predicted_rate'].iloc[14]:.2f}, "
        f"Dec 31=${out_dec['predicted_rate'].iloc[-1]:.2f}, "
        f"range=[${out_dec['predicted_rate'].min():.2f}, ${out_dec['predicted_rate'].max():.2f}]"
    )


if __name__ == "__main__":
    main()
