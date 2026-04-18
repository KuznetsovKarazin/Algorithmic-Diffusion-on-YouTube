"""
src/features.py — Feature engineering and ML dataset preparation
Part of: "Information Diffusion on YouTube: An ML-Based Study"

Reads T07_diffusion_features.csv (produced by eda.py) and outputs:
  outputs/tables/T11_ml_dataset.csv        — final feature matrix
  outputs/tables/T12_feature_summary.csv   — feature descriptions
  outputs/tables/T13_class_balance.csv     — classification target balance
  outputs/figures/Fig06_feature_importance_preview.png

Usage:
    python src/features.py

Run eda.py first to generate T07_diffusion_features.csv.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB_DIR = os.path.join(ROOT, "outputs", "tables")
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

PALETTE = {"teal": "#1D9E75", "purple": "#7F77DD", "coral": "#D85A30",
           "blue": "#378ADD", "amber": "#EF9F27"}

plt.rcParams.update({
    "figure.dpi": 150, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False, "font.family": "DejaVu Sans", "font.size": 10,
})

def save_table(df, name, meta):
    df.to_csv(os.path.join(TAB_DIR, name), index=False, float_format="%.4f")
    with open(os.path.join(TAB_DIR, name.replace(".csv", "_meta.txt")), "w") as f:
        f.write(meta.strip() + "\n")
    print(f"  [tab] {name}")

def save_fig(name):
    plt.savefig(os.path.join(FIG_DIR, name), bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  [fig] {name}")


# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  Feature Engineering  |  Information Diffusion on YouTube")
print("=" * 60)

# ── 1. Load diffusion features ────────────────────────────────────────────────
print("\n[1/5] Loading T07_diffusion_features.csv...")

diff_path = os.path.join(TAB_DIR, "T07_diffusion_features.csv")
if not os.path.exists(diff_path):
    raise FileNotFoundError(
        "T07_diffusion_features.csv not found. Run src/eda.py first."
    )

df = pd.read_csv(diff_path)
print(f"  Loaded: {df.shape[0]:,} channels x {df.shape[1]} columns")


# ── 2. Feature engineering ────────────────────────────────────────────────────
print("\n[2/5] Feature engineering...")

# Clip extreme outliers (>99.9th percentile) to reduce skew without losing data
clip_cols = {
    "upload_freq":    df["upload_freq"].quantile(0.999),
    "sub_growth":     df["sub_growth"].quantile(0.999),
    "coeff_variation": df["coeff_variation"].quantile(0.999),
}
for col, cap in clip_cols.items():
    n_clipped = (df[col] > cap).sum()
    df[col]   = df[col].clip(upper=cap)
    print(f"  Clipped {col} at {cap:.2f} ({n_clipped} rows)")

# Log-transform right-skewed features
df["log_upload_freq"] = np.log1p(df["upload_freq"])
df["log_sub_growth"]  = np.log1p(df["sub_growth"].clip(lower=0))
df["log_n_weeks"]     = np.log1p(df["n_weeks"])

# Category one-hot encoding (drop first to avoid multicollinearity)
cat_dummies = pd.get_dummies(df["category"], prefix="cat", drop_first=True)
df = pd.concat([df, cat_dummies], axis=1)
print(f"  Category dummies: {cat_dummies.shape[1]} columns")

# Final feature set
FEATURES_REGRESSION = [
    # Temporal diffusion features
    "time_to_peak", "decay_rate", "coeff_variation", "zero_frac",
    # Upload behavior
    "log_upload_freq", "n_weeks",
    # Structural channel features (pre-peak, available at crawl time)
    "log_subs", "log_rank", "log_sub_growth", "channel_age_days",
] + list(cat_dummies.columns)

TARGET_REGRESSION       = "log_peak"
TARGET_CLASSIFICATION   = "virality_flag"

# Drop rows with any NaN in features or targets.
# Also carry peak_date, obs_start, category for temporal split in models.py.
extra_cols = [c for c in ["peak_date", "obs_start", "category"]
              if c in df.columns]
keep_cols = FEATURES_REGRESSION + [TARGET_REGRESSION, TARGET_CLASSIFICATION,
                                    "channel"] + extra_cols
ml = df[keep_cols].dropna(
    subset=FEATURES_REGRESSION + [TARGET_REGRESSION, TARGET_CLASSIFICATION]
).copy()
print(f"  Final ML dataset: {ml.shape[0]:,} rows x {len(FEATURES_REGRESSION)} features")


# ── 3. Train / test split ─────────────────────────────────────────────────────
print("\n[3/5] Train/test split (80/20, stratified on virality_flag)...")

X = ml[FEATURES_REGRESSION]
y_reg  = ml[TARGET_REGRESSION]
y_clf  = ml[TARGET_CLASSIFICATION]

X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf,
    test_size=0.2, random_state=42, stratify=y_clf
)
print(f"  Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

# Save train/test indices alongside the ML dataset
ml["split"] = "train"
ml.loc[X_test.index, "split"] = "test"

save_table(
    ml, "T11_ml_dataset.csv",
    "Final ML feature matrix. One row per channel. "
    "Column 'split' marks train/test (80/20, stratified). "
    "Use directly in src/models.py."
)


# ── 4. Feature descriptions ───────────────────────────────────────────────────
print("\n[4/5] Feature summary table...")

feature_descriptions = {
    "time_to_peak":     ("temporal",   "Weeks from first observation to peak delta_views"),
    "decay_rate":       ("temporal",   "Mean weekly views after peak / peak value"),
    "coeff_variation":  ("temporal",   "Std / mean of weekly delta_views (volatility)"),
    "zero_frac":        ("temporal",   "Fraction of weeks with zero view growth"),
    "log_upload_freq":  ("behavioral", "log1p(mean videos uploaded per week)"),
    "n_weeks":          ("temporal",   "Total weeks observed"),
    "log_subs":         ("structural", "log10(subscriber count at crawl time)"),
    "log_rank":         ("structural", "log10(subscriber rank; lower = larger channel)"),
    "log_sub_growth":   ("structural", "log1p(relative subscriber growth over window)"),
    "channel_age_days": ("structural", "Days from obs_start to peak_date"),
}

feat_summary_rows = []
for feat in FEATURES_REGRESSION:
    if feat in feature_descriptions:
        ftype, fdesc = feature_descriptions[feat]
    else:
        ftype, fdesc = "categorical", f"Category dummy: {feat}"
    feat_summary_rows.append({
        "feature": feat,
        "type": ftype,
        "description": fdesc,
        "mean": X[feat].mean(),
        "std":  X[feat].std(),
        "min":  X[feat].min(),
        "max":  X[feat].max(),
    })

feat_summary = pd.DataFrame(feat_summary_rows)
save_table(
    feat_summary, "T12_feature_summary.csv",
    "Feature descriptions and basic stats for the ML feature set. "
    "Use in Methodology section (feature engineering table)."
)

# Classification target balance
balance = y_clf.value_counts().reset_index()
balance.columns = ["virality_flag", "count"]
balance["pct"] = (balance["count"] / len(y_clf) * 100).round(2)
save_table(
    balance, "T13_class_balance.csv",
    "Class balance for virality_flag (classification target). "
    "By design: ~10% viral, ~90% non-viral (top-10% within category). "
    "Use in Methodology section to justify class weighting strategy."
)
print(f"  Class balance:\n{balance.to_string(index=False)}")


# ── 5. Feature correlation with targets ───────────────────────────────────────
print("\n[5/5] Feature-target correlation plot...")

core_feats = ["time_to_peak", "decay_rate", "coeff_variation", "zero_frac",
              "log_upload_freq", "n_weeks", "log_subs", "log_rank",
              "log_sub_growth", "channel_age_days"]

rho_reg = X[core_feats].corrwith(y_reg,  method="spearman").sort_values()
rho_clf = X[core_feats].corrwith(y_clf.astype(float), method="spearman").reindex(rho_reg.index)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

colors_reg = [PALETTE["coral"] if v > 0 else PALETTE["blue"] for v in rho_reg]
axes[0].barh(rho_reg.index, rho_reg.values, color=colors_reg, edgecolor="white")
axes[0].axvline(0, color="gray", linewidth=0.8)
axes[0].set_xlabel("Spearman rho")
axes[0].set_title("(a) Correlation with log_peak (regression target)")
axes[0].grid(axis="x", alpha=0.35)
axes[0].grid(axis="y", alpha=0)

colors_clf = [PALETTE["coral"] if v > 0 else PALETTE["blue"] for v in rho_clf]
axes[1].barh(rho_clf.index, rho_clf.values, color=colors_clf, edgecolor="white")
axes[1].axvline(0, color="gray", linewidth=0.8)
axes[1].set_xlabel("Spearman rho")
axes[1].set_title("(b) Correlation with virality_flag (classification target)")
axes[1].grid(axis="x", alpha=0.35)
axes[1].grid(axis="y", alpha=0)

plt.suptitle("Figure 6. Feature-target correlations (Spearman rho)",
             fontsize=11, y=1.02)
plt.tight_layout()
save_fig("Fig06_feature_target_correlation.png")


# ── Done ──────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FEATURE ENGINEERING COMPLETE")
print("=" * 60)
print(f"  Features: {len(FEATURES_REGRESSION)}")
print(f"  Train samples: {X_train.shape[0]:,}")
print(f"  Test  samples: {X_test.shape[0]:,}")
print(f"\n  Next step: python src/models.py")
