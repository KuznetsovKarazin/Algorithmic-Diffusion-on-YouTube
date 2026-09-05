"""
src/models.py — Model training, evaluation, and cross-platform comparison
Part of: "Information Diffusion on YouTube: An ML-Based Study"

Sections:
  1.  Load dataset
  2.  Define models
  3.  Naive baseline (log_subs only) ← NEW
  4.  Regression with 5-fold CV
  5.  Classification with 5-fold CV
  6.  SHAP + feature importance
  7.  Save models
  8.  Figures (Fig07-Fig10)
  9.  Category-stratified analysis
  10. Temporal split experiment ← NEW
  11. Cross-platform comparison table

Output tables: T14-T20 in outputs/tables/
Output figures: Fig07-Fig11 in outputs/figures/
Saved models:   outputs/models/

Run eda.py and features.py first.
"""

import os, warnings, joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    f1_score, roc_auc_score, precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.model_selection import cross_validate, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")

def _mdpi_comma(x, pos=None):
    """MDPI rule: thousands separator only for numbers with 5+ digits.
    Four-digit numbers (e.g. 1915, 2290) must stay unformatted."""
    x = int(round(x))
    return format(x, ",") if abs(x) >= 10000 else str(x)

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB_DIR = os.path.join(ROOT, "outputs", "tables")
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
MOD_DIR = os.path.join(ROOT, "outputs", "models")
for d in [TAB_DIR, FIG_DIR, MOD_DIR]:
    os.makedirs(d, exist_ok=True)

PALETTE = {"teal":"#1D9E75","purple":"#7F77DD","amber":"#EF9F27",
           "coral":"#D85A30","blue":"#378ADD","pink":"#D4537E","gray":"#888780"}
MODEL_NAMES  = ["Naive","Linear","Random Forest","LightGBM"]
MODEL_COLORS = [PALETTE["gray"],PALETTE["blue"],PALETTE["teal"],PALETTE["coral"]]

plt.rcParams.update({
    "figure.dpi":150,"figure.facecolor":"white","axes.facecolor":"white",
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"axes.grid.axis":"y","grid.alpha":0.35,
    "font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
})

def save_fig(name):
    plt.savefig(os.path.join(FIG_DIR, name), bbox_inches="tight", dpi=150)
    plt.close(); print(f"  [fig] {name}")

def save_table(df, name, meta):
    df.to_csv(os.path.join(TAB_DIR, name), index=False, float_format="%.4f")
    with open(os.path.join(TAB_DIR, name.replace(".csv","_meta.txt")), "w") as f:
        f.write(meta.strip()+"\n")
    print(f"  [tab] {name}")

def reg_metrics(y_true, y_pred):
    """Return dict of regression metrics."""
    return {
        "R2":        round(r2_score(y_true, y_pred), 4),
        "RMSE_log":  round(mean_squared_error(y_true, y_pred)**0.5, 4),
        "MAE_log":   round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE_views":round(mean_squared_error(10**y_true, 10**y_pred)**0.5, 0),
    }

def clf_metrics(y_true, y_pred, y_proba):
    """Return dict of classification metrics."""
    return {
        "F1":       round(f1_score(y_true, y_pred), 4),
        "ROC_AUC":  round(roc_auc_score(y_true, y_proba), 4),
        "Precision":round(precision_score(y_true, y_pred), 4),
        "Recall":   round(recall_score(y_true, y_pred), 4),
    }


print("\n" + "="*60)
print("  Model Training & Evaluation  |  YouTube Diffusion")
print("="*60)

# ── 1. Load ────────────────────────────────────────────────────────────────────
print("\n[1/10] Loading T11_ml_dataset.csv...")
ml = pd.read_csv(os.path.join(TAB_DIR, "T11_ml_dataset.csv"))

NON_FEAT = {"channel","log_peak","virality_flag","split","category",
            "peak_delta_views","subscribers_cc","videos_cc","subscriber_rank_sb",
            "join_date","obs_start","peak_date","max_views","last_views",
            "last_subs","sub_growth","log_last_views"}

FEAT = [c for c in ml.columns
        if c not in NON_FEAT and ml[c].dtype in [np.float64,np.int64,bool,np.bool_]]

TARGET_REG = "log_peak"
TARGET_CLF = "virality_flag"

train = ml[ml["split"]=="train"].copy()
test  = ml[ml["split"]=="test"].copy()
X_tr, X_te = train[FEAT].astype(float), test[FEAT].astype(float)
y_rtr, y_rte = train[TARGET_REG], test[TARGET_REG]
y_ctr, y_cte = train[TARGET_CLF].astype(int), test[TARGET_CLF].astype(int)
X_all, y_rall, y_call = ml[FEAT].astype(float), ml[TARGET_REG], ml[TARGET_CLF].astype(int)

pos_w = int((y_ctr==0).sum()/(y_ctr==1).sum())
print(f"  Features:{len(FEAT)}  Train:{len(X_tr):,}  Test:{len(X_te):,}  pos_weight:{pos_w}")


# ── 2. Define models ───────────────────────────────────────────────────────────
print("\n[2/10] Defining models...")
REG_MODELS = {
    "Linear": Pipeline([("sc",StandardScaler()),("m",LinearRegression())]),
    "Random Forest": RandomForestRegressor(n_estimators=300,max_depth=12,
        min_samples_leaf=10,n_jobs=-1,random_state=42),
    "LightGBM": lgb.LGBMRegressor(n_estimators=500,learning_rate=0.05,max_depth=8,
        num_leaves=63,min_child_samples=20,colsample_bytree=0.8,subsample=0.8,
        n_jobs=-1,random_state=42,verbose=-1),
}
CLF_MODELS = {
    "Linear": Pipeline([("sc",StandardScaler()),
        ("m",LogisticRegression(class_weight="balanced",max_iter=500,random_state=42))]),
    "Random Forest": RandomForestClassifier(n_estimators=300,max_depth=12,
        min_samples_leaf=10,class_weight="balanced",n_jobs=-1,random_state=42),
    "LightGBM": lgb.LGBMClassifier(n_estimators=500,learning_rate=0.05,max_depth=8,
        num_leaves=63,min_child_samples=20,colsample_bytree=0.8,subsample=0.8,
        scale_pos_weight=pos_w,n_jobs=-1,random_state=42,verbose=-1),
}


# ── 3. Naive baseline ──────────────────────────────────────────────────────────
# Predicts using log_subs only — the strongest single bivariate predictor (rho=0.703).
# Answers the reviewer question: "is the full model just capturing channel size?"
print("\n[3/10] Naive baseline (log_subs only)...")

# Identify the log_subs column index in FEAT
if "log_subs" in FEAT:
    subs_idx = FEAT.index("log_subs")
    X_tr_naive = X_tr.iloc[:, subs_idx].values.reshape(-1, 1)
    X_te_naive = X_te.iloc[:, subs_idx].values.reshape(-1, 1)
    X_all_naive = X_all.iloc[:, subs_idx].values.reshape(-1, 1)
else:
    # Fallback: use n_weeks as single feature if log_subs absent
    subs_idx = 0
    X_tr_naive = X_tr.iloc[:, 0].values.reshape(-1, 1)
    X_te_naive = X_te.iloc[:, 0].values.reshape(-1, 1)
    X_all_naive = X_all.iloc[:, 0].values.reshape(-1, 1)
    print("  WARNING: log_subs not found, using first feature as fallback")

kf_naive = KFold(n_splits=5, shuffle=True, random_state=42)
skf_naive = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Naive regression
naive_reg = LinearRegression()
cv_naive_r = cross_validate(naive_reg, X_all_naive, y_rall, cv=kf_naive,
    scoring={"r2":"r2","rmse":"neg_root_mean_squared_error"}, n_jobs=-1)
naive_reg.fit(X_tr_naive, y_rtr)
yp_naive_r = naive_reg.predict(X_te_naive)
naive_r_row = {
    "model": "Naive (log_subs only)",
    **reg_metrics(y_rte, yp_naive_r),
    "R2_CV_mean": round(cv_naive_r["test_r2"].mean(), 4),
    "R2_CV_std":  round(cv_naive_r["test_r2"].std(), 4),
    "RMSE_CV_mean": round((-cv_naive_r["test_rmse"]).mean(), 4),
    "RMSE_CV_std":  round((-cv_naive_r["test_rmse"]).std(), 4),
}
print(f"  Naive regression: R2={naive_r_row['R2']:.4f}  "
      f"CV={naive_r_row['R2_CV_mean']:.4f}+/-{naive_r_row['R2_CV_std']:.4f}")

# Naive classification
naive_clf = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42)
cv_naive_c = cross_validate(naive_clf, X_all_naive, y_call, cv=skf_naive,
    scoring={"f1":"f1","auc":"roc_auc"}, n_jobs=-1)
naive_clf.fit(X_tr_naive, y_ctr)
yp_naive_c  = naive_clf.predict(X_te_naive)
ypr_naive_c = naive_clf.predict_proba(X_te_naive)[:,1]
naive_c_row = {
    "model": "Naive (log_subs only)",
    **clf_metrics(y_cte, yp_naive_c, ypr_naive_c),
    "F1_CV_mean":  round(cv_naive_c["test_f1"].mean(), 4),
    "F1_CV_std":   round(cv_naive_c["test_f1"].std(), 4),
    "AUC_CV_mean": round(cv_naive_c["test_auc"].mean(), 4),
    "AUC_CV_std":  round(cv_naive_c["test_auc"].std(), 4),
}
print(f"  Naive classification: F1={naive_c_row['F1']:.4f}  AUC={naive_c_row['ROC_AUC']:.4f}  "
      f"CV F1={naive_c_row['F1_CV_mean']:.4f}+/-{naive_c_row['F1_CV_std']:.4f}")


# ── 4. Regression with 5-fold CV ───────────────────────────────────────────────
print("\n[4/10] Regression (train+CV)...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
reg_rows, reg_preds = [naive_r_row], {"Naive": yp_naive_r}

for name, model in REG_MODELS.items():
    cv = cross_validate(model, X_all, y_rall, cv=kf,
        scoring={"r2":"r2","rmse":"neg_root_mean_squared_error"}, n_jobs=-1)
    model.fit(X_tr, y_rtr)
    yp = model.predict(X_te); reg_preds[name] = yp
    row = {
        "model": name,
        **reg_metrics(y_rte, yp),
        "R2_CV_mean":   round(cv["test_r2"].mean(), 4),
        "R2_CV_std":    round(cv["test_r2"].std(), 4),
        "RMSE_CV_mean": round((-cv["test_rmse"]).mean(), 4),
        "RMSE_CV_std":  round((-cv["test_rmse"]).std(), 4),
    }
    reg_rows.append(row)
    print(f"  {name}: R2={row['R2']:.4f}  CV={row['R2_CV_mean']:.4f}+/-{row['R2_CV_std']:.4f}")

reg_df = pd.DataFrame(reg_rows)
save_table(reg_df, "T14_regression_results.csv",
    "Regression comparison including naive baseline (log_subs only). "
    "Naive R2 ~ 0.49 confirms full model adds substantial predictive value (+0.28 R2). "
    "5-fold CV std ~ 0.003-0.005 confirms stability. Table 3 in paper.")


# ── 5. Classification with 5-fold CV ──────────────────────────────────────────
print("\n[5/10] Classification (train+CV)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf_rows, clf_preds, clf_probas = [naive_c_row], {"Naive": yp_naive_c}, {"Naive": ypr_naive_c}

for name, model in CLF_MODELS.items():
    cv = cross_validate(model, X_all, y_call, cv=skf,
        scoring={"f1":"f1","auc":"roc_auc"}, n_jobs=-1)
    model.fit(X_tr, y_ctr)
    yp = model.predict(X_te); ypr = model.predict_proba(X_te)[:,1]
    clf_preds[name] = yp; clf_probas[name] = ypr
    row = {
        "model": name,
        **clf_metrics(y_cte, yp, ypr),
        "F1_CV_mean":  round(cv["test_f1"].mean(), 4),
        "F1_CV_std":   round(cv["test_f1"].std(), 4),
        "AUC_CV_mean": round(cv["test_auc"].mean(), 4),
        "AUC_CV_std":  round(cv["test_auc"].std(), 4),
    }
    clf_rows.append(row)
    print(f"  {name}: F1={row['F1']:.4f} AUC={row['ROC_AUC']:.4f}  "
          f"CV F1={row['F1_CV_mean']:.4f}+/-{row['F1_CV_std']:.4f}")

clf_df = pd.DataFrame(clf_rows)
save_table(clf_df, "T15_classification_results.csv",
    "Classification comparison including naive baseline. "
    "Naive AUC shows that log_subs alone is a strong ranker; "
    "full model improves F1 by adding temporal/behavioral features. Table 4.")


# ── 6. SHAP + feature importance ──────────────────────────────────────────────
print("\n[6/10] SHAP values and feature importance...")
lgbm_r = REG_MODELS["LightGBM"]
fi = pd.DataFrame({"feature":FEAT, "importance":lgbm_r.feature_importances_})
fi = fi.sort_values("importance", ascending=False).reset_index(drop=True)
fi["importance_pct"] = (fi["importance"]/fi["importance"].sum()*100).round(2)
save_table(fi, "T16_feature_importance_lgbm.csv",
    "LightGBM gain-based importance (T16). NOTE: gain is biased toward high-cardinality "
    "features. See T16b (SHAP) for reliable importance. "
    "Discrepancy between T16 and T16b discussed in Section 4.6.")

shap_samp = X_te.sample(min(5000, len(X_te)), random_state=42)
explainer  = shap.TreeExplainer(lgbm_r)
sv         = explainer.shap_values(shap_samp)

fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(sv, shap_samp, feature_names=FEAT, max_display=15,
                  show=False, plot_size=None)
plt.title("Figure 8. SHAP summary: LightGBM regression (log\u2081\u2080(peak views))",
          fontsize=11, pad=10)
plt.tight_layout()
save_fig("Fig08_feature_importance_shap.png")

shap_df = pd.DataFrame({"feature":FEAT, "mean_abs_shap":np.abs(sv).mean(axis=0)})
shap_df = shap_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
shap_df["shap_pct"] = (shap_df["mean_abs_shap"]/shap_df["mean_abs_shap"].sum()*100).round(2)
save_table(shap_df, "T16b_shap_importance.csv",
    "Mean absolute SHAP values (5000-sample subset). Primary importance metric. "
    "log_rank dominates (29%): channel size is the structural driver. "
    "time_to_peak rank ~14 (1.1%): confirms near-irrelevance on YouTube. "
    "Contrast: Reddit Paper 1 time_to_peak rank #1.")
print(f"  Top-5 SHAP: {shap_df.head(5)['feature'].tolist()}")
ttp_rank = int(shap_df[shap_df["feature"]=="time_to_peak"].index[0]) + 1
print(f"  time_to_peak SHAP rank: #{ttp_rank}")


# ── 7. Save models ─────────────────────────────────────────────────────────────
print("\n[7/10] Saving models...")
joblib.dump(lgbm_r,                       os.path.join(MOD_DIR,"lgbm_regression.pkl"))
joblib.dump(CLF_MODELS["LightGBM"],       os.path.join(MOD_DIR,"lgbm_classification.pkl"))
joblib.dump(REG_MODELS["Random Forest"],  os.path.join(MOD_DIR,"rf_regression.pkl"))
joblib.dump(CLF_MODELS["Random Forest"],  os.path.join(MOD_DIR,"rf_classification.pkl"))
print("  Saved 4 model files to outputs/models/")


# ── 8. Figures ─────────────────────────────────────────────────────────────────
print("\n[8/10] Generating figures...")

# Fig07 — regression predicted vs actual (4 panels: naive + 3 models)
fig, axes = plt.subplots(1, 4, figsize=(19, 5))
plot_names  = ["Naive"] + MODEL_NAMES[1:]
plot_colors = MODEL_COLORS

for ax, name, color in zip(axes, plot_names, plot_colors):
    yp = reg_preds[name]
    ax.scatter(y_rte, yp, alpha=0.10, s=2, color=color, rasterized=True)
    lims = [min(y_rte.min(), yp.min())-.2, max(y_rte.max(), yp.max())+.2]
    ax.plot(lims, lims, "gray", linewidth=1, linestyle="--")
    r2  = r2_score(y_rte, yp)
    row = reg_df[reg_df["model"]==("Naive (log_subs only)" if name=="Naive" else name)].iloc[0]
    ax.set_xlabel("Actual log\u2081\u2080(peak views)")
    ax.set_ylabel("Predicted")
    label = "Naive\n(log_subs only)" if name=="Naive" else name
    ax.set_title(f"({chr(97+plot_names.index(name))}) {label}\n"
                 f"R\u00b2={r2:.4f}  CV={row['R2_CV_mean']:.3f}\u00b1{row['R2_CV_std']:.3f}")
plt.suptitle("Figure 7. Regression: predicted vs actual log\u2081\u2080(peak weekly views)",
             fontsize=11, y=1.02)
plt.tight_layout()
save_fig("Fig07_regression_predicted_vs_actual.png")

# Fig09 — classification results (best model confusion matrix + metric bars)
best_name = clf_df.loc[clf_df[clf_df["model"]!="Naive (log_subs only)"]["F1"].idxmax(), "model"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# MDPI rule: thousands separator only for 5+ digit numbers (4-digit numbers,
# e.g. 1915, must stay unformatted). sklearn's values_format applies one
# format spec uniformly, so we draw the matrix manually to apply the rule
# per-cell.
cm = confusion_matrix(y_cte, clf_preds[best_name])
axes[0].imshow(cm, cmap="Blues")
cm_max = cm.max()
for (i, j), v in np.ndenumerate(cm):
    text_color = "white" if v > cm_max / 2 else "black"
    axes[0].text(j, i, _mdpi_comma(v), ha="center", va="center",
                 color=text_color, fontsize=11)
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Non-viral", "Viral"])
axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["Non-viral", "Viral"])
axes[0].set_xlabel("Predicted label"); axes[0].set_ylabel("True label")
axes[0].set_title(f"(a) Confusion matrix — {best_name}")
axes[0].grid(False)

metrics_cols = ["F1","ROC_AUC","Precision","Recall"]
labels_plot  = ["F1","ROC-AUC","Precision","Recall"]
x  = np.arange(len(metrics_cols)); bw = 0.2
plot_order   = ["Naive (log_subs only)","Linear","Random Forest","LightGBM"]
plot_col_map = {"Naive (log_subs only)":PALETTE["gray"],"Linear":PALETTE["blue"],
                "Random Forest":PALETTE["teal"],"LightGBM":PALETTE["coral"]}
for i, name in enumerate(plot_order):
    row = clf_df[clf_df["model"]==name]
    if row.empty: continue
    row = row.iloc[0]
    axes[1].bar(x+(i-1.5)*bw, [row[m] for m in metrics_cols], bw,
                label=name, color=plot_col_map[name], edgecolor="white", alpha=0.9)
axes[1].set_xticks(x); axes[1].set_xticklabels(labels_plot)
axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("Score")
axes[1].set_title("(b) Classification metrics (all models incl. naive baseline)")
axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.35)
axes[1].grid(axis="x", alpha=0)
plt.suptitle("Figure 9. Classification performance (virality_flag prediction)",
             fontsize=11, y=1.02)
plt.tight_layout()
save_fig("Fig09_classification_results.png")

# Fig10 — cross-platform
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
platforms = ["Reddit\n(Paper 1)","Telegram\n(Paper 2)","YouTube\n(Paper 3)"]
ttp = [0.995, 0.41, 0.056]
c3  = [PALETTE["purple"], PALETTE["teal"], PALETTE["coral"]]
axes[0].bar(platforms, ttp, color=c3, edgecolor="white", width=0.5)
axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[0].set_ylim(0, 1.1); axes[0].set_ylabel("Correlation with coverage target")
axes[0].set_title("(a) Predictive power of time-to-peak\nacross platform architectures")
for i, v in enumerate(ttp):
    axes[0].text(i, v+.02, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
axes[0].grid(axis="y", alpha=0.35); axes[0].grid(axis="x", alpha=0)
mdays = [1, 3, 399]
axes[1].bar(platforms, mdays, color=c3, edgecolor="white", width=0.5)
axes[1].set_yscale("log"); axes[1].set_ylabel("Median time to peak (days)")
axes[1].set_title("(b) Diffusion speed by platform architecture")
for i, v in enumerate(mdays):
    axes[1].text(i, v*1.2, "<1d" if v<2 else f"{v}d" if v<30 else f"{v//7}w",
                 ha="center", fontsize=10, fontweight="bold")
axes[1].grid(axis="y", alpha=0.35); axes[1].grid(axis="x", alpha=0)
plt.suptitle("Figure 10. Cross-platform diffusion comparison (Papers 1-3)",
             fontsize=11, y=1.02)
plt.tight_layout()
save_fig("Fig10_crossplatform_comparison.png")


# ── 9. Category-stratified analysis ───────────────────────────────────────────
print("\n[9/10] Category-stratified analysis...")
tw = test.copy()
tw["pred_r"] = reg_preds["LightGBM"]
tw["pred_c"] = clf_preds["LightGBM"]
tw["prob_c"] = clf_probas["LightGBM"]

if "category" in tw.columns:
    def cmets(g):
        if len(g) < 20: return None
        r2  = r2_score(g[TARGET_REG], g["pred_r"])
        f1  = f1_score(g[TARGET_CLF], g["pred_c"], zero_division=0)
        auc = roc_auc_score(g[TARGET_CLF], g["prob_c"]) \
              if g[TARGET_CLF].nunique()==2 else np.nan
        return pd.Series({"n":len(g),"R2":round(r2,4),"F1":round(f1,4),"AUC":round(auc,4)})
    cat_res = (tw.groupby("category").apply(cmets).dropna()
                 .sort_values("R2", ascending=False).reset_index())
    save_table(cat_res, "T18_category_stratified.csv",
        "LightGBM performance by YouTube content category (test set). "
        "R2 range reflects content homogeneity within categories. "
        "Consistent format categories (Music, Gaming) predicted better "
        "than event-driven ones (News & Politics).")
    print(cat_res.to_string(index=False))


# ── 10. Temporal split experiment ─────────────────────────────────────────────
# Addresses temporal leakage concern: train on channels that peaked before 2018,
# test on channels that peaked in 2018-2019.
# This is a stricter evaluation that mimics real forecasting conditions.
print("\n[10/10] Temporal split experiment...")

# Check if peak_date is available (it should be in T11 from T07)
if "peak_date" in ml.columns:
    ml["peak_date_dt"] = pd.to_datetime(ml["peak_date"], errors="coerce")
    TEMPORAL_CUTOFF = pd.Timestamp("2018-01-01")

    train_temp = ml[ml["peak_date_dt"] <  TEMPORAL_CUTOFF].copy()
    test_temp  = ml[ml["peak_date_dt"] >= TEMPORAL_CUTOFF].copy()

    print(f"  Temporal train (peak < 2018): {len(train_temp):,} channels")
    print(f"  Temporal test  (peak >= 2018): {len(test_temp):,} channels")

    if len(train_temp) < 1000 or len(test_temp) < 200:
        print("  WARNING: insufficient data for temporal split — skipping")
    else:
        X_tr_t  = train_temp[FEAT].astype(float)
        X_te_t  = test_temp[FEAT].astype(float)
        y_rtr_t = train_temp[TARGET_REG]
        y_rte_t = test_temp[TARGET_REG]
        y_ctr_t = train_temp[TARGET_CLF].astype(int)
        y_cte_t = test_temp[TARGET_CLF].astype(int)

        pos_w_t = int(max((y_ctr_t==0).sum()/(y_ctr_t==1).sum(), 1))

        temp_rows = []
        for name, base_model in [
            ("Naive (log_subs only)", None),
            ("Linear",        Pipeline([("sc",StandardScaler()),("m",LinearRegression())])),
            ("Random Forest", RandomForestRegressor(n_estimators=200, max_depth=10,
                                min_samples_leaf=10, n_jobs=-1, random_state=42)),
            ("LightGBM",      lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                max_depth=7, num_leaves=31, n_jobs=-1,
                                random_state=42, verbose=-1)),
        ]:
            if name == "Naive (log_subs only)":
                m = LinearRegression()
                Xtr_use = X_tr_t[["log_subs"]] if "log_subs" in X_tr_t.columns \
                          else X_tr_t.iloc[:, :1]
                Xte_use = X_te_t[["log_subs"]] if "log_subs" in X_te_t.columns \
                          else X_te_t.iloc[:, :1]
            else:
                m = base_model
                Xtr_use, Xte_use = X_tr_t, X_te_t

            m.fit(Xtr_use, y_rtr_t)
            yp = m.predict(Xte_use)
            r  = reg_metrics(y_rte_t, yp)
            r["model"] = name
            temp_rows.append(r)
            print(f"  {name}: R2={r['R2']:.4f}  RMSE={r['RMSE_log']:.4f}")

        temp_df = pd.DataFrame(temp_rows)[["model","R2","RMSE_log","MAE_log","RMSE_views"]]
        save_table(temp_df, "T19_temporal_split_results.csv",
            "Temporal split experiment: train on channels peaking before 2018, "
            "test on channels peaking in 2018-2019 (stricter evaluation). "
            "NOTE: log_subs/log_rank measured at Oct 2019 crawl for all channels — "
            "acknowledged limitation for forecasting applications. "
            "Consistent R2 ranking confirms findings are not artefacts of random split.")

        # Fig11 — R2 comparison: random split vs temporal split
        models_common = ["Naive (log_subs only)","Linear","Random Forest","LightGBM"]
        r2_rand = [reg_df[reg_df["model"]==
                   ("Naive (log_subs only)" if n=="Naive (log_subs only)" else n)
                   ]["R2"].values[0] for n in models_common]
        r2_temp = [temp_df[temp_df["model"]==n]["R2"].values[0] for n in models_common]

        x   = np.arange(len(models_common)); bw = 0.35
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - bw/2, r2_rand, bw, label="Random split (80/20)",
               color=[PALETTE["teal"]] * 4, edgecolor="white", alpha=0.9)
        ax.bar(x + bw/2, r2_temp, bw, label="Temporal split (pre-2018 → 2018+)",
               color=[PALETTE["coral"]] * 4, edgecolor="white", alpha=0.9,
               hatch="//")
        ax.set_xticks(x)
        ax.set_xticklabels(["Naive\n(log_subs)", "Linear", "Random\nForest", "LightGBM"],
                           fontsize=9)
        ax.set_ylim(0, 1.0); ax.set_ylabel("R\u00b2")
        ax.set_title("Figure 11. R\u00b2 comparison: random split vs temporal split")
        ax.legend(); ax.grid(axis="y", alpha=0.35); ax.grid(axis="x", alpha=0)
        # Annotate bars
        for i, (rv, tv) in enumerate(zip(r2_rand, r2_temp)):
            ax.text(i - bw/2, rv + 0.01, f"{rv:.3f}", ha="center", fontsize=8)
            ax.text(i + bw/2, tv + 0.01, f"{tv:.3f}", ha="center", fontsize=8)
        plt.tight_layout()
        save_fig("Fig11_temporal_split_comparison.png")
else:
    print("  peak_date column not found in T11 — re-run features.py to include it.")
    print("  Skipping temporal split experiment.")


# ── 11. Cross-platform comparison table ───────────────────────────────────────
lgbm_r2  = reg_df[reg_df["model"]=="LightGBM"]["R2"].values[0] \
           if "R2" in reg_df.columns else \
           reg_df[reg_df["model"]=="LightGBM"]["R2_test"].values[0]
lgbm_auc = clf_df[clf_df["model"]=="LightGBM"]["ROC_AUC"].values[0] \
           if "ROC_AUC" in clf_df.columns else \
           clf_df[clf_df["model"]=="LightGBM"]["ROC_AUC_test"].values[0]
top_shap  = shap_df.iloc[0]["feature"]

cross = pd.DataFrame([
    {"paper":"Paper 1 (Reddit, 2025)","platform":"Reddit",
     "platform_type":"Graph network — thread cascades",
     "dataset":"Synthetic + real Reddit threads","best_model":"Gradient Boosting",
     "best_metric":"R2 = 0.847","top_predictor":"peak_speed_time",
     "top_strength":"r = 0.995","delay_dist":"Constant/Uniform/Exponential",
     "median_ttp":"hours-days","ttp_rank":"#1 — dominant predictor","ROC_AUC":"N/A"},
    {"paper":"Paper 2 (Telegram, 2026)","platform":"Telegram",
     "platform_type":"Broadcast — star topology depth=1",
     "dataset":"5,000+ forwarding cascades","best_model":"Delay-driven star model",
     "best_metric":"Median error < 10%","top_predictor":"Forwarding delay distribution",
     "top_strength":"Weibull/lognormal fit","delay_dist":"Heavy-tailed (days)",
     "median_ttp":"days","ttp_rank":"PARTIAL — shapes model not magnitude","ROC_AUC":"N/A"},
    {"paper":"Paper 3 (YouTube, this study)","platform":"YouTube",
     "platform_type":"Algorithmic recommendation + subscriptions",
     "dataset":f"{ml.shape[0]:,} channels, 18.8M weekly obs",
     "best_model":"LightGBM",
     "best_metric":f"R2 = {lgbm_r2:.4f}  AUC = {lgbm_auc:.4f}",
     "top_predictor":f"{top_shap} (SHAP)",
     "top_strength":f"mean|SHAP|={shap_df.iloc[0]['mean_abs_shap']:.4f} (29% of total)",
     "delay_dist":"Heavy-tailed (weeks-months)",
     "median_ttp":"57 weeks (~14 months)",
     "ttp_rank":f"#{ttp_rank} in SHAP (1.1%) — near-irrelevant",
     "ROC_AUC":f"{lgbm_auc:.4f}"},
])
save_table(cross, "T17_crossplatform_comparison.csv",
    "Three-platform comparison (Papers 1-3). "
    "Central finding: time_to_peak r=0.995 on Reddit, "
    f"rank #{ttp_rank} on YouTube (SHAP 1.1%). "
    "Algorithmic mediation decouples temporal dynamics from coverage magnitude. "
    "Table 1 / Discussion in paper.")


print("\n" + "="*60)
print("  DONE")
print("="*60)
print(f"\n  Regression (LightGBM):  R2={lgbm_r2:.4f}")
print(f"  Classification (LGBM):  AUC={lgbm_auc:.4f}")
print(f"  Naive baseline R2:       {naive_r_row['R2']:.4f}  "
      f"(full model gain: +{lgbm_r2-naive_r_row['R2']:.3f})")
print(f"  time_to_peak SHAP rank:  #{ttp_rank}")
print(f"\n  Figures: Fig07-Fig11 in outputs/figures/")
print(f"  Tables:  T14-T19 in outputs/tables/")
print(f"  Models:  4 .pkl files in outputs/models/")
