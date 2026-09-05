"""
src/eda.py — Exploratory Data Analysis for YouNiverse dataset
Part of: "Information Diffusion on YouTube: An ML-Based Study"

All output files are saved to:
  outputs/figures/  — publication-ready plots (150 dpi, Fig01-Fig05)
  outputs/tables/   — CSV tables + _meta.txt description for each

Usage:
    python src/eda.py

Requirements:
    pip install -r requirements.txt
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
from tqdm import tqdm

warnings.filterwarnings("ignore")

# MDPI copy-edit fix: thousands separator for axis tick labels with >= 5 digits
def _mdpi_comma(x, pos=None):
    """MDPI rule: thousands separator only for numbers with 5+ digits.
    Four-digit numbers (e.g. 1915, 8000) must stay unformatted."""
    x = int(round(x))
    return format(x, ",") if abs(x) >= 10000 else str(x)

comma_fmt = mticker.FuncFormatter(_mdpi_comma)

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR  = os.path.join(ROOT, "outputs", "figures")
TAB_DIR  = os.path.join(ROOT, "outputs", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# ── Plot style (publication-ready) ───────────────────────────────────────────
PALETTE = {
    "teal":   "#1D9E75",
    "purple": "#7F77DD",
    "amber":  "#EF9F27",
    "coral":  "#D85A30",
    "blue":   "#378ADD",
    "pink":   "#D4537E",
    "gray":   "#888780",
}
plt.rcParams.update({
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.35,
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  [fig] {name}")

def save_table(df, name, meta):
    """Save CSV + companion _meta.txt with description for paper."""
    csv_path  = os.path.join(TAB_DIR, name)
    meta_path = os.path.join(TAB_DIR, name.replace(".csv", "_meta.txt"))
    df.to_csv(csv_path, index=False, float_format="%.4f")
    with open(meta_path, "w") as f:
        f.write(meta.strip() + "\n")
    print(f"  [tab] {name}  +  _meta.txt")


# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  YouNiverse EDA  |  Information Diffusion on YouTube")
print("=" * 60)

# ── 1. Load data ─────────────────────────────────────────────────────────────
print("\n[1/8] Loading data...")

ch = pd.read_csv(
    os.path.join(DATA_DIR, "df_channels_en.tsv.gz"),
    sep="\t", compression="infer", parse_dates=["join_date"]
)

ts = pd.read_csv(
    os.path.join(DATA_DIR, "df_timeseries_en.tsv.gz"),
    sep="\t", compression="infer", parse_dates=["datetime"]
)

# Fix DST artifact: at daylight-saving transitions, timestamps shift by +/-1h,
# creating two rows for the same channel on the same calendar day.
# Stripping sub-day precision and keeping the first occurrence deduplicates them.
ts["datetime"] = ts["datetime"].dt.floor("D")
ts = (ts.sort_values(["channel", "datetime"])
        .drop_duplicates(subset=["channel", "datetime"], keep="first"))

HAS_COMMENTS = False
try:
    nc = pd.read_csv(
        os.path.join(DATA_DIR, "num_comments.tsv.gz"),
        sep="\t", compression="infer"
    )
    nc_agg = nc.groupby("video_id").agg(
        total_comments=("num_comments", "sum"),
        unique_authors=("num_authors", "sum")
    ).reset_index()
    HAS_COMMENTS = True
    print(f"  num_comments: {nc_agg.shape[0]:,} videos")
except Exception:
    print("  num_comments.tsv.gz not found — skipping")

print(f"  channels:     {ch.shape[0]:,} rows x {ch.shape[1]} columns")
print(f"  timeseries:   {ts.shape[0]:,} rows x {ts.shape[1]} columns (after DST dedup)")
print(f"  period:       {ts.datetime.min().date()} -- {ts.datetime.max().date()}")


# ── 2. Data quality ───────────────────────────────────────────────────────────
print("\n[2/8] Data quality assessment...")

def missing_report(df):
    mis = df.isnull().sum()
    pct = (mis / len(df) * 100).round(2)
    rep = pd.DataFrame({
        "column": mis.index,
        "missing_n": mis.values,
        "missing_pct": pct.values
    })
    return rep[rep["missing_n"] > 0].sort_values("missing_pct", ascending=False)

mis_ch = missing_report(ch)
mis_ts = missing_report(ts)

save_table(
    mis_ch, "T01_missing_channels.csv",
    "Missing values in df_channels_en. "
    "Use in Data section to justify no imputation needed (<0.1% missing)."
)
save_table(
    mis_ts, "T02_missing_timeseries.csv",
    "Missing values in df_timeseries_en (after DST deduplication). "
    "Use in Data section alongside T01."
)

# Remove rows with negative delta_views (data collection artifacts)
ts_clean = ts[ts["delta_views"] >= 0].copy()
dropped  = len(ts) - len(ts_clean)
print(f"  Rows dropped (delta_views < 0): {dropped:,} ({dropped/len(ts)*100:.2f}%)")


# ── 3. Channel structural statistics ─────────────────────────────────────────
print("\n[3/8] Channel structural statistics...")

desc_ch = ch[["subscribers_cc", "videos_cc", "subscriber_rank_sb"]].describe().T
desc_ch.columns = ["count", "mean", "std", "min", "p25", "p50", "p75", "max"]
save_table(
    desc_ch.reset_index().rename(columns={"index": "metric"}),
    "T03_channels_descriptive.csv",
    "Descriptive statistics for df_channels_en numeric fields (n=136k channels). "
    "Table 1 in Dataset Statistics section."
)

cat_dist = ch["category_cc"].value_counts().reset_index()
cat_dist.columns = ["category", "n_channels"]
cat_dist["pct"] = (cat_dist["n_channels"] / cat_dist["n_channels"].sum() * 100).round(2)
save_table(
    cat_dist, "T04_category_distribution.csv",
    "Channel distribution across 15 categories. "
    "Top 4 (Music, Entertainment, Gaming, People & Blogs) = 63% of all channels. "
    "Use in Data section."
)

# Figure 1: Channel structure
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].hist(np.log10(ch["subscribers_cc"].dropna().clip(1)),
             bins=50, color=PALETTE["teal"], edgecolor="white", linewidth=0.4)
axes[0].set_xlabel("log10(subscribers)")
axes[0].set_ylabel("channels")
axes[0].set_title("(a) Subscriber distribution")
axes[0].yaxis.set_major_formatter(comma_fmt)
axes[0].axvline(np.log10(ch["subscribers_cc"].median()),
                color=PALETTE["coral"], linestyle="--", linewidth=1.2,
                label=f"median={ch['subscribers_cc'].median()/1e3:.0f}k")
axes[0].legend()

axes[1].hist(np.log10(ch["videos_cc"].dropna().clip(1)),
             bins=50, color=PALETTE["purple"], edgecolor="white", linewidth=0.4)
axes[1].set_xlabel("log10(videos)")
axes[1].set_title("(b) Video count distribution")
axes[1].yaxis.set_major_formatter(comma_fmt)

top12 = cat_dist.head(12)
axes[2].barh(top12["category"][::-1], top12["n_channels"][::-1],
             color=PALETTE["blue"], edgecolor="white", linewidth=0.4)
axes[2].set_xlabel("channels")
axes[2].set_title("(c) Top-12 categories")
axes[2].grid(axis="x", alpha=0.35)
axes[2].grid(axis="y", alpha=0)
axes[2].xaxis.set_major_formatter(comma_fmt)

plt.suptitle("Figure 1. Channel structural characteristics (YouNiverse, n=136k)",
             fontsize=11, y=1.02)
plt.tight_layout()
save_fig("Fig01_channel_structure.png")


# ── 4. Time-series descriptive statistics ─────────────────────────────────────
print("\n[4/8] Time-series statistics...")

pts_per_ch = ts_clean.groupby("channel").size()
desc_ts = pd.DataFrame({
    "metric": [
        "total_rows", "unique_channels",
        "weeks_per_channel_mean", "weeks_per_channel_median",
        "weeks_per_channel_p5", "weeks_per_channel_p95",
        "period_start", "period_end"
    ],
    "value": [
        f"{len(ts_clean):,}",
        f"{ts_clean.channel.nunique():,}",
        f"{pts_per_ch.mean():.1f}",
        f"{pts_per_ch.median():.1f}",
        f"{pts_per_ch.quantile(0.05):.0f}",
        f"{pts_per_ch.quantile(0.95):.0f}",
        str(ts_clean.datetime.min().date()),
        str(ts_clean.datetime.max().date()),
    ]
})
save_table(
    desc_ts, "T05_timeseries_overview.csv",
    "Time-series overview after DST fix and delta_views>=0 filter. "
    "Use in Dataset Statistics section."
)

# Aggregate weekly dynamics
agg_week = ts_clean.groupby("datetime").agg(
    total_delta_views=("delta_views", "sum"),
    active_channels=("channel", "nunique"),
    total_delta_subs=("delta_subs", "sum"),
    median_activity=("activity", "median"),
).reset_index()

fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)

axes[0, 0].plot(agg_week.datetime, agg_week.total_delta_views / 1e9,
                color=PALETTE["coral"], linewidth=0.9)
axes[0, 0].set_ylabel("billion views / week")
axes[0, 0].set_title("(a) Aggregate weekly view growth")

axes[0, 1].plot(agg_week.datetime, agg_week.active_channels / 1e3,
                color=PALETTE["teal"], linewidth=0.9)
axes[0, 1].set_ylabel("thousand channels")
axes[0, 1].set_title("(b) Active channels per week")

axes[1, 0].plot(agg_week.datetime, agg_week.total_delta_subs / 1e6,
                color=PALETTE["purple"], linewidth=0.9)
axes[1, 0].set_ylabel("million subs / week")
axes[1, 0].set_title("(c) Aggregate subscriber growth")

axes[1, 1].plot(agg_week.datetime, agg_week.median_activity,
                color=PALETTE["blue"], linewidth=0.9)
axes[1, 1].set_ylabel("videos (median)")
axes[1, 1].set_title("(d) Median upload activity (15-day window)")

for ax in axes[1]:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.suptitle("Figure 2. Platform-level diffusion dynamics (2015-2019)",
             fontsize=11, y=1.01)
plt.tight_layout()
save_fig("Fig02_aggregate_dynamics.png")

save_table(
    agg_week, "T06_aggregate_weekly.csv",
    "Weekly aggregate dynamics: views, subscribers, active channels, upload activity. "
    "DST artifact removed — no duplicate date entries. Source for Fig02."
)


# ── 5. Per-channel diffusion features ─────────────────────────────────────────
print("\n[5/8] Computing per-channel diffusion features (~1-3 min)...")

def get_diffusion_features(grp):
    """
    Extract diffusion metrics from a single channel's weekly time series.
    Returns None if fewer than 4 observations are available.
    """
    grp = grp.sort_values("datetime").reset_index(drop=True)
    dv  = grp["delta_views"].values
    n   = len(dv)
    if n < 4:
        return None

    peak_idx  = int(np.argmax(dv))
    peak_val  = float(dv[peak_idx])
    peak_date = grp["datetime"].iloc[peak_idx]
    start_dt  = grp["datetime"].iloc[0]

    # Time to peak: weeks from first observation to peak
    time_to_peak = peak_idx

    # Decay rate: mean weekly views after peak divided by peak value
    after      = dv[peak_idx + 1:]
    decay_rate = (float(np.mean(after) / peak_val)
                  if peak_val > 0 and len(after) > 0 else np.nan)

    # Coefficient of variation: normalized dispersion of weekly views
    cv = float(np.std(dv) / np.mean(dv)) if np.mean(dv) > 0 else np.nan

    # Zero-week fraction: share of weeks with no view growth (upload gaps)
    zero_frac = float(np.mean(dv == 0))

    # Upload frequency: mean new videos per week
    upload_freq = float(grp["delta_videos"].mean())

    # Coverage and growth metrics
    max_views  = float(grp["views"].max())
    last_views = float(grp["views"].iloc[-1])
    last_subs  = float(grp["subs"].iloc[-1])

    first_subs = float(grp["subs"].iloc[0])
    sub_growth = (float((last_subs - first_subs) / first_subs)
                  if first_subs > 0 else np.nan)

    return pd.Series({
        "channel":           grp["channel"].iloc[0],
        "category":          grp["category"].iloc[0],
        "n_weeks":           n,
        "peak_delta_views":  peak_val,
        "time_to_peak":      time_to_peak,
        "decay_rate":        decay_rate,
        "coeff_variation":   cv,
        "zero_frac":         zero_frac,
        "upload_freq":       upload_freq,
        "max_views":         max_views,
        "last_views":        last_views,
        "last_subs":         last_subs,
        "sub_growth":        sub_growth,
        "obs_start":         str(start_dt.date()),
        "peak_date":         str(peak_date.date()),
    })

results = []
for _, grp in tqdm(ts_clean.groupby("channel"), desc="  channels", unit="ch", ncols=70):
    r = get_diffusion_features(grp)
    if r is not None:
        results.append(r)

diff = pd.DataFrame(results)
print(f"  Done: {len(diff):,} channels with features")

# Merge structural channel metadata
diff = diff.merge(
    ch[["channel", "subscribers_cc", "videos_cc", "subscriber_rank_sb", "join_date"]],
    on="channel", how="left"
)

# Log-transformed features for modeling
diff["log_subs"]       = np.log10(diff["subscribers_cc"].clip(1))
diff["log_peak"]       = np.log10(diff["peak_delta_views"].clip(1))
diff["log_rank"]       = np.log10(diff["subscriber_rank_sb"].clip(1))
diff["log_last_views"] = np.log10(diff["last_views"].clip(1))

# Channel age at peak (days from observation start to peak week)
diff["channel_age_days"] = (
    pd.to_datetime(diff["peak_date"]) - pd.to_datetime(diff["obs_start"])
).dt.days

# Classification target: top-10% peak delta_views within category
diff["virality_flag"] = diff.groupby("category")["peak_delta_views"].transform(
    lambda x: (x >= x.quantile(0.9)).astype(int)
)

save_table(
    diff, "T07_diffusion_features.csv",
    "Main ML dataset — one row per channel. "
    "Features: time_to_peak, decay_rate, coeff_variation, zero_frac, upload_freq, "
    "log_subs, log_rank, sub_growth, channel_age_days, category. "
    "Regression target: log_peak. "
    "Classification target: virality_flag (top-10% peak within category). "
    "Source: df_timeseries_en + df_channels_en."
)


# ── 6. Feature distribution plots ─────────────────────────────────────────────
print("\n[6/8] Feature distribution plots...")

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes[0, 0].hist(diff["time_to_peak"].clip(0, 150), bins=60,
                color=PALETTE["purple"], edgecolor="white", linewidth=0.4)
axes[0, 0].set_xlabel("weeks to peak")
axes[0, 0].set_ylabel("channels")
axes[0, 0].set_title("(a) Time to peak distribution")
axes[0, 0].yaxis.set_major_formatter(comma_fmt)
axes[0, 0].axvline(diff["time_to_peak"].median(), color=PALETTE["coral"],
                   linestyle="--", linewidth=1.2,
                   label=f"median={diff['time_to_peak'].median():.0f}w")
axes[0, 0].legend()

axes[0, 1].hist(diff["decay_rate"].dropna().clip(0, 1.5), bins=60,
                color=PALETTE["pink"], edgecolor="white", linewidth=0.4)
axes[0, 1].set_xlabel("decay rate (mean_after / peak)")
axes[0, 1].set_title("(b) Post-peak decay rate")
axes[0, 1].yaxis.set_major_formatter(comma_fmt)
axes[0, 1].axvline(diff["decay_rate"].median(), color=PALETTE["coral"],
                   linestyle="--", linewidth=1.2,
                   label=f"median={diff['decay_rate'].median():.2f}")
axes[0, 1].legend()

axes[0, 2].hist(diff["log_peak"].dropna(), bins=60,
                color=PALETTE["amber"], edgecolor="white", linewidth=0.4)
axes[0, 2].set_xlabel("log10(peak delta views)")
axes[0, 2].set_title("(c) Peak views magnitude")
axes[0, 2].yaxis.set_major_formatter(comma_fmt)

axes[1, 0].hist(diff["n_weeks"].clip(0, 260), bins=60,
                color=PALETTE["teal"], edgecolor="white", linewidth=0.4)
axes[1, 0].set_xlabel("weeks observed")
axes[1, 0].set_title("(d) Observation length")
axes[1, 0].yaxis.set_major_formatter(comma_fmt)

axes[1, 1].hist(diff["upload_freq"].clip(0, 6), bins=60,
                color=PALETTE["blue"], edgecolor="white", linewidth=0.4)
axes[1, 1].set_xlabel("videos / week (mean)")
axes[1, 1].set_title("(e) Upload frequency")
axes[1, 1].yaxis.set_major_formatter(comma_fmt)

top8_cats = diff["category"].value_counts().head(8).index
df_top8   = diff[diff["category"].isin(top8_cats)]
order     = df_top8.groupby("category")["time_to_peak"].median().sort_values().index
sns.boxplot(data=df_top8, x="time_to_peak", y="category", order=order,
            palette="Set2", ax=axes[1, 2], showfliers=False,
            width=0.55, linewidth=0.8)
axes[1, 2].set_xlabel("weeks to peak")
axes[1, 2].set_title("(f) Time to peak by category")
axes[1, 2].grid(axis="x", alpha=0.35)
axes[1, 2].grid(axis="y", alpha=0)

plt.suptitle(f"Figure 3. Diffusion feature distributions (n={len(diff):,} channels)",
             fontsize=11, y=1.01)
plt.tight_layout()
save_fig("Fig03_diffusion_features.png")

feat_cols = ["time_to_peak", "decay_rate", "coeff_variation", "zero_frac",
             "upload_freq", "n_weeks", "peak_delta_views", "sub_growth"]
desc_diff = diff[feat_cols].describe().T.round(3)
desc_diff.columns = ["count", "mean", "std", "min", "p25", "p50", "p75", "max"]
save_table(
    desc_diff.reset_index().rename(columns={"index": "feature"}),
    "T08_diffusion_features_stats.csv",
    "Descriptive statistics for derived diffusion features. "
    "Key finding: median time_to_peak = 57 weeks (vs. hours on Twitter, days on Telegram). "
    "Table 2 in Features/Methodology section."
)


# ── 7. Correlation analysis ───────────────────────────────────────────────────
print("\n[7/8] Correlation analysis...")

corr_cols = ["log_peak", "time_to_peak", "decay_rate", "coeff_variation",
             "zero_frac", "upload_freq", "n_weeks", "log_subs", "log_rank", "sub_growth"]
corr_df  = diff[corr_cols].dropna()
corr_mat = corr_df.corr(method="spearman")

labels = {
    "log_peak":        "Peak views (log)",
    "time_to_peak":    "Time to peak",
    "decay_rate":      "Decay rate",
    "coeff_variation": "Coeff. variation",
    "zero_frac":       "Zero-week fraction",
    "upload_freq":     "Upload frequency",
    "n_weeks":         "Obs. length",
    "log_subs":        "Subscribers (log)",
    "log_rank":        "Sub. rank (log)",
    "sub_growth":      "Subscriber growth",
}
corr_renamed = corr_mat.rename(index=labels, columns=labels)

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr_renamed, dtype=bool), k=1)
# MDPI copy-edit fix: use proper Unicode minus sign (U+2212) instead of
# the plain ASCII hyphen that fmt=".2f" would otherwise bake into the image.
annot_labels = corr_renamed.applymap(
    lambda v: f"{v:.2f}".replace("-", "\u2212") if pd.notnull(v) else ""
)
sns.heatmap(
    corr_renamed, mask=mask, annot=annot_labels, fmt="",
    cmap="RdYlGn", center=0, vmin=-1, vmax=1,
    square=True, ax=ax, linewidths=0.3, linecolor="white",
    cbar_kws={"shrink": 0.75, "label": "Spearman rho"},
    annot_kws={"size": 8}
)
ax.set_title("Figure 4. Spearman correlation matrix of diffusion features",
             fontsize=11, pad=12)
ax.tick_params(labelsize=9)
plt.tight_layout()
save_fig("Fig04_correlation_matrix.png")

save_table(
    corr_mat.reset_index().rename(columns={"index": "feature"}),
    "T09_spearman_correlation_matrix.csv",
    "Full Spearman correlation matrix. "
    "Key finding: log_subs/log_rank dominate (|rho|~0.70); "
    "time_to_peak has near-zero correlation with peak views (rho=0.056). "
    "Contrast: in Reddit paper, peak_speed_time had r=0.995."
)

top_corr = (corr_mat["log_peak"]
            .drop("log_peak")
            .sort_values(key=abs, ascending=False)
            .reset_index())
top_corr.columns = ["feature", "spearman_rho"]
top_corr["abs_rho"] = top_corr["spearman_rho"].abs().round(4)
top_corr["spearman_rho"] = top_corr["spearman_rho"].round(4)
save_table(
    top_corr, "T10_top_correlates_with_peak.csv",
    "Features ranked by Spearman rho with log_peak (regression target). "
    "Use for feature selection and cross-platform comparison with prior papers."
)
print("  Top predictors of peak views (Spearman rho):")
print(top_corr.to_string(index=False))


# ── 8. Diffusion curve archetypes ─────────────────────────────────────────────
print("\n[8/8] Diffusion curve archetypes...")

np.random.seed(42)
fast = diff[(diff.time_to_peak < 10)  & (diff.peak_delta_views > 1e5) & (diff.n_weeks > 40)
            ].sample(3, random_state=1)["channel"]
slow = diff[(diff.time_to_peak > 50)  & (diff.peak_delta_views > 1e5) & (diff.n_weeks > 80)
            ].sample(3, random_state=2)["channel"]
flat = diff[(diff.coeff_variation < 0.5) & (diff.n_weeks > 80)
            ].sample(3, random_state=3)["channel"]

fig, axes = plt.subplots(3, 3, figsize=(14, 10))

def plot_curve(ax, ch_id, color):
    sub = ts_clean[ts_clean.channel == ch_id].sort_values("datetime")
    ax.plot(sub.datetime, sub.delta_views / 1e3, color=color, linewidth=1.2)
    peak_row = sub.loc[sub.delta_views.idxmax()]
    ax.axvline(peak_row.datetime, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title(ch_id[:14], fontsize=8)
    ax.set_ylabel("k views/week", fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("'%y"))
    ax.yaxis.set_major_formatter(comma_fmt)
    ax.tick_params(labelsize=8)

for i, ch_id in enumerate(fast):
    plot_curve(axes[0, i], ch_id, PALETTE["coral"])
for i, ch_id in enumerate(slow):
    plot_curve(axes[1, i], ch_id, PALETTE["purple"])
for i, ch_id in enumerate(flat):
    plot_curve(axes[2, i], ch_id, PALETTE["teal"])

row_labels = [
    "(a) Fast rise  (peak < 10w)",
    "(b) Slow rise  (peak > 50w)",
    "(c) Flat / sustained",
]
for ax, lbl in zip(axes[:, 0], row_labels):
    ax.set_ylabel(lbl + "\n\nk views/week", fontsize=8)

plt.suptitle("Figure 5. Diffusion curve archetypes (delta_views per week)",
             fontsize=11, y=1.01)
plt.tight_layout()
save_fig("Fig05_diffusion_archetypes.png")


# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  EDA COMPLETE")
print("=" * 60)

summary = pd.DataFrame([
    ["channels",                   f"{ch.shape[0]:,}"],
    ["channels (with timeseries)", f"{diff.shape[0]:,}"],
    ["timeseries rows (clean)",    f"{len(ts_clean):,}"],
    ["period",                     f"{ts_clean.datetime.min().date()} -- {ts_clean.datetime.max().date()}"],
    ["median time_to_peak",        f"{diff.time_to_peak.median():.1f} weeks"],
    ["median n_weeks",             f"{diff.n_weeks.median():.1f}"],
    ["median decay_rate",          f"{diff.decay_rate.median():.3f}"],
    ["categories",                 f"{ch.category_cc.nunique()}"],
    ["figures saved",              "5 (Fig01-Fig05)"],
    ["tables saved",               "10 (T01-T10)"],
], columns=["metric", "value"])
save_table(
    summary, "T00_eda_summary.csv",
    "EDA digest. Summary metrics for the Data Statistics section of the paper."
)

print(f"\n  outputs/figures/  ->  5 figures (Fig01-Fig05)")
print(f"  outputs/tables/   ->  10 tables + _meta.txt each")
print(f"\n  Next step: python src/features.py")
