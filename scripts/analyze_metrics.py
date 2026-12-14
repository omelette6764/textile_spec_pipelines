#Script use:

#python scripts/analyze_metrics.py \
#    --metrics outputs/out_test_10_water_5_19_26/metrics_pct_10_water_5_19_26.csv \
#    --outdir outputs/out_test_10_water_5_19_26/analysis

#OR

# python scripts/analyze_metrics.py \
#     --metrics \
#     outputs/out_test_10_water_5_19_26/metrics_pct_10_water_5_19_26.csv \
#     outputs/out_test_30_masako_effortful_5_18_26/metrics_pct_30_masako_effortful_5_18_26.csv \
#     outputs/out_test_10_water_5_28_26/metrics_pct_10_water_5_28_26.csv \
#     --outdir outputs/combined_analysis

#python scripts/analyze_metrics.py \
#    --metrics outputs/out_test_30_masako_effortful_5_18_26/metrics_pct_30_masako_effortful_5_18_26.csv \
#    --outdir outputs/out_test_30_masako_effortful_5_18_26/analysis

#ALL masako and effortful trials can be run with:

# python scripts/analyze_metrics.py \
#     --metrics \
#     outputs/out_test_30_masako_effortful_5_18_26/metrics_pct_30_masako_effortful_5_18_26.csv \
#     outputs/out_test_30_masako_effortful_5_27_26/metrics_pct_30_masako_effortful_5_27_26.csv \
#     outputs/out_test_40_masako_effortful_6_15_26/metrics_pct_40_masako_effortful_6_15_26.csv \
#     --outdir outputs/combined_analysis_masako_and_effortful_100



    #########################

# python scripts/analyze_metrics.py \
#     --metrics outputs/out_test_30_masako_effortful_5_27_26/metrics_pct_30_masako_effortful_5_27_26.csv \
#     --outdir outputs/out_test_30_masako_effortful_5_27_26/analysis

# python scripts/analyze_metrics.py \
#     --metrics outputs/out_test_40_masako_effortful_6_15_26/metrics_pct_40_masako_effortful_6_15_26.csv \
#     --outdir outputs/out_test_40_masako_effortful_6_15_26/analysis


#to run all water, masako, and effortful trial metrics data together:
# python scripts/analyze_metrics.py \
#     --metrics \
#     outputs/out_test_30_masako_effortful_5_18_26/metrics_pct_30_masako_effortful_5_18_26.csv \
#     outputs/out_test_30_masako_effortful_5_27_26/metrics_pct_30_masako_effortful_5_27_26.csv \
#     outputs/out_test_40_masako_effortful_6_15_26/metrics_pct_40_masako_effortful_6_15_26.csv \
#     outputs/out_test_10_water_5_19_26/metrics_pct_10_water_5_19_26.csv \
#     outputs/out_test_10_water_5_20_26/metrics_pct_10_water_5_20_26.csv \
#     outputs/out_test_10_water_5_28_26/metrics_pct_10_water_5_28_26.csv \
#     outputs/out_test_10_water_6_5_26/metrics_pct_10_water_6_5_26.csv \
#     --outdir outputs/combined_analysis_water_masako_effortful_100

# python3 scripts/analyze_metrics.py \
#     --metrics \
#     outputs/out_test_effortful_swallow_fail_6_23_26/metrics_pct_effortful_swallow_fail_6_23_26.csv \
#     outputs/out_test_30_masako_effortful_5_18_26/metrics_pct_30_masako_effortful_5_18_26.csv \
#     --outdir outputs/out_test_effortful_swallow_fail_6_23_26/analysis

#run metrics_pct containing metrics on ALL 100 eff and 100 mas trials and csv file for the ~80 failed eff trials:
# python3 scripts/analyze_metrics.py \
#     --metrics \
#     outputs/out_test_effortful_swallow_fail_6_23_26/metrics_pct_effortful_swallow_fail_6_23_26.csv \
#     outputs/full_eff_mas_csv_plots/metrics_pct.csv \
#     --outdir outputs/out_test_effortful_swallow_fail_6_23_26/analysis

#run metrics_pct containing metrics on ALL 100 eff and 100 mas trials and csv file for the ~80 failed eff trials,
# and csv files for the ~120 failed masako trials:
# python3 scripts/analyze_metrics.py \
#     --metrics \
#     outputs/out_test_effortful_swallow_fail_6_23_26/metrics_pct_effortful_swallow_fail_6_23_26.csv \
#     outputs/full_eff_mas_csv_plots/metrics_pct.csv \
#     outputs/out_test_masako_swallow_fails/metrics_pct_masako_swallow_fails.csv \
#     --outdir outputs/out_test_effortful_swallow_fail_6_23_26/analysis


# python3 scripts/analyze_metrics.py \
#     --metrics \
#     outputs/out_test_effortful_swallow_fail_6_23_26/metrics_pct_effortful_swallow_fail_6_23_26.csv \
#     outputs/full_eff_mas_csv_plots/metrics_pct.csv \
#     outputs/out_test_masako_swallow_fails/metrics_pct_masako_swallow_fails.csv \
#     --outdir outputs/tmp2_verify_boxplots

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import re
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import seaborn as sns

parser = argparse.ArgumentParser()

parser.add_argument(
    "--metrics",
    nargs="+",
    required=True,
    help="One or more metrics_pct CSV files from process_effortful pipeline"
)

parser.add_argument(
    "--outdir",
    required=True,
    help="output folder"
)

parser.add_argument(
    "--sample-rate",
    type=float,
    default=50.0,
    help="Sampling rate in Hz used to convert trial sample counts into duration",
)

args = parser.parse_args()

metrics_files = args.metrics
outdir = Path(args.outdir)
if args.sample_rate <= 0:
    parser.error("--sample-rate must be positive")

outdir.mkdir(parents=True, exist_ok=True)


####################


#mm = pd.read_csv(metrics_csv)

all_metrics = []

for f in metrics_files:

    print(f"Loading: {f}")

    tmp = pd.read_csv(f)

    tmp["source_file"] = Path(f).stem

    all_metrics.append(tmp)

mm = pd.concat(
    all_metrics,
    ignore_index=True
)

mean_metrics = mm[mm["channel"] == "mean"]

print("\nColumns available:")
print(mean_metrics.columns.tolist())

features = [
    "fixed_window_amplitude_pct",
    "fixed_window_auc_pct",
    "fixed_window_fwhm_seconds",
    # Retained: extra detected humps can indicate multiple contractions in a nominally single swallow.
    "fixed_window_n_humps",
]
# Inter-gulp interval is excluded because these tasks contain one instructed swallow.

required_fixed_window = [*features, "fixed_window_event_count"]
missing_fixed_window = [c for c in required_fixed_window if c not in mean_metrics.columns]
if missing_fixed_window:
    raise ValueError(
        "Metrics CSV is missing fixed-window features "
        f"{missing_fixed_window}; rerun scripts/process_effortful.py to regenerate it."
    )
if mean_metrics[features].replace([np.inf, -np.inf], np.nan).dropna().empty:
    raise ValueError(
        "No complete fixed-window feature rows are available; check event locations "
        "and ensure each event has at least 3 seconds of signal on both sides."
    )

X = mean_metrics[features]
y = mean_metrics["gulp"]


feature_df = mean_metrics.copy()
feature_df["duration_s"] = pd.to_numeric(feature_df["n"], errors="coerce") / args.sample_rate

def activity_type(g):
    g = str(g).lower()

    if "effortful swallow" in g:
        return "effortful"

    if "masako maneuver" in g:
        return "masako"

    if "3oz water" in g:
        return "water"

    return "unknown"

feature_df["activity"] = feature_df["gulp"].apply(activity_type)

def pass_fail_label(gulp):
    g = str(gulp).lower()
    if "fail" in g:
        return "fail"
    return "pass"

feature_df["pass_fail"] = feature_df["gulp"].apply(pass_fail_label)
if "pass_fail" in mean_metrics.columns:
    existing = mean_metrics["pass_fail"].where(mean_metrics["pass_fail"].notna(), "").astype(str).str.lower().str.strip()
    existing = existing.replace({"nan": ""})
    keep = existing != ""
    feature_df.loc[keep, "pass_fail"] = existing[keep].values

complete_fixed_windows = pd.to_numeric(
    feature_df["fixed_window_event_count"], errors="coerce"
).fillna(0).sum()
print(f"\nComplete centered ±3 s event windows: {int(complete_fixed_windows)}")

impute_cols = [
    "mean_inter_gulp_s",
    "mean_time_to_peak_s",
    "mean_time_to_dip_s",
]
impute_cols = [
    c for c in impute_cols
    if c in feature_df.columns and feature_df[c].notna().any()
]
if impute_cols:
    missing_before = feature_df[impute_cols].isna().sum()
    if missing_before.any():
        imputer = SimpleImputer(strategy="mean")
        feature_df[impute_cols] = imputer.fit_transform(feature_df[impute_cols])
        missing_after = feature_df[impute_cols].isna().sum()
        print("\nImputed missing mean features:")
        print(missing_before)
        print("=> after imputation")
        print(missing_after)

print("\nActivity counts:")
print(feature_df["activity"].value_counts())

print("\nPass/Fail counts:")
print(feature_df["pass_fail"].value_counts())

def run_pass_fail_activity_analysis(activity_name: str):
    activity_df = feature_df[feature_df["activity"] == activity_name].copy()
    raw_counts = activity_df["pass_fail"].value_counts()

    X_act = activity_df[features].copy()
    X_act = X_act.replace([np.inf, -np.inf], np.nan)
    X_act_valid = X_act.dropna()
    y_act = activity_df.loc[X_act_valid.index, "pass_fail"]

    valid_counts = y_act.value_counts()

    print(f"\n{activity_name.title()} raw pass/fail counts:")
    print(raw_counts)
    print(f"{activity_name.title()} valid feature rows after dropna: {len(X_act_valid)}")
    print(f"{activity_name.title()} valid pass/fail counts:")
    print(valid_counts)

    if y_act.nunique() <= 1:
        print(
            f"Skipping {activity_name} pass/fail PCA/LDA: need at least two labels in {activity_name}."
        )
        return

    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    scaler_act = StandardScaler()
    X_act_scaled = scaler_act.fit_transform(X_act_valid)

    pca_act = PCA(n_components=2)
    X_act_pca = pca_act.fit_transform(X_act_scaled)

    pca_act_df = pd.DataFrame(
        X_act_pca,
        columns=["PC1", "PC2"],
        index=X_act_valid.index,
    )
    pca_act_df["pass_fail"] = y_act.values
    pca_act_df.to_csv(
        outdir / f"PCA_{activity_name}_pass_fail_coordinates.csv",
        index=False,
    )

    plt.figure(figsize=(8,6))
    for label in sorted(pca_act_df["pass_fail"].unique()):
        mask = pca_act_df["pass_fail"] == label
        plt.scatter(
            pca_act_df.loc[mask, "PC1"],
            pca_act_df.loc[mask, "PC2"],
            label=label,
            alpha=0.8,
        )
    plt.xlabel(f"PC1 ({100*pca_act.explained_variance_ratio_[0]:.1f}%)")
    plt.ylabel(f"PC2 ({100*pca_act.explained_variance_ratio_[1]:.1f}%)")
    plt.title(f"PCA: {activity_name.title()} Pass vs Fail")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"PCA_{activity_name}_pass_fail.png", dpi=150)
    plt.close()

    loading_df_act = pd.DataFrame(
        pca_act.components_.T,
        index=features,
        columns=["PC1", "PC2"],
    )
    loading_df_act.to_csv(
        outdir / f"PCA_feature_loadings_{activity_name}_pass_fail.csv",
        index=True,
    )

    plt.figure(figsize=(6,4))
    sns.heatmap(
        loading_df_act,
        annot=True,
        cmap="coolwarm",
        center=0,
    )
    plt.title(f"PCA Feature Loadings ({activity_name.title()} Pass vs Fail)")
    plt.tight_layout()
    plt.savefig(
        outdir / f"PCA_feature_loadings_{activity_name}_pass_fail.png",
        dpi=150,
    )
    plt.close()

    lda_act = LinearDiscriminantAnalysis(n_components=1)
    X_act_lda = lda_act.fit_transform(X_act_scaled, y_act)

    lda_act_df = pd.DataFrame({
        "LD1": X_act_lda[:, 0],
        "pass_fail": y_act.values,
    })
    lda_act_df.to_csv(
        outdir / f"LDA_{activity_name}_pass_fail_coordinates.csv",
        index=False,
    )

    plt.figure(figsize=(8,4))
    for label in sorted(lda_act_df["pass_fail"].unique()):
        mask = lda_act_df["pass_fail"] == label
        plt.scatter(
            lda_act_df.loc[mask, "LD1"],
            np.zeros(mask.sum()),
            label=label,
            alpha=0.8,
        )
    plt.xlabel("LD1")
    plt.yticks([])
    plt.title(f"LDA: {activity_name.title()} Pass vs Fail")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"LDA_{activity_name}_pass_fail.png", dpi=150)
    plt.close()


for activity in ["effortful", "masako"]:
    run_pass_fail_activity_analysis(activity)


plt.figure(figsize=(8,6))

feature_df.boxplot(
    column="fixed_window_amplitude_pct",
    by="activity"
)

plt.ylabel("Fixed-window amplitude (%)")
plt.title("Fixed-window amplitude by Activity")
plt.suptitle("")
plt.tight_layout()

plt.savefig(outdir / "boxplot_amplitude_by_activity.png", dpi=150)
plt.close()

plt.figure(figsize=(8,6))

feature_df.boxplot(
    column="fixed_window_auc_pct",
    by="activity"
)

plt.ylabel("Fixed-window AUC (%·s)")
plt.title("Fixed-window AUC by Activity")
plt.suptitle("")
plt.tight_layout()

plt.savefig(outdir / "boxplot_auc_by_activity.png", dpi=150)
plt.close()


plt.figure(figsize=(8,6))

feature_df.boxplot(
    column="fixed_window_fwhm_seconds",
    by="activity"
)

plt.ylabel("Fixed-window FWHM (s)")
plt.title("Fixed-window FWHM by Activity")
plt.suptitle("")
plt.tight_layout()

plt.savefig(outdir / "boxplot_fwhm_by_activity.png", dpi=150)
plt.close()

metric_specs = [
    ("fixed_window_amplitude_pct", "fixed_window_amplitude", "Fixed-window amplitude (%)"),
    ("fixed_window_auc_pct", "fixed_window_auc", "Fixed-window AUC (%·s)"),
    ("fixed_window_fwhm_seconds", "fixed_window_fwhm", "Fixed-window FWHM (s)"),
]

for activity_name in ["effortful", "masako"]:
    activity_df = feature_df[feature_df["activity"] == activity_name].copy()
    if activity_df["pass_fail"].dropna().nunique() < 2:
        print(f"Skipping pass/fail boxplots for {activity_name}: need both pass and fail labels.")
        continue

    for metric_col, metric_slug, metric_label in metric_specs:
        plt.figure(figsize=(8, 6))
        activity_df.boxplot(
            column=metric_col,
            by="pass_fail"
        )
        plt.ylabel(metric_label)
        plt.title(f"{metric_label.split(' (')[0]} by Pass/Fail ({activity_name.title()})")
        plt.suptitle("")
        plt.xlabel("Pass/Fail")
        plt.tight_layout()
        plt.savefig(
            outdir / f"boxplot_{metric_slug}_by_pass_fail_{activity_name}.png",
            dpi=150,
        )
        plt.close()


features = [
    "fixed_window_amplitude_pct",
    "fixed_window_auc_pct",
    "fixed_window_fwhm_seconds",
    "fixed_window_n_humps",
]

from sklearn.preprocessing import StandardScaler

missing = [c for c in features if c not in feature_df.columns]

if missing:
    raise ValueError(
        f"Missing columns in metrics CSV: {missing}"
    )

X = feature_df[features].copy()

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna()
valid_idx = X.index


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

from sklearn.decomposition import PCA

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("\nPCA explained variance:")
print(pca.explained_variance_ratio_)
print("Total:",
      pca.explained_variance_ratio_.sum())


pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

pca_df.to_csv(
    outdir / "PCA_coordinates.csv",
    index=False
)



pca_df["activity"] = feature_df.loc[X.index, "activity"].values

plt.figure(figsize=(8,6))

for activity in pca_df["activity"].unique():

    mask = pca_df["activity"] == activity

    plt.scatter(
        pca_df.loc[mask, "PC1"],
        pca_df.loc[mask, "PC2"],
        label=activity
    )

plt.xlabel(
    f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)"
)

plt.ylabel(
    f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)"
)

plt.legend()
plt.title("PCA of Swallow Features")

plt.tight_layout()

plt.savefig(outdir / "PCA_activity_types.png", dpi=150)
plt.close()

loading_df = pd.DataFrame(
    pca.components_.T,
    index=features,
    columns=["PC1","PC2"]
)

loading_df.to_csv(
    outdir / "PCA_feature_loadings.csv"
)

import seaborn as sns

plt.figure(figsize=(6,4))

sns.heatmap(
    loading_df,
    annot=True,
    cmap="coolwarm",
    center=0
)

plt.title("PCA Feature Loadings")

plt.tight_layout()

plt.savefig(
    outdir / "PCA_feature_loadings_heatmap.png",
    dpi=150
)

plt.close()

y = feature_df.loc[valid_idx, "activity"]


corr = feature_df[features].corr()
plt.figure(figsize=(7,6))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    center=0,
    square=True
)

plt.title("Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(
    outdir / "feature_correlation_matrix.png",
    dpi=150
)

plt.close()



from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

n_classes = len(np.unique(y))

lda = LinearDiscriminantAnalysis(
    n_components=min(2, n_classes - 1)
)

X_lda = lda.fit_transform(
    X_scaled,
    y
)

if X_lda.shape[1] == 1:

    lda_df = pd.DataFrame({
        "LD1": X_lda[:,0],
        "activity": y.values
    })

else:

    lda_df = pd.DataFrame(
        X_lda,
        columns=["LD1","LD2"]
    )

    lda_df["activity"] = y.values

lda_df.to_csv(
    outdir / "LDA_coordinates.csv",
    index=False
)

plt.figure(figsize=(8,6))

if "LD2" in lda_df.columns:

    for activity in lda_df["activity"].unique():

        mask = lda_df["activity"] == activity

        plt.scatter(
            lda_df.loc[mask, "LD1"],
            lda_df.loc[mask, "LD2"],
            label=activity
        )

    plt.xlabel("LD1")
    plt.ylabel("LD2")

else:

    for activity in lda_df["activity"].unique():

        mask = lda_df["activity"] == activity

        plt.scatter(
            lda_df.loc[mask, "LD1"],
            np.zeros(mask.sum()),
            label=activity
        )

    plt.xlabel("LD1")
    plt.yticks([])

plt.legend()

plt.title("LDA Activity Separation")

plt.tight_layout()

plt.savefig(
    outdir / "LDA_activity_types.png",
    dpi=150
)

plt.close()


# when i get pass/fail data, change:
# y = feature_df["activity"] to
# y = feature_df["pass_fail"] where pass and fail are my labels
# Then LDA becomes:

# Can these optical features distinguish healthy vs abnormal swallowing?

# which is my clinically important question.


#update:
#Once you collect failed trials, don't replace activity with pass/fail.

#Keep BOTH.

#Create:

#activity
#pass_fail

# columns.

# Then run:

# PCA #1
# color = activity

# Question:

# Can effortful, masako, and water be separated?

# PCA #2
# color = pass_fail

# Question:

# Can healthy and abnormal trials be separated?

# LDA #1
# y = activity

# Question:

# Which features distinguish swallowing tasks?

# LDA #2
# y = pass_fail

# Question:

# Which features distinguish healthy vs abnormal execution?

# The second one is likely much more clinically valuable for a publication.
#
#
#

#feature importance:

# coef_df = pd.DataFrame({
#     "feature": features,
#     "weight": lda.coef_[0]
# })

# coef_df.to_csv(
#     outdir / "LDA_feature_importance.csv",
#     index=False
# )

# coef_df = pd.DataFrame(
#     lda.scalings_,
#     index=features
# )

# coef_df.to_csv(
#     outdir / "LDA_feature_importance.csv"
#)

print("\nLDA coefficient shape:")
print(lda.coef_.shape)

# coef_df = pd.DataFrame({
#     "feature": features,
#     "weight": lda.coef_.ravel()
# })

# class-wise coefifcients:
coef_df = pd.DataFrame(
    lda.coef_,
    columns=features
)
if lda.coef_.shape[0] == len(lda.classes_):
    coef_df["class"] = lda.classes_
else:
    coef_df["class"] = ", ".join(str(c) for c in lda.classes_)
coef_df.to_csv(outdir / "LDA_feature_importance_by_class.csv", index=False)

print("\ncoef_df:")
print(coef_df.head())

# --- global importance (FIXED VERSION) ---
global_importance = pd.DataFrame({
    "feature": features,
    "mean_abs_weight": np.mean(np.abs(lda.coef_), axis=0)
}).sort_values("mean_abs_weight", ascending=False)

global_importance.to_csv(
    outdir / "LDA_feature_importance_global.csv",
    index=False
)

print("\nGlobal feature importance:")
print(global_importance)


# coef_df.to_csv(
#     outdir / "LDA_feature_importance.csv"
# )


# coef_df["abs_weight"] = np.abs(
#     coef_df["weight"]
# )

# coef_df = coef_df.sort_values(
#     "abs_weight",
#     ascending=False
# )

print("\nLDA feature ranking:")
print(coef_df)

##AUC             ████████
##Amplitude       ██████
##FWHM            ████
##n_humps         ██

# This immediately tells me:

# Which physiological metrics are driving the separation.


from scipy.stats import mannwhitneyu

statistical_comparisons = [
    ("activity", "effortful", "masako", "effortful", "masako"),
    ("effortful_pass_fail", "fail", "pass", "effortful", "effortful"),
    ("masako_pass_fail", "fail", "pass", "masako", "masako"),
]
descriptive_rows = []
mann_whitney_rows = []

for comparison, group1, group2, activity1, activity2 in statistical_comparisons:
    data1 = feature_df[feature_df["activity"] == activity1]
    data2 = feature_df[feature_df["activity"] == activity2]
    if comparison != "activity":
        data1 = data1[data1["pass_fail"] == group1]
        data2 = data2[data2["pass_fail"] == group2]

    for feature in features:
        values1 = pd.to_numeric(data1[feature], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        values2 = pd.to_numeric(data2[feature], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        for group, values in ((group1, values1), (group2, values2)):
            mean = float(values.mean()) if len(values) else np.nan
            sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            descriptive_rows.append({
                "comparison": comparison,
                "group": group,
                "feature": feature,
                "n": len(values),
                "mean": mean,
                "sd": sd,
                "mean_plus_minus_sd": (
                    f"{mean:.3f} ± {sd:.3f}"
                    if np.isfinite(mean) and np.isfinite(sd)
                    else "NA"
                ),
            })

        if len(values1) == 0 or len(values2) == 0:
            statistic = p_value = cliff_delta = np.nan
        else:
            result = mannwhitneyu(values1, values2, alternative="two-sided")
            statistic = float(result.statistic)
            p_value = float(result.pvalue)
            cliff_delta = 2.0 * statistic / (len(values1) * len(values2)) - 1.0
        mann_whitney_rows.append({
            "comparison": comparison,
            "feature": feature,
            "group1": group1,
            "n_group1": len(values1),
            "group2": group2,
            "n_group2": len(values2),
            "u_statistic": statistic,
            "p_value": p_value,
            "cliffs_delta_group1_vs_group2": cliff_delta,
        })

descriptive_stats = pd.DataFrame(descriptive_rows)
mann_whitney_stats = pd.DataFrame(mann_whitney_rows)

valid_p = mann_whitney_stats["p_value"].notna()
if valid_p.any():
    p_values = mann_whitney_stats.loc[valid_p, "p_value"]
    order = np.argsort(p_values.to_numpy())
    sorted_p = p_values.to_numpy()[order]
    adjusted_sorted = np.minimum(
        np.maximum.accumulate((len(sorted_p) - np.arange(len(sorted_p))) * sorted_p),
        1.0,
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    mann_whitney_stats["p_value_holm"] = np.nan
    mann_whitney_stats.loc[valid_p, "p_value_holm"] = adjusted
else:
    mann_whitney_stats["p_value_holm"] = np.nan

descriptive_stats.to_csv(outdir / "feature_mean_sd.csv", index=False)
mann_whitney_stats.to_csv(outdir / "mann_whitney_statistics.csv", index=False)

print("\nFeature means ± SD:")
print(descriptive_stats[
    ["comparison", "group", "feature", "n", "mean_plus_minus_sd"]
].to_string(index=False))
print("\nMann–Whitney tests (Holm-corrected p-values; Cliff's delta):")
print(mann_whitney_stats[
    [
        "comparison",
        "feature",
        "n_group1",
        "n_group2",
        "u_statistic",
        "p_value",
        "p_value_holm",
        "cliffs_delta_group1_vs_group2",
    ]
].to_string(index=False))

#########

from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline


def session_group(source_file):
    name = str(source_file)
    date_patterns = (
        r"(?<!\d)(20\d{2})[-_]?(\d{1,2})[-_]?(\d{1,2})(?!\d)",
        r"(?<!\d)(\d{1,2})[-_](\d{1,2})[-_](\d{2}|\d{4})(?!\d)",
    )
    for pattern in date_patterns:
        match = re.search(pattern, name)
        if not match:
            continue
        parts = [int(part) for part in match.groups()]
        if len(str(parts[0])) == 4:
            year, month, day = parts
        else:
            month, day, year = parts
            year += 2000 if year < 100 else 0
        try:
            return pd.Timestamp(year=year, month=month, day=day).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return f"source:{name}"


feature_df["session_group"] = feature_df["source_file"].map(session_group)
session_date_count = feature_df.loc[
    feature_df["session_group"].str.match(r"^\d{4}-\d{2}-\d{2}$"),
    "session_group",
].nunique()
fallback_session_count = feature_df["session_group"].nunique() - session_date_count
print(
    f"\nSession groups: {session_date_count} parsed dates; "
    f"{fallback_session_count} source-file groups without a parsed date."
)
print("Participant-wise validation not run: participant identifiers are unavailable.")

cv_fold_rows = []
cv_summary = pd.DataFrame(
    columns=["task", "validation", "model", "roc_auc_mean", "roc_auc_std"]
)
duration_baseline_rows = []
metric_names = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc",
)


def classifier_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", estimator),
    ])


def fold_metrics(y_true, y_pred, y_score, classes, score_classes):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "roc_auc": np.nan,
    }
    if len(classes) == 2 and pd.Series(y_true).nunique() == 2:
        positive = "fail" if "fail" in classes else classes[-1]
        if positive in score_classes and len(score_classes) == 2:
            positive_index = list(score_classes).index(positive)
            metrics["roc_auc"] = roc_auc_score(
                np.asarray(y_true) == positive,
                y_score[:, positive_index],
            )
    elif len(classes) > 2 and set(classes).issubset(set(pd.unique(y_true))) and set(classes) == set(score_classes):
        metrics["roc_auc"] = roc_auc_score(
            y_true,
            y_score,
            labels=classes,
            multi_class="ovr",
            average="macro",
        )
    return metrics


def evaluate_cv(task_name, X_task, y_task, groups, estimators):
    X_task = X_task.replace([np.inf, -np.inf], np.nan)
    keep = y_task.notna() & X_task.notna().any(axis=1)
    X_task = X_task.loc[keep].copy()
    y_task = y_task.loc[keep].astype(str)
    groups = groups.loc[keep]
    X_task = X_task.loc[:, X_task.notna().any(axis=0)]
    if X_task.empty or y_task.nunique() < 2:
        print(f"Skipping {task_name}: need valid features and at least two classes.")
        return

    class_counts = y_task.value_counts()
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        print(f"Skipping {task_name}: fewer than two examples in a class.")
        return

    splitters = [(
        "stratified_5fold",
        list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X_task, y_task)),
    )]
    group_count = groups.nunique()
    if group_count >= 2:
        group_splits = min(5, group_count)
        splitters.append((
            "groupkfold_date",
            list(GroupKFold(n_splits=group_splits).split(X_task, y_task, groups)),
        ))
    else:
        print(f"Skipping date-grouped CV for {task_name}: fewer than two session groups.")

    classes = sorted(y_task.unique())
    for validation, splits in splitters:
        for model_name, estimator in estimators.items():
            for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
                y_train = y_task.iloc[train_idx]
                y_test = y_task.iloc[test_idx]
                if y_train.nunique() < 2:
                    print(
                        f"Skipping {task_name}/{validation}/{model_name} fold {fold_number}: "
                        "training split contains only one class."
                    )
                    continue
                model = classifier_pipeline(clone(estimator))
                try:
                    model.fit(X_task.iloc[train_idx], y_train)
                    y_pred = model.predict(X_task.iloc[test_idx])
                    y_score = model.predict_proba(X_task.iloc[test_idx])
                except ValueError as exc:
                    print(
                        f"Skipping {task_name}/{validation}/{model_name} fold {fold_number}: {exc}"
                    )
                    continue

                score_classes = list(model.named_steps["classifier"].classes_)
                metrics = fold_metrics(y_test, y_pred, y_score, classes, score_classes)
                cv_fold_rows.append({
                    "task": task_name,
                    "validation": validation,
                    "model": model_name,
                    "fold": fold_number,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "n_test_sessions": groups.iloc[test_idx].nunique() if validation == "groupkfold_date" else np.nan,
                    **metrics,
                })


rf_classifier = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
)
lda_classifier = LinearDiscriminantAnalysis()
duration_classifier = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000,
)

activity_X = feature_df[features]
activity_y = feature_df["activity"]
evaluate_cv(
    "activity",
    activity_X,
    activity_y,
    feature_df["session_group"],
    {"random_forest": rf_classifier, "lda": lda_classifier},
)

for activity_name in ["effortful", "masako"]:
    activity_df = feature_df[feature_df["activity"] == activity_name].copy()
    pass_fail_y = activity_df["pass_fail"].astype(str).str.lower()
    valid_feature_rows = activity_df[features].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    duration_rows = activity_df.loc[valid_feature_rows].copy()
    duration_medians = duration_rows.groupby("pass_fail")["duration_s"].agg(["median", "count"])
    duration_baseline_rows.append({
        "activity": activity_name,
        "pass_median_duration_s": duration_medians["median"].get("pass", np.nan),
        "fail_median_duration_s": duration_medians["median"].get("fail", np.nan),
        "pass_n": duration_medians["count"].get("pass", 0),
        "fail_n": duration_medians["count"].get("fail", 0),
        "sample_rate_hz": args.sample_rate,
    })
    print(
        f"\n{activity_name.title()} duration medians on fixed-window-valid trials: "
        f"pass={duration_medians['median'].get('pass', np.nan):.2f} s, "
        f"fail={duration_medians['median'].get('fail', np.nan):.2f} s"
    )
    evaluate_cv(
        f"{activity_name}_pass_fail",
        activity_df[features],
        pass_fail_y,
        activity_df["session_group"],
        {"random_forest": rf_classifier, "lda": lda_classifier},
    )
    evaluate_cv(
        f"{activity_name}_duration_only",
        duration_rows[["duration_s"]],
        duration_rows["pass_fail"].astype(str).str.lower(),
        duration_rows["session_group"],
        {"logistic_regression": duration_classifier},
    )

if cv_fold_rows:
    cv_folds = pd.DataFrame(cv_fold_rows)
    cv_folds.to_csv(outdir / "classifier_cv_fold_metrics.csv", index=False)
    cv_summary = (
        cv_folds.groupby(["task", "validation", "model"])[list(metric_names)]
        .agg(["mean", "std", "count"])
    )
    cv_summary.columns = [
        f"{metric}_{stat}" for metric, stat in cv_summary.columns
    ]
    cv_summary = cv_summary.reset_index()
    cv_summary.to_csv(outdir / "classifier_cv_summary.csv", index=False)

if duration_baseline_rows:
    duration_medians_df = pd.DataFrame(duration_baseline_rows)
    duration_cv_df = cv_summary[
        cv_summary["model"] == "logistic_regression"
    ][["task", "validation", "roc_auc_mean", "roc_auc_std"]].copy()
    duration_cv_df["activity"] = duration_cv_df["task"].str.replace(
        "_duration_only", "", regex=False
    )
    duration_cv_df = duration_cv_df.drop(columns="task").pivot(
        index="activity",
        columns="validation",
        values=["roc_auc_mean", "roc_auc_std"],
    )
    duration_cv_df.columns = [
        f"{validation}_{metric}" for metric, validation in duration_cv_df.columns
    ]
    duration_baseline_df = duration_medians_df.merge(
        duration_cv_df.reset_index(),
        on="activity",
        how="left",
    )
    duration_baseline_df.to_csv(outdir / "duration_only_baseline.csv", index=False)

if cv_fold_rows:
    print("\nCross-validation metrics (mean ± SD across folds):")
    for _, row in cv_summary.iterrows():
        print(
            f"{row['task']} | {row['validation']} | {row['model']} "
            f"(folds={int(row['accuracy_count'])}): "
            + ", ".join(
                f"{metric}={row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}"
                for metric in metric_names
                if np.isfinite(row[f"{metric}_mean"])
            )
        )

# Keep full-data RF importances as descriptive output only, not validation metrics.
importance_X = activity_X.replace([np.inf, -np.inf], np.nan)
importance_keep = activity_y.notna() & importance_X.notna().any(axis=1)
importance_X = importance_X.loc[importance_keep]
importance_y = activity_y.loc[importance_keep].astype(str)
importance_X = importance_X.loc[:, importance_X.notna().any(axis=0)]
if importance_y.nunique() > 1 and not importance_X.empty:
    importance_model = classifier_pipeline(clone(rf_classifier))
    importance_model.fit(importance_X, importance_y)
    rf_importance = pd.DataFrame({
        "feature": importance_X.columns,
        "importance": importance_model.named_steps["classifier"].feature_importances_,
    }).sort_values("importance", ascending=False)
    rf_importance.to_csv(outdir / "RF_feature_importance.csv", index=False)
    print("\nDescriptive full-data Random Forest Feature Importance:")
    print(rf_importance)