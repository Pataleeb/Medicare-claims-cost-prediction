"""
CMS DE-SynPUF Medicare Claims Portfolio Project
================================================
Pipeline: beneficiary panel construction -> claims aggregation -> master panel ->
predictive modeling (high-cost beneficiary classification/regression) ->
causal analysis (effect of primary care utilization on downstream inpatient spend
via CausalForestDML).

Data: CMS DE-SynPUF Sample 1, 2008-2010 (Beneficiary Summary, Inpatient, Outpatient,
Carrier Claims 1A/1B).
"""

import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

base_dir = Path("/Users/patalee/Desktop/my_Research/insurance_claims")


# 1. Beneficiary Summary Panel (2008-2010)

year_files = {
    2008: "176541_DE1_0_2008_Beneficiary_Summary_File_Sample_1.zip",
    2009: "176600_DE1_0_2009_Beneficiary_Summary_File_Sample_1.zip",
    2010: "DE1_0_2010_Beneficiary_Summary_File_Sample_1.zip",
}

chronic_cols = [
    "SP_ALZHDMTA", "SP_CHF", "SP_CHRNKIDN", "SP_CNCR", "SP_COPD",
    "SP_DEPRESSN", "SP_DIABETES", "SP_ISCHMCHT", "SP_OSTEOPRS",
    "SP_RA_OA", "SP_STRKETIA",
]

yearly_frames = []

for year, zip_file in year_files.items():
    zip_path = base_dir / zip_file
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(base_dir)
        csv_name = z.namelist()[0]
        df = pd.read_csv(base_dir / csv_name)

    # recode chronic condition flags: CMS uses 1/2, we want 1/0
    for col in chronic_cols:
        df[col] = df[col].map({1: 1, 2: 0})

    df["YEAR"] = year
    df["BENE_ESRD_IND"] = (df["BENE_ESRD_IND"] == "Y").astype(int)
    df["BENE_BIRTH_DT"] = pd.to_datetime(df["BENE_BIRTH_DT"], format="%Y%m%d")
    df["BENE_DEATH_DT"] = pd.to_datetime(df["BENE_DEATH_DT"], format="%Y%m%d", errors="coerce")

    # age as of Jan 1 of the panel year
    df["age"] = df["YEAR"] - df["BENE_BIRTH_DT"].dt.year - 1
    # chronic condition count
    df["chron_sum"] = df[chronic_cols].sum(axis=1)

    yearly_frames.append(df)

panel = pd.concat(yearly_frames, ignore_index=True)
panel = panel.sort_values(["DESYNPUF_ID", "YEAR"]).reset_index(drop=True)

print("Beneficiary panel:", panel.shape, "unique beneficiaries:", panel["DESYNPUF_ID"].nunique())


# 2. Inpatient Claims

with zipfile.ZipFile(base_dir / "inpatient_claims.zip", "r") as z:
    with z.open("DE1_0_2008_to_2010_Inpatient_Claims_Sample_1.csv") as f:
        df_ip = pd.read_csv(f)

df_ip["CLM_ADMSN_DT"] = pd.to_datetime(df_ip["CLM_ADMSN_DT"].astype(str), format="%Y%m%d", errors="coerce")
df_ip["YEAR"] = df_ip["CLM_ADMSN_DT"].dt.year

numeric_cols = ["CLM_PMT_AMT", "CLM_UTLZTN_DAY_CNT"]
df_ip[numeric_cols] = df_ip[numeric_cols].apply(pd.to_numeric, errors="coerce")
df_ip = df_ip[df_ip["CLM_PMT_AMT"] >= 0].copy()  # drop negative-payment rows

inpatient_annual = (
    df_ip.groupby(["DESYNPUF_ID", "YEAR"], as_index=False).agg(
        total_inpatient_spend=("CLM_PMT_AMT", "sum"),
        number_of_admissions=("CLM_ID", "count"),
        total_inpatient_days=("CLM_UTLZTN_DAY_CNT", "sum"),
    )
)
print("Inpatient annual:", inpatient_annual.shape)


# 3. Outpatient Claims

with zipfile.ZipFile(base_dir / "176616_DE1_0_2008_to_2010_Outpatient_Claims_Sample_1.zip", "r") as z:
    z.extractall(base_dir)
    csv_name = z.namelist()[0]
    df_op = pd.read_csv(base_dir / csv_name)

df_op["CLM_FROM_DT"] = pd.to_datetime(
    df_op["CLM_FROM_DT"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce"
)
df_op["YEAR"] = df_op["CLM_FROM_DT"].dt.year
df_op["CLM_PMT_AMT"] = pd.to_numeric(df_op["CLM_PMT_AMT"], errors="coerce")

df_op = df_op[df_op["CLM_PMT_AMT"] >= 0].copy()
df_op = df_op.dropna(subset=["YEAR"])

outpatient_annual = (
    df_op.groupby(["DESYNPUF_ID", "YEAR"], as_index=False).agg(
        total_outpatient_spend=("CLM_PMT_AMT", "sum"),
        total_outpatient_visits=("CLM_ID", "count"),
    )
)
print("Outpatient annual:", outpatient_annual.shape)


# 4. Carrier Claims (Sample 1A + 1B)

payment_cols = [f"LINE_NCH_PMT_AMT_{i}" for i in range(1, 14)]


def load_carrier_sample(zip_name):
    """Load a carrier claims zip, parse dates, and compute per-claim total_amount."""
    with zipfile.ZipFile(base_dir / zip_name, "r") as z:
        z.extractall(base_dir)
        csv_name = z.namelist()[0]
        df = pd.read_csv(base_dir / csv_name)

    df["CLM_FROM_DT"] = pd.to_datetime(
        df["CLM_FROM_DT"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce"
    )
    df["YEAR"] = df["CLM_FROM_DT"].dt.year
    df[payment_cols] = df[payment_cols].apply(pd.to_numeric, errors="coerce")
    df["total_amount"] = df[payment_cols].sum(axis=1)  # NOTE: fixed to reference own dataframe
    return df


df_car_a = load_carrier_sample("DE1_0_2008_to_2010_Carrier_Claims_Sample_1A (2).zip")
df_car_b = load_carrier_sample("DE1_0_2008_to_2010_Carrier_Claims_Sample_1B.zip")

carrier_combined = pd.concat([df_car_a, df_car_b], ignore_index=True)
carrier_annual = (
    carrier_combined.groupby(["DESYNPUF_ID", "YEAR"], as_index=False).agg(
        total_carrier_spend=("total_amount", "sum"),
        number_of_carrier_claims=("CLM_ID", "count"),
    )
)
carrier_annual["YEAR"] = carrier_annual["YEAR"].astype(int)
print("Carrier annual:", carrier_annual.shape)


# 5. Master Panel + Prediction Targets

master = panel.merge(inpatient_annual, on=["DESYNPUF_ID", "YEAR"], how="left")
master = master.merge(outpatient_annual, on=["DESYNPUF_ID", "YEAR"], how="left")
master = master.merge(carrier_annual, on=["DESYNPUF_ID", "YEAR"], how="left")

fill_cols = [
    "total_inpatient_spend", "number_of_admissions", "total_inpatient_days",
    "total_outpatient_spend", "total_outpatient_visits",
    "total_carrier_spend", "number_of_carrier_claims",
]
master[fill_cols] = master[fill_cols].fillna(0)

spend_cols = ["total_inpatient_spend", "total_outpatient_spend", "total_carrier_spend"]
master["total_spend"] = master[spend_cols].sum(axis=1)

# high-cost label: top 10% of spend within each year
master["year_threshold"] = master.groupby("YEAR")["total_spend"].transform(lambda x: x.quantile(0.90))
master["high_cost"] = (master["total_spend"] > master["year_threshold"]).astype(int)

# forward-looking (t -> t+1) targets
master = master.sort_values(["DESYNPUF_ID", "YEAR"])
master["next_year_total_spend"] = master.groupby("DESYNPUF_ID")["total_spend"].shift(-1)
master["next_year_high_cost"] = master.groupby("DESYNPUF_ID")["high_cost"].shift(-1)

model_data = master.dropna(subset=["next_year_total_spend", "next_year_high_cost"]).copy()
print("Model data:", model_data.shape)


# 6. Train/Test Split (grouped by beneficiary to avoid leakage)

from sklearn.model_selection import GroupShuffleSplit

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(model_data, groups=model_data["DESYNPUF_ID"]))
train = model_data.iloc[train_idx]
test = model_data.iloc[test_idx]

assert len(set(train["DESYNPUF_ID"]) & set(test["DESYNPUF_ID"])) == 0, "beneficiary leakage detected"

feature_cols = [
    "age", "BENE_SEX_IDENT_CD", "BENE_RACE_CD", "BENE_ESRD_IND", "SP_STATE_CODE",
    "SP_ALZHDMTA", "SP_CHF", "SP_CHRNKIDN", "SP_CNCR", "SP_COPD",
    "SP_DEPRESSN", "SP_DIABETES", "SP_ISCHMCHT", "SP_OSTEOPRS", "SP_RA_OA", "SP_STRKETIA",
    "total_inpatient_spend", "number_of_admissions", "total_inpatient_days",
    "total_outpatient_spend", "total_outpatient_visits",
    "total_carrier_spend", "number_of_carrier_claims",
    "total_spend", "high_cost",
]
categorical_cols = ["BENE_SEX_IDENT_CD", "BENE_RACE_CD", "SP_STATE_CODE"]

X_train = train[feature_cols]
y_train_reg = train["next_year_total_spend"]
y_train_clf = train["next_year_high_cost"]

X_test = test[feature_cols]
y_test_reg = test["next_year_total_spend"]
y_test_clf = test["next_year_high_cost"]

X_train_encoded = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
X_test_encoded = pd.get_dummies(X_test, columns=categorical_cols, drop_first=True)
X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join="left", axis=1, fill_value=0)


# 7. Predictive Models

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, classification_report
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from scipy.stats import uniform, randint
from xgboost import XGBClassifier

# -- Linear Regression (spend) --
lin_reg = LinearRegression().fit(X_train_encoded, y_train_reg)
y_pred_reg = lin_reg.predict(X_test_encoded)
rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
r2 = r2_score(y_test_reg, y_pred_reg)
print(f"Linear Regression -- RMSE: {rmse:.2f}, R2: {r2:.4f}")

# -- Logistic Regression (high-cost classification) --
log_reg = LogisticRegression(max_iter=1000).fit(X_train_encoded, y_train_clf)
y_pred_proba = log_reg.predict_proba(X_test_encoded)[:, 1]
print(f"Logistic Regression AUC: {roc_auc_score(y_test_clf, y_pred_proba):.4f}")

# -- XGBoost Classifier (baseline) --
neg, pos = (y_train_clf == 0).sum(), (y_train_clf == 1).sum()
scale_pos_weight = neg / pos

xgb_clf = XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight, random_state=42, eval_metric="logloss",
).fit(X_train_encoded, y_train_clf)

y_pred_proba_xgb = xgb_clf.predict_proba(X_test_encoded)[:, 1]
print(f"XGBoost (baseline) AUC: {roc_auc_score(y_test_clf, y_pred_proba_xgb):.4f}")

# -- XGBoost Classifier (tuned) --
param_dist = {
    "n_estimators": randint(100, 500),
    "max_depth": randint(3, 8),
    "learning_rate": uniform(0.01, 0.19),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "min_child_weight": randint(1, 10),
}
group_kfold = GroupKFold(n_splits=5)
xgb_clf_base = XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric="logloss")

random_search = RandomizedSearchCV(
    xgb_clf_base, param_distributions=param_dist, n_iter=30, scoring="roc_auc",
    cv=group_kfold.split(X_train_encoded, y_train_clf, groups=train["DESYNPUF_ID"]),
    random_state=42, n_jobs=-1, verbose=1,
).fit(X_train_encoded, y_train_clf)

best_clf = random_search.best_estimator_
y_pred_proba_tuned = best_clf.predict_proba(X_test_encoded)[:, 1]
print(f"Tuned XGBoost Test AUC: {roc_auc_score(y_test_clf, y_pred_proba_tuned):.4f}")
print(classification_report(y_test_clf, best_clf.predict(X_test_encoded)))

# ===========================================================================
# 8. Causal Analysis: Effect of Primary Care Visits on Downstream Inpatient Spend
# ===========================================================================
# Design: baseline year (2008, confounders only) -> index/treatment year
# (2009, primary care visits) -> follow-up year (2010, inpatient spend outcome).
# Cohort restricted to beneficiaries with valid records in all three years.

em_codes = [str(c) for c in range(99201, 99216)]  # office/outpatient E&M codes
hcpcs_cols = [f"HCPCS_CD_{i}" for i in range(1, 14)]

carrier_combined["is_primary_care_claim"] = (
    carrier_combined[hcpcs_cols].isin(em_codes).any(axis=1).astype(int)
)

primary_care_annual = (
    carrier_combined.groupby(["DESYNPUF_ID", "YEAR"], as_index=False).agg(
        primary_care_visits=("is_primary_care_claim", "sum")
    )
)

master = master.merge(primary_care_annual, on=["DESYNPUF_ID", "YEAR"], how="left")
master["primary_care_visits"] = master["primary_care_visits"].fillna(0)

master = master.sort_values(["DESYNPUF_ID", "YEAR"])
master["next_year_inpatient_spend"] = master.groupby("DESYNPUF_ID")["total_inpatient_spend"].shift(-1)
master["prior_year_inpatient_spend"] = master.groupby("DESYNPUF_ID")["total_inpatient_spend"].shift(1)

# restrict to 2009 (treatment year) with valid baseline (2008) and follow-up (2010)
causal_data = master[master["YEAR"] == 2009].copy()
causal_data = causal_data.dropna(subset=["prior_year_inpatient_spend", "next_year_inpatient_spend"])
print("Causal cohort:", causal_data.shape, "unique beneficiaries:", causal_data["DESYNPUF_ID"].nunique())

# baseline (2008) chronic condition flags -- avoids conditioning on conditions
# that may have newly appeared during the treatment year itself
baseline_chronic = master[master["YEAR"] == 2008][["DESYNPUF_ID"] + chronic_cols].copy()
baseline_chronic = baseline_chronic.rename(columns={c: f"{c}_baseline" for c in chronic_cols})
causal_data = causal_data.merge(baseline_chronic, on="DESYNPUF_ID", how="left")

# baseline (2008) utilization -- avoids same-year simultaneity with treatment
util_cols = [
    "total_outpatient_spend", "total_outpatient_visits", "number_of_admissions",
    "total_carrier_spend", "number_of_carrier_claims",
]
baseline_utilization = master[master["YEAR"] == 2008][["DESYNPUF_ID"] + util_cols].copy()
baseline_utilization = baseline_utilization.rename(columns={c: f"{c}_baseline" for c in util_cols})
causal_data = causal_data.merge(baseline_utilization, on="DESYNPUF_ID", how="left")

# confounder set W: demographics + baseline chronic conditions + baseline utilization
demographic_cols = ["age", "BENE_SEX_IDENT_CD", "BENE_RACE_CD", "SP_STATE_CODE", "BENE_ESRD_IND"]
chronic_baseline_cols = [f"{c}_baseline" for c in chronic_cols]
utilization_baseline_cols = [f"{c}_baseline" for c in util_cols]
w_cols = demographic_cols + chronic_baseline_cols + utilization_baseline_cols + ["prior_year_inpatient_spend"]

W = causal_data[w_cols].copy()
W_encoded = pd.get_dummies(W, columns=["BENE_SEX_IDENT_CD", "BENE_RACE_CD", "SP_STATE_CODE"], drop_first=True)

T = causal_data[["primary_care_visits"]].copy()  # treatment
Y = causal_data["next_year_inpatient_spend"].copy()  # outcome

print("W:", W_encoded.shape, "T:", T.shape, "Y:", Y.shape)
print("Missing values in W:", W_encoded.isna().sum().sum())

# -- CausalForestDML --
from xgboost import XGBRegressor
from econml.dml import CausalForestDML

model_y = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, random_state=42)
model_t = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, random_state=42)

causal_forest = CausalForestDML(
    model_y=model_y, model_t=model_t,
    n_estimators=1000, min_samples_leaf=20, max_depth=None,
    cv=5, random_state=42,
)
causal_forest.fit(Y=Y, T=T, X=W_encoded, W=W_encoded)

# -- Dose-response curve: effect of moving from 0 visits to t1 visits --
t_grid = np.arange(0, 16)
avg_effects, lower_bounds, upper_bounds = [], [], []

for t1 in t_grid:
    T0 = np.zeros(len(W_encoded))
    T1 = np.full(len(W_encoded), t1)
    effects = causal_forest.effect(W_encoded, T0=T0, T1=T1)
    lb, ub = causal_forest.effect_interval(W_encoded, T0=T0, T1=T1, alpha=0.05)
    avg_effects.append(effects.mean())
    lower_bounds.append(lb.mean())
    upper_bounds.append(ub.mean())

plt.figure(figsize=(8, 5))
plt.plot(t_grid, avg_effects, marker="o", label="Estimated effect")
plt.fill_between(t_grid, lower_bounds, upper_bounds, alpha=0.2, label="95% CI")
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.xlabel("Primary care visits (relative to 0)")
plt.ylabel("Effect on next-year inpatient spend ($)")
plt.title("Dose-Response: Primary Care Visits vs. Downstream Inpatient Spend")
plt.legend()
plt.tight_layout()
plt.savefig("dose_response_curve.png", dpi=150)
plt.show()
