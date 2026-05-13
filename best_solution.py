"""
best_solution.py — Maximum-performance regression pipeline
===========================================================
Target : bilissel_performans_skoru (0-10), metric = RMSE
Data   : train.csv (56 000 rows), test_x.csv (24 000 rows)

Improvements over solution_v2.py:
  * Extended feature engineering  (30+ new features, log/rank transforms)
  * OOF target encoding for ALL 7 categorical columns
  * 4 base models: LightGBM, XGBoost, CatBoost (all Optuna-tuned), ExtraTrees
  * Ridge meta-learner vs constrained weighted blend
  * Clip [0, 10] + rounding check
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import optuna
from optuna.samplers import TPESampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED    = 42
N_FOLDS = 5
np.random.seed(SEED)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("=" * 70)
print("1. Veri Yükleniyor")
print("=" * 70)
train = pd.read_csv("train.csv")
test  = pd.read_csv("test_x.csv")
sub   = pd.read_csv("sample_submission.csv")

TARGET = "bilissel_performans_skoru"
ID_COL = "id"
n_train = len(train)

print(f"Train : {train.shape}  |  Test : {test.shape}")
print(f"Target: mean={train[TARGET].mean():.4f}  std={train[TARGET].std():.4f}  "
      f"[{train[TARGET].min():.2f}, {train[TARGET].max():.2f}]")
miss = train.isnull().sum()
print(f"Eksik değerler:\n{miss[miss > 0].to_string()}")

# =============================================================================
# 2. COLUMN DEFINITIONS
# =============================================================================
CAT_COLS = ["cinsiyet", "meslek", "ulke", "kronotip",
            "ruh_sagligi_durumu", "mevsim", "gun_tipi"]
NUM_COLS = [c for c in train.columns
            if c not in CAT_COLS + [ID_COL, TARGET]]

# =============================================================================
# 3. PREPROCESSING
# =============================================================================
print("\n" + "=" * 70)
print("3. Ön İşleme & Özellik Mühendisliği")
print("=" * 70)

all_data = pd.concat([train.drop(columns=[TARGET]), test],
                     axis=0, ignore_index=True)

# --- Imputation (train statistics only — no leakage) -------------------------
train_medians = {c: train[c].median() for c in NUM_COLS}
train_modes   = {c: train[c].mode()[0] for c in CAT_COLS}
for c in NUM_COLS:
    all_data[c] = all_data[c].fillna(train_medians[c])
for c in CAT_COLS:
    all_data[c] = all_data[c].fillna(train_modes[c])

# =============================================================================
# 4. FEATURE ENGINEERING
# =============================================================================
EPS = 1e-5

# ── 4a. Binning ───────────────────────────────────────────────────────────────
all_data["age_group"] = pd.cut(
    all_data["yas"], bins=[0, 25, 35, 45, 55, 65, 120], labels=False
).astype(int)
all_data["stres_bin"] = pd.cut(
    all_data["stres_skoru"], bins=5, labels=False
).astype(int)
all_data["bmi_category"] = pd.cut(
    all_data["vucut_kitle_indeksi"],
    bins=[0, 18.5, 25, 30, 100], labels=False
).astype(int)
all_data["calisma_bin"] = pd.cut(
    all_data["gunluk_calisma_saati"], bins=5, labels=False
).astype(int)
all_data["rem_bin"] = pd.qcut(
    all_data["rem_yuzdesi"], q=5, labels=False, duplicates="drop"
).astype(int)

# ── 4b. Ratio features ────────────────────────────────────────────────────────
all_data["rem_derin_ratio"]    = all_data["rem_yuzdesi"] / (all_data["derin_uyku_yuzdesi"] + EPS)
all_data["kafein_per_calisma"] = all_data["uyku_oncesi_kafein_mg"] / (all_data["gunluk_calisma_saati"] + EPS)
all_data["adim_per_calisma"]   = all_data["gunluk_adim_sayisi"] / (all_data["gunluk_calisma_saati"] + EPS)
all_data["adim_per_stres"]     = all_data["gunluk_adim_sayisi"] / (all_data["stres_skoru"] + EPS)
all_data["uyku_kalitesi"]      = all_data["rem_yuzdesi"] + all_data["derin_uyku_yuzdesi"]
all_data["uyku_efficiency"]    = all_data["uyku_kalitesi"] / (all_data["uykuya_dalma_suresi_dk"] + 1)
all_data["rem_per_wakeup"]     = all_data["rem_yuzdesi"] / (all_data["gecelik_uyanma_sayisi"] + 1)
all_data["derin_per_onset"]    = all_data["derin_uyku_yuzdesi"] / (all_data["uykuya_dalma_suresi_dk"] + 1)
all_data["sleep_quality_idx"]  = all_data["uyku_kalitesi"] / (all_data["gecelik_uyanma_sayisi"] + 1)
all_data["stres_sleep_ratio"]  = all_data["stres_skoru"] / (all_data["uyku_kalitesi"] + EPS)
all_data["onset_per_wakeup"]   = all_data["uykuya_dalma_suresi_dk"] / (all_data["gecelik_uyanma_sayisi"] + 1)
all_data["calisma_per_yas"]    = all_data["gunluk_calisma_saati"] / (all_data["yas"] + EPS)
all_data["stres_per_yas"]      = all_data["stres_skoru"] / (all_data["yas"] + EPS)

# ── 4c. Interaction features ──────────────────────────────────────────────────
all_data["stres_x_kafein"]     = all_data["stres_skoru"] * all_data["uyku_oncesi_kafein_mg"]
all_data["stres_x_ekran"]      = all_data["stres_skoru"] * all_data["uyku_oncesi_ekran_suresi_dk"]
all_data["stres_x_uyanma"]     = all_data["stres_skoru"] * all_data["gecelik_uyanma_sayisi"]
all_data["stres_x_calisma"]    = all_data["stres_skoru"] * all_data["gunluk_calisma_saati"]
all_data["stres_x_rem"]        = all_data["stres_skoru"] * all_data["rem_yuzdesi"]
all_data["yas_x_bmi"]          = all_data["yas"] * all_data["vucut_kitle_indeksi"]
all_data["yas_x_stres"]        = all_data["yas"] * all_data["stres_skoru"]
all_data["kafein_x_ekran"]     = all_data["uyku_oncesi_kafein_mg"] * all_data["uyku_oncesi_ekran_suresi_dk"]
all_data["nabiz_x_stres"]      = all_data["dinlenik_nabiz_bpm"] * all_data["stres_skoru"]
all_data["nabiz_x_yas"]        = all_data["dinlenik_nabiz_bpm"] * all_data["yas"]
all_data["sekerleme_x_uyku"]   = all_data["sekerleme_suresi_dk"] * all_data["uyku_kalitesi"]
all_data["calisma_x_rem"]      = all_data["gunluk_calisma_saati"] * all_data["rem_yuzdesi"]
all_data["adim_x_nabiz"]       = all_data["gunluk_adim_sayisi"] * all_data["dinlenik_nabiz_bpm"]

# ── 4d. Composite health / performance scores ─────────────────────────────────
all_data["sleep_score"]   = (all_data["rem_yuzdesi"] + all_data["derin_uyku_yuzdesi"]
                              - all_data["gecelik_uyanma_sayisi"] * 2
                              - all_data["uykuya_dalma_suresi_dk"] * 0.1)
all_data["stress_burden"] = (all_data["stres_skoru"]
                              + all_data["uyku_oncesi_kafein_mg"] * 0.05
                              + all_data["uyku_oncesi_ekran_suresi_dk"] * 0.02)
all_data["aktif_yaşam"]   = (all_data["gunluk_adim_sayisi"] * 0.001
                              - all_data["gunluk_calisma_saati"] * 0.5
                              + all_data["sekerleme_suresi_dk"] * 0.05)

# ── 4e. Log transforms (for skewed features) ──────────────────────────────────
all_data["log_kafein"]   = np.log1p(all_data["uyku_oncesi_kafein_mg"])
all_data["log_adim"]     = np.log1p(all_data["gunluk_adim_sayisi"])
all_data["log_sekerleme"] = np.log1p(all_data["sekerleme_suresi_dk"])
all_data["log_calisma"]  = np.log1p(all_data["gunluk_calisma_saati"])
all_data["log_stres"]    = np.log1p(all_data["stres_skoru"])

# ── 4f. Absolute weekend sleep difference ────────────────────────────────────
all_data["abs_hafta_sonu"] = all_data["hafta_sonu_uyku_farki_saat"].abs()

# ── 4g. Label encoding of categoricals ───────────────────────────────────────
le_maps = {}
for c in CAT_COLS:
    le = LabelEncoder()
    all_data[c] = le.fit_transform(all_data[c].astype(str))
    le_maps[c] = le

# ── 4h. Polynomial features for top-5 correlated raw numerics ────────────────
_tv = all_data.iloc[:n_train].copy()
_tv[TARGET] = train[TARGET].values
raw_corr = _tv[NUM_COLS].corrwith(_tv[TARGET]).abs().sort_values(ascending=False)
TOP_NUM  = raw_corr.head(5).index.tolist()
print(f"\nTop 5 korelasyon (polinom için): {TOP_NUM}")
for c in TOP_NUM:
    all_data[f"{c}_sq"]   = all_data[c] ** 2
    all_data[f"{c}_cube"] = all_data[c] ** 3

# ── 4i. Percentile rank features for top-4 ───────────────────────────────────
for c in TOP_NUM[:4]:
    all_data[f"{c}_rank"] = all_data[c].rank(pct=True)

# =============================================================================
# 5. SPLIT BACK + FOLDS
# =============================================================================
X_train_base = all_data.iloc[:n_train].drop(columns=[ID_COL]).reset_index(drop=True)
X_test_base  = all_data.iloc[n_train:].drop(columns=[ID_COL]).reset_index(drop=True)
y_train      = train[TARGET].values
print(f"\nX_train (before TE): {X_train_base.shape}")

target_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
skf   = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(X_train_base, target_bins))

# =============================================================================
# 6. OOF TARGET ENCODING — ALL 7 CATEGORICAL COLUMNS
# =============================================================================
print("\n" + "=" * 70)
print("6. OOF Target Encoding (7 kategorik sütun)")
print("=" * 70)
GLOBAL_MEAN = y_train.mean()
GLOBAL_STD  = y_train.std()
X_train = X_train_base.copy()
X_test  = X_test_base.copy()

TE_COLS = CAT_COLS  # all 7

for col in TE_COLS:
    X_train[f"{col}_te_mean"] = np.nan
    X_train[f"{col}_te_std"]  = np.nan

    for tr_idx, val_idx in folds:
        fold_df = pd.DataFrame({col: X_train.loc[tr_idx, col].values,
                                "y": y_train[tr_idx]})
        agg = fold_df.groupby(col)["y"].agg(["mean", "std"]).reset_index()
        agg.columns = [col, f"{col}_te_mean", f"{col}_te_std"]
        val_view = X_train.loc[val_idx, [col]].merge(agg, on=col, how="left")
        X_train.loc[val_idx, f"{col}_te_mean"] = val_view[f"{col}_te_mean"].values
        X_train.loc[val_idx, f"{col}_te_std"]  = val_view[f"{col}_te_std"].values

    full_df  = pd.DataFrame({col: X_train[col].values, "y": y_train})
    full_agg = full_df.groupby(col)["y"].agg(["mean", "std"]).reset_index()
    full_agg.columns = [col, f"{col}_te_mean", f"{col}_te_std"]
    tv = X_test[[col]].merge(full_agg, on=col, how="left")
    X_test[f"{col}_te_mean"] = tv[f"{col}_te_mean"].values
    X_test[f"{col}_te_std"]  = tv[f"{col}_te_std"].values

    for df in [X_train, X_test]:
        df[f"{col}_te_mean"] = df[f"{col}_te_mean"].fillna(GLOBAL_MEAN)
        df[f"{col}_te_std"]  = df[f"{col}_te_std"].fillna(GLOBAL_STD)

print(f"Final feature count: {X_train.shape[1]}")

# =============================================================================
# 7. OPTUNA — LIGHTGBM (50 trials)
# =============================================================================
print("\n" + "=" * 70)
print("7. Optuna — LightGBM (50 deneme)")
print("=" * 70)

def lgb_objective(trial):
    params = {
        "objective": "regression", "metric": "rmse",
        "verbosity": -1, "n_jobs": -1, "random_state": SEED,
        "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "num_leaves":        trial.suggest_int  ("num_leaves", 16, 512),
        "max_depth":         trial.suggest_int  ("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int  ("min_child_samples", 5, 100),
        "feature_fraction":  trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.4, 1.0),
        "bagging_freq":      trial.suggest_int  ("bagging_freq", 1, 10),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "min_split_gain":    trial.suggest_float("min_split_gain", 0.0, 0.5),
        "n_estimators": 2000,
    }
    oof = np.zeros(n_train)
    for tr_idx, val_idx in folds:
        m = lgb.LGBMRegressor(**params)
        m.fit(X_train.iloc[tr_idx], y_train[tr_idx],
              eval_set=[(X_train.iloc[val_idx], y_train[val_idx])],
              callbacks=[lgb.early_stopping(50, verbose=False),
                         lgb.log_evaluation(-1)])
        oof[val_idx] = m.predict(X_train.iloc[val_idx],
                                  num_iteration=m.best_iteration_)
    return np.sqrt(mean_squared_error(y_train, oof))

lgb_study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
lgb_study.optimize(lgb_objective, n_trials=50, show_progress_bar=False)
print(f"En iyi LGB CV RMSE : {lgb_study.best_value:.5f}")
print(f"En iyi params : {lgb_study.best_params}")

# Final LGB training
lgb_params = lgb_study.best_params.copy()
lgb_params.update({"objective": "regression", "metric": "rmse",
                   "verbosity": -1, "n_jobs": -1, "random_state": SEED,
                   "n_estimators": 4000})

oof_lgb  = np.zeros(n_train)
pred_lgb = np.zeros(len(X_test))
print("\nLGB final eğitim:")
for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    m = lgb.LGBMRegressor(**lgb_params)
    m.fit(X_train.iloc[tr_idx], y_train[tr_idx],
          eval_set=[(X_train.iloc[val_idx], y_train[val_idx])],
          callbacks=[lgb.early_stopping(100, verbose=False),
                     lgb.log_evaluation(-1)])
    oof_lgb[val_idx] = m.predict(X_train.iloc[val_idx],
                                   num_iteration=m.best_iteration_)
    pred_lgb += m.predict(X_test, num_iteration=m.best_iteration_) / N_FOLDS
    fr = np.sqrt(mean_squared_error(y_train[val_idx], oof_lgb[val_idx]))
    print(f"  Fold {fold}: {fr:.5f}  (iter={m.best_iteration_})")
LGB_OOF = np.sqrt(mean_squared_error(y_train, oof_lgb))
print(f"LGB OOF RMSE: {LGB_OOF:.5f}")

# =============================================================================
# 8. OPTUNA — XGBOOST (35 trials)
# =============================================================================
print("\n" + "=" * 70)
print("8. Optuna — XGBoost (35 deneme)")
print("=" * 70)

def xgb_objective(trial):
    params = {
        "objective": "reg:squarederror", "eval_metric": "rmse",
        "tree_method": "hist", "verbosity": 0, "n_jobs": -1,
        "random_state": SEED,
        "learning_rate":      trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "max_depth":          trial.suggest_int  ("max_depth", 3, 12),
        "min_child_weight":   trial.suggest_int  ("min_child_weight", 1, 30),
        "subsample":          trial.suggest_float("subsample", 0.4, 1.0),
        "colsample_bytree":   trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "colsample_bylevel":  trial.suggest_float("colsample_bylevel", 0.4, 1.0),
        "reg_alpha":          trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":         trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "gamma":              trial.suggest_float("gamma", 0.0, 5.0),
        "n_estimators": 2000,
        "early_stopping_rounds": 50,
    }
    oof = np.zeros(n_train)
    for tr_idx, val_idx in folds:
        m = xgb.XGBRegressor(**params)
        m.fit(X_train.iloc[tr_idx], y_train[tr_idx],
              eval_set=[(X_train.iloc[val_idx], y_train[val_idx])],
              verbose=False)
        oof[val_idx] = m.predict(X_train.iloc[val_idx])
    return np.sqrt(mean_squared_error(y_train, oof))

xgb_study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
xgb_study.optimize(xgb_objective, n_trials=35, show_progress_bar=False)
print(f"En iyi XGB CV RMSE : {xgb_study.best_value:.5f}")
print(f"En iyi params : {xgb_study.best_params}")

# Final XGB training
xgb_params = xgb_study.best_params.copy()
xgb_params.update({"objective": "reg:squarederror", "eval_metric": "rmse",
                   "tree_method": "hist", "verbosity": 0, "n_jobs": -1,
                   "random_state": SEED, "n_estimators": 4000,
                   "early_stopping_rounds": 100})

oof_xgb  = np.zeros(n_train)
pred_xgb = np.zeros(len(X_test))
print("\nXGB final eğitim:")
for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    m = xgb.XGBRegressor(**xgb_params)
    m.fit(X_train.iloc[tr_idx], y_train[tr_idx],
          eval_set=[(X_train.iloc[val_idx], y_train[val_idx])],
          verbose=False)
    oof_xgb[val_idx] = m.predict(X_train.iloc[val_idx])
    pred_xgb += m.predict(X_test) / N_FOLDS
    fr = np.sqrt(mean_squared_error(y_train[val_idx], oof_xgb[val_idx]))
    print(f"  Fold {fold}: {fr:.5f}")
XGB_OOF = np.sqrt(mean_squared_error(y_train, oof_xgb))
print(f"XGB OOF RMSE: {XGB_OOF:.5f}")

# =============================================================================
# 9. OPTUNA — CATBOOST (25 trials)
# =============================================================================
print("\n" + "=" * 70)
print("9. Optuna — CatBoost (25 deneme)")
print("=" * 70)

def cat_objective(trial):
    params = {
        "iterations": 2000,
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "depth":            trial.suggest_int  ("depth", 4, 10),
        "l2_leaf_reg":      trial.suggest_float("l2_leaf_reg", 0.5, 10.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.5),
        "random_strength":  trial.suggest_float("random_strength", 0.5, 3.0),
        "border_count":     trial.suggest_int  ("border_count", 32, 255),
        "random_seed": SEED,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "verbose": False,
        "early_stopping_rounds": 50,
    }
    oof = np.zeros(n_train)
    for tr_idx, val_idx in folds:
        m = CatBoostRegressor(**params)
        m.fit(X_train.iloc[tr_idx], y_train[tr_idx],
              eval_set=(X_train.iloc[val_idx], y_train[val_idx]))
        oof[val_idx] = m.predict(X_train.iloc[val_idx])
    return np.sqrt(mean_squared_error(y_train, oof))

cat_study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
cat_study.optimize(cat_objective, n_trials=25, show_progress_bar=False)
print(f"En iyi CatBoost CV RMSE : {cat_study.best_value:.5f}")
print(f"En iyi params : {cat_study.best_params}")

# Final CatBoost training
cat_params = cat_study.best_params.copy()
cat_params.update({"iterations": 4000, "random_seed": SEED,
                   "loss_function": "RMSE", "eval_metric": "RMSE",
                   "verbose": False, "early_stopping_rounds": 100})

oof_cat  = np.zeros(n_train)
pred_cat = np.zeros(len(X_test))
print("\nCatBoost final eğitim:")
for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    m = CatBoostRegressor(**cat_params)
    m.fit(X_train.iloc[tr_idx], y_train[tr_idx],
          eval_set=(X_train.iloc[val_idx], y_train[val_idx]))
    oof_cat[val_idx] = m.predict(X_train.iloc[val_idx])
    pred_cat += m.predict(X_test) / N_FOLDS
    fr = np.sqrt(mean_squared_error(y_train[val_idx], oof_cat[val_idx]))
    print(f"  Fold {fold}: {fr:.5f}")
CAT_OOF = np.sqrt(mean_squared_error(y_train, oof_cat))
print(f"CatBoost OOF RMSE: {CAT_OOF:.5f}")

# =============================================================================
# 10. EXTRA TREES (4th base model — diversity)
# =============================================================================
print("\n" + "=" * 70)
print("10. ExtraTrees (5-Fold, sabit parametreler)")
print("=" * 70)

et_params = {
    "n_estimators": 800,
    "max_features": 0.5,
    "min_samples_leaf": 3,
    "n_jobs": -1,
    "random_state": SEED,
}

oof_et  = np.zeros(n_train)
pred_et = np.zeros(len(X_test))
for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    m = ExtraTreesRegressor(**et_params)
    m.fit(X_train.iloc[tr_idx], y_train[tr_idx])
    oof_et[val_idx] = m.predict(X_train.iloc[val_idx])
    pred_et += m.predict(X_test) / N_FOLDS
    fr = np.sqrt(mean_squared_error(y_train[val_idx], oof_et[val_idx]))
    print(f"  Fold {fold}: {fr:.5f}")
ET_OOF = np.sqrt(mean_squared_error(y_train, oof_et))
print(f"ExtraTrees OOF RMSE: {ET_OOF:.5f}")

# =============================================================================
# 11. STACKING
# =============================================================================
print("\n" + "=" * 70)
print("11. Stacking — Ridge Meta + Ağırlıklı Blend")
print("=" * 70)

oof_stack  = np.column_stack([oof_lgb, oof_xgb, oof_cat, oof_et])
test_stack = np.column_stack([pred_lgb, pred_xgb, pred_cat, pred_et])

# 11a. Ridge meta (folded)
ridge_oof  = np.zeros(n_train)
ridge_test = np.zeros(len(X_test))
for tr_idx, val_idx in folds:
    meta = Ridge(alpha=1.0, random_state=SEED)
    meta.fit(oof_stack[tr_idx], y_train[tr_idx])
    ridge_oof[val_idx] = meta.predict(oof_stack[val_idx])
    ridge_test += meta.predict(test_stack) / N_FOLDS
RIDGE_RMSE = np.sqrt(mean_squared_error(y_train, ridge_oof))
print(f"Ridge meta OOF RMSE : {RIDGE_RMSE:.5f}")

# 11b. Constrained weighted blend (Nelder-Mead)
def blend_loss(w, preds, y):
    w = np.clip(w, 0, None)
    s = w.sum()
    return np.sqrt(mean_squared_error(y, preds @ (w / s))) if s > 0 else 1e9

res     = minimize(blend_loss, x0=np.ones(4) / 4, args=(oof_stack, y_train),
                   method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 50000})
w_blend = np.clip(res.x, 0, None)
w_blend = w_blend / w_blend.sum()
blend_oof  = oof_stack  @ w_blend
blend_test = test_stack @ w_blend
BLEND_RMSE = np.sqrt(mean_squared_error(y_train, blend_oof))
print(f"Weighted blend OOF  : {BLEND_RMSE:.5f}")
print(f"  Weights — LGB:{w_blend[0]:.3f}  XGB:{w_blend[1]:.3f}  "
      f"Cat:{w_blend[2]:.3f}  ET:{w_blend[3]:.3f}")

# 11c. Pick the better ensemble
if RIDGE_RMSE < BLEND_RMSE:
    final_oof, final_test = ridge_oof, ridge_test
    best_method, best_oof_rmse = "Ridge Meta", RIDGE_RMSE
else:
    final_oof, final_test = blend_oof, blend_test
    best_method, best_oof_rmse = "Weighted Blend", BLEND_RMSE
print(f"\nSeçilen: {best_method}  (OOF RMSE = {best_oof_rmse:.5f})")

# =============================================================================
# 12. POST-PROCESSING
# =============================================================================
print("\n" + "=" * 70)
print("12. Post-processing")
print("=" * 70)

final_clipped = np.clip(final_test, 0, 10)
oof_clipped   = np.clip(final_oof,  0, 10)
CLIP_RMSE     = np.sqrt(mean_squared_error(y_train, oof_clipped))
ROUND_RMSE    = np.sqrt(mean_squared_error(y_train, np.round(oof_clipped, 2)))
print(f"Clip only  OOF RMSE : {CLIP_RMSE:.5f}")
print(f"Clip+round OOF RMSE : {ROUND_RMSE:.5f}")

if ROUND_RMSE < CLIP_RMSE:
    final_preds = np.round(final_clipped, 2)
    chosen_post = "clip + round(2dp)"
    final_rmse  = ROUND_RMSE
else:
    final_preds = final_clipped
    chosen_post = "clip only"
    final_rmse  = CLIP_RMSE
print(f"Seçilen: {chosen_post}")

# =============================================================================
# 13. SUBMISSION
# =============================================================================
submission = pd.DataFrame({
    ID_COL: test[ID_COL].values,
    TARGET:  final_preds,
})
submission.to_csv("submission.csv", index=False)

# Validation
assert submission.shape == (24000, 2), f"Shape error: {submission.shape}"
assert list(submission.columns) == list(sub.columns), "Column mismatch"
assert submission[TARGET].between(0, 10).all(), "Out-of-range predictions"

print("\n" + "=" * 70)
print("FINAL ÖZET")
print("=" * 70)
print(f"  LightGBM OOF RMSE  : {LGB_OOF:.5f}")
print(f"  XGBoost  OOF RMSE  : {XGB_OOF:.5f}")
print(f"  CatBoost OOF RMSE  : {CAT_OOF:.5f}")
print(f"  ExtraTrees OOF RMSE: {ET_OOF:.5f}")
print(f"  Ridge meta OOF RMSE: {RIDGE_RMSE:.5f}")
print(f"  Blend OOF RMSE     : {BLEND_RMSE:.5f}")
print(f"  Seçilen ensemble   : {best_method}")
print(f"  Post-proc          : {chosen_post}")
print(f"  *** FINAL OOF RMSE : {final_rmse:.5f} ***")
print(f"  submission.csv     : {len(submission)} satır yazıldı ✓")
print("=" * 70)
