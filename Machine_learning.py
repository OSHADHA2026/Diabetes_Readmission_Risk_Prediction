# MEMBER 3 - MACHINE LEARNING
# Pipeline : Train/test split -> Preprocessing -> CV -> Model training -> Tuning

# %% [5. Train/Test Split by Patient]
outer_split = StratifiedGroupKFold(n_splits=OUTER_TEST_FOLDS, shuffle=True,
                                   random_state=RANDOM_SEED)

# only the first of the 5 folds is needed, so the loop stops after one pass
for dev_idx, test_idx in outer_split.split(X_fe, y, groups):
    break

X_dev  = X_fe.iloc[dev_idx].reset_index(drop=True)
X_test = X_fe.iloc[test_idx].reset_index(drop=True)
y_dev  = y.iloc[dev_idx].reset_index(drop=True)
y_test = y.iloc[test_idx].reset_index(drop=True)
groups_dev  = groups.iloc[dev_idx].reset_index(drop=True)
groups_test = groups.iloc[test_idx].reset_index(drop=True)

# original (un-engineered) test rows, kept for the subgroup check (race, gender, age)
X_test_raw = X.iloc[test_idx].reset_index(drop=True)

print(f"Development: {len(X_dev):,} rows, {groups_dev.nunique():,} patients, positive rate {y_dev.mean():.4f}")
print(f"Test       : {len(X_test):,} rows, {groups_test.nunique():,} patients, positive rate {y_test.mean():.4f}")

# No patient may appear in both sets
overlap = np.intersect1d(groups_dev.unique(), groups_test.unique())
print("Patients in both sets:", len(overlap))

if len(overlap) == 0:
    print("OK: no patient appears in both sets.")
else:
    print("WARNING: some patients appear in both sets - check the split!")

# %% [5.3 Cross-Validation Folds for Hyperparameter Tuning]
cv_splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

cv_folds = []
fold_number = 0
for train_idx, valid_idx in cv_splitter.split(X_dev, y_dev, groups_dev):
    cv_folds.append((train_idx, valid_idx))
    fold_number += 1

    shared = np.intersect1d(groups_dev.iloc[train_idx].unique(), groups_dev.iloc[valid_idx].unique())
    print(f"Fold {fold_number}: train={len(train_idx):,}  valid={len(valid_idx):,}  shared patients={len(shared)}")

# %% [6.1 Preprocessing]
numeric_steps = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
    ("scaler", RobustScaler(with_centering=False)),
])

categorical_steps = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
    ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=300)),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_steps, make_column_selector(dtype_include=np.number)),
    ("categorical", categorical_steps, make_column_selector(dtype_exclude=np.number)),
])

# %% [6.1 Preprocessing]
X_dev.head()

# %% [6.2 Fold-Specific Preprocessing and Caching]
t0 = time.time()

fold_data = []
for train_idx, valid_idx in tqdm(cv_folds, desc="Preparing cached folds"):
    fold_pre = clone(preprocessor).fit(X_dev.iloc[train_idx])
    fold_data.append({
        "X_train": fold_pre.transform(X_dev.iloc[train_idx]),
        "y_train": y_dev.iloc[train_idx].to_numpy(),
        "X_valid": fold_pre.transform(X_dev.iloc[valid_idx]),
        "y_valid": y_dev.iloc[valid_idx].to_numpy(),
        "valid_idx": valid_idx,
    })

print(f"Folds cached in {time.time() - t0:.0f}s. Features after preprocessing: {fold_data[0]['X_train'].shape[1]}")

# %% [6.4 Models and Fixed Settings]
model_classes = {
    "balanced_rf": BalancedRandomForestClassifier,
    "xgboost": XGBClassifier,
    "lightgbm": LGBMClassifier,
    "rusboost": RUSBoostClassifier,
}

fixed_params = {
    "balanced_rf": {"sampling_strategy": "all", "replacement": True, "bootstrap": False,
                    "random_state": RANDOM_SEED, "n_jobs": -1},
    "xgboost": {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
                "random_state": RANDOM_SEED, "n_jobs": -1, "verbosity": 0},
    "lightgbm": {"objective": "binary", "subsample_freq": 1, "importance_type": "gain",
                 "random_state": RANDOM_SEED, "n_jobs": -1, "verbosity": -1},
    "rusboost": {"random_state": RANDOM_SEED},
}

# %% [7. Hyperparameter Tuning (Optuna or Manual)]
best_params_all, final_params, oof_by_model = {}, {}, {}
studies, pruned_by_model, best_trial_score = {}, {}, {}

# %% [7. Hyperparameter Tuning (Optuna or Manual)]
for name in MODEL_NAMES:
    if name in oof_by_model:
        continue
    start = time.time()

    if TUNING_MODE[name] == "manual":
        # ---------- manual mode: use the values typed in the configuration cell ----------
        best_params = dict(MANUAL_PARAMS[name])
        pruned_by_model[name] = 0
        best_trial_score[name] = np.nan

    else:
        # ---------- Optuna mode ----------
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED, multivariate=True),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
        )

        for trial_number in tqdm(np.arange(N_TRIALS[name]), desc=f"Tuning {name}"):
            trial = study.ask()

            # --- search space ---
            if name == "balanced_rf":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                    "max_depth": trial.suggest_int("max_depth", 6, 30),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 60, log=True),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 50, log=True),
                    "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.1, 0.2]),
                    "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
                    "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.001),
                }
            elif name == "xgboost":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 200, 900),
                    "max_depth": trial.suggest_int("max_depth", 2, 7),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
                    "gamma": trial.suggest_float("gamma", 0.0, 2.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
                    "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 6.0),
                }
            elif name == "lightgbm":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 200, 900),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
                    "max_depth": trial.suggest_categorical("max_depth", [-1, 4, 6, 8]),
                    "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
                    "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 6.0),
                }
            else:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                    "learning_rate": trial.suggest_float("learning_rate", 0.05, 1.5, log=True),
                    "tree_depth": trial.suggest_int("tree_depth", 3, 8),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
                    "sampling_strategy": trial.suggest_categorical("sampling_strategy", ["auto", 0.3, 0.5, 0.8]),
                    "replacement": trial.suggest_categorical("replacement", [False, True]),
                }

            # RUSBoost takes a ready-made weak learner instead of a depth number
            model_params = dict(params)
            if name == "rusboost":
              model_params["estimator"] = DecisionTreeClassifier(
              max_depth=model_params.pop("tree_depth"),
              min_samples_leaf=model_params.pop("min_samples_leaf"),
              random_state=RANDOM_SEED)

            # --- score the trial fold by fold ---
            fold_scores = []
            pruned = False
            step = 0
            for fd in fold_data:
                model = model_classes[name](**fixed_params[name], **model_params)

                # a parameter set that cannot be fitted is dropped instead of stopping the run
                try:
                    model.fit(fd["X_train"], fd["y_train"])
                except ValueError:
                    pruned = True
                    break

                p = model.predict_proba(fd["X_valid"])[:, 1]

                # tuning score = 0.5 * ROC-AUC + 0.5 * recall at the accuracy floor
                y_v = fd["y_valid"]
                n_pos = y_v.sum()
                n_neg = len(y_v) - n_pos
                fpr, tpr, _ = roc_curve(y_v, p, drop_intermediate=False)
                acc = (tpr * n_pos + (n_neg - fpr * n_neg)) / len(y_v)
                acc, tpr = acc[1:], tpr[1:]                      # first point is threshold = inf
                ok = acc >= MIN_ACCURACY
                recall_floor = tpr[ok].max() if ok.any() else 0.0
                fold_scores.append(0.5 * roc_auc_score(y_v, p) + 0.5 * recall_floor)

                # let the pruner stop weak trials early
                trial.report(np.mean(fold_scores), step)
                if trial.should_prune():
                    pruned = True
                    break
                step += 1

            if pruned:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            else:
                study.tell(trial, np.mean(fold_scores))

        best_params = study.best_params
        studies[name] = study
        pruned_by_model[name] = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        best_trial_score[name] = study.best_value

    # ---------- parameters ready for the model constructor ----------
    model_params = dict(best_params)
    if name == "rusboost":
        model_params["estimator"] = DecisionTreeClassifier(
            max_depth=model_params.pop("tree_depth"),
            min_samples_leaf=model_params.pop("min_samples_leaf"),
            random_state=RANDOM_SEED)

    # ---------- out-of-fold predictions with the chosen parameters ----------
    oof = np.zeros(len(y_dev))
    for fd in tqdm(fold_data, desc=f"OOF predictions {name}"):
        model = model_classes[name](**fixed_params[name], **model_params)
        model.fit(fd["X_train"], fd["y_train"])
        oof[fd["valid_idx"]] = model.predict_proba(fd["X_valid"])[:, 1]

    best_params_all[name] = best_params
    final_params[name] = model_params
    oof_by_model[name] = oof

    print(f"  {name} ({TUNING_MODE[name]}): {pruned_by_model[name]} pruned trials | "
          f"{(time.time() - start) / 60:.1f} min\n")

# %% [7.1 Best Parameters for Each Model]
for name in MODEL_NAMES:
    print("=" * 60)
    print(f"{name.upper()}   (mode: {TUNING_MODE[name]})")
    if TUNING_MODE[name] == "optuna":
        print(f"Best Optuna trial score: {best_trial_score[name]:.4f}")
    print("-" * 60)
    for key, value in best_params_all[name].items():
        print(f"  {key:<20} {value}")

best_params_table = pd.DataFrame({
    "model": MODEL_NAMES,
    "mode": [TUNING_MODE[n] for n in MODEL_NAMES],
    "best_params": [json.dumps(best_params_all[n]) for n in MODEL_NAMES],
})
best_params_table
