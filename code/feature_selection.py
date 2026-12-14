"""Feature selection for the categorical-factor simulation benchmark."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.special import softmax, logit
from solver import (
    grid,
    inner_splits,
    loss_gradient,
    solve,
    SolverState,
    RegularizationSummary,
)

GRASP_METHODS = ("GRASP_GAMMA2",)
TUNED_METHODS = (
    *GRASP_METHODS,
    "LASSO",
    "PLAIN_GROUP_LASSO",
    "ADAPTIVE_GROUP_LASSO",
    "ELASTIC_NET",
)
METHODS = (*TUNED_METHODS, "STABILITY_SELECTION", "BORUTA", "mySHAP", "AFS")
AFS_PATH = str(
    Path(__file__).resolve().parents[1] / "compare_model/AAAI-2019-AFS-master"
)


def suggest_xgb_params(trial, cfg):
    return dict(
        n_estimators=trial.suggest_int(
            "n_estimators", *cfg["n_estimators"][:2], step=cfg["n_estimators"][2]
        ),
        max_depth=trial.suggest_int(
            "max_depth", *cfg["max_depth"][:2], step=cfg["max_depth"][2]
        ),
        learning_rate=trial.suggest_float(
            "learning_rate", *cfg["learning_rate"][:2], log=True
        ),
        subsample=trial.suggest_categorical("subsample", cfg["subsample"]),
        colsample_bytree=trial.suggest_categorical(
            "colsample_bytree", cfg["colsample_bytree"]
        ),
        gamma=trial.suggest_float("gamma", *cfg["gamma"][:2], step=cfg["gamma"][2]),
        scale_pos_weight=trial.suggest_categorical(
            "scale_pos_weight", cfg["scale_pos_weight"]
        ),
        min_child_weight=trial.suggest_int(
            "min_child_weight",
            *cfg["min_child_weight"][:2],
            step=cfg["min_child_weight"][2],
        ),
        random_state=42,
    )


def import_afs_modules():
    """Load the separately obtained AFS modules from the local dependency path."""
    import importlib.util

    if AFS_PATH in sys.path:
        sys.path.remove(AFS_PATH)
    sys.path.insert(0, AFS_PATH)
    model_path = os.path.join(AFS_PATH, "model.py")
    utils_path = os.path.join(AFS_PATH, "utils.py")
    if not os.path.exists(model_path) or not os.path.exists(utils_path):
        print(
            f"AFS files are missing under {AFS_PATH}. Run python code/prepare_afs.py first."
        )
        return (None, None)
    try:
        utils_spec = importlib.util.spec_from_file_location("afs_utils", utils_path)
        model_spec = importlib.util.spec_from_file_location("afs_model", model_path)
        if model_spec is None or utils_spec is None:
            print(
                f"Warning: Failed to create import specs for AFS modules under {AFS_PATH}"
            )
            return (None, None)
        afs_utils = importlib.util.module_from_spec(utils_spec)
        utils_spec.loader.exec_module(afs_utils)
        sys.modules["utils"] = afs_utils
        afs_model = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(afs_model)
        return (afs_model, afs_utils.BatchCreate)
    except Exception as e:
        print(f"Warning: Could not import AFS model or utils from {AFS_PATH}: {e}")
        return (None, None)


def run_afs_train(sess, train_X, train_Y, val_X, val_Y, FLAGS, BatchCreate):
    import tensorflow as tf

    X = tf.compat.v1.get_collection("input")[0]
    Y = tf.compat.v1.get_collection("output")[0]
    Iterator = BatchCreate(train_X, train_Y)
    for step in range(1, FLAGS.train_step + 1):
        if val_X is not None and val_Y is not None and (step % 100 == 0):
            val_loss, val_accuracy = sess.run(
                tf.compat.v1.get_collection("validate_ops"),
                feed_dict={X: val_X, Y: val_Y},
            )
            print(
                "[%4d] AFS-loss:%.12f AFS-accuracy:%.6f"
                % (step, val_loss, val_accuracy)
            )
        xs, ys = Iterator.next_batch(FLAGS.batch_size)
        _, A = sess.run(
            tf.compat.v1.get_collection("train_ops"), feed_dict={X: xs, Y: ys}
        )
    return A


def afs_training_parameters(n, p, train_step=3000):
    from types import SimpleNamespace

    return SimpleNamespace(
        input_size=p,
        output_size=2,
        E_node=32,
        A_node=2,
        set_seed=48,
        L_node=500,
        moving_average_decay=0.99,
        regularization_rate=0.0001,
        learning_rate_base=0.8,
        learning_rate_decay=0.99,
        batch_size=100 if n >= 100 else max(1, n // 2),
        train_step=train_step,
    )


def afs_rank_training(X, y, *, train_step=3000):
    import tensorflow as tf

    model, BatchCreate = import_afs_modules()
    if model is None:
        raise ImportError("Cannot import AFS; run python code/prepare_afs.py and see the README")
    flags = afs_training_parameters(len(X), X.shape[1], train_step)
    model.FLAGS = flags
    state = np.random.get_state()
    try:
        np.random.seed(48)
        with tf.Graph().as_default():
            tf.compat.v1.set_random_seed(48)
            model.build(max(1, len(X) // flags.batch_size))
            config = tf.compat.v1.ConfigProto(
                device_count={"GPU": 0},
                intra_op_parallelism_threads=1,
                inter_op_parallelism_threads=1,
            )
            with tf.compat.v1.Session(config=config) as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                attention = run_afs_train(
                    sess,
                    np.asarray(X, np.float32),
                    np.eye(2, dtype=np.float32)[np.asarray(y, int)],
                    None,
                    None,
                    flags,
                    BatchCreate,
                )
        weights = np.asarray(attention.mean(0), float)
        if weights.shape != (X.shape[1],) or not np.isfinite(weights).all():
            raise FloatingPointError(
                "AFS attention weights have invalid shape or values"
            )
        return dict(
            ranking=np.argsort(weights)[::-1].tolist(),
            weights=weights.tolist(),
            parameters=vars(flags),
        )
    finally:
        np.random.set_state(state)


def afs_evaluate_k(X, y, validation, validation_y, ranking, ks, *, train_step=3000):
    import tensorflow as tf

    model, _ = import_afs_modules()
    flags = afs_training_parameters(len(X), X.shape[1], train_step)
    model.FLAGS = flags
    scores = []
    state = np.random.get_state()
    try:
        for k in ks:
            np.random.seed(48)
            with tf.Graph().as_default():
                tf.compat.v1.set_random_seed(48)
                indices = ranking[:k]
                config = tf.compat.v1.ConfigProto(
                    device_count={"GPU": 0},
                    intra_op_parallelism_threads=1,
                    inter_op_parallelism_threads=1,
                )
                accuracy = model.test(
                    k,
                    np.asarray(X, np.float32)[:, indices],
                    np.eye(2, dtype=np.float32)[np.asarray(y, int)],
                    np.asarray(validation, np.float32)[:, indices],
                    np.eye(2, dtype=np.float32)[np.asarray(validation_y, int)],
                    max(1, len(X) // flags.batch_size),
                    k,
                    session_config=config,
                )
            if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
                raise FloatingPointError("Invalid accuracy for an AFS K candidate")
            scores.append(dict(k=k, validation_accuracy=float(accuracy)))
    finally:
        np.random.set_state(state)
    return scores


def _selection_data(X, y, feature_mapping):
    if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
        raise ValueError("Feature selection requires a DataFrame with unique columns")
    values, labels = (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=float).reshape(-1),
    )
    if not len(values) or not values.shape[1] or len(values) != len(labels):
        raise ValueError("Empty selection inputs or unequal feature and label lengths")
    if (
        not np.isfinite(values).all()
        or not np.isfinite(labels).all()
        or set(np.unique(labels)) != {0, 1}
    ):
        raise ValueError(
            "Feature selection requires finite features and both binary outcome classes"
        )
    groups = []
    for name, columns in feature_mapping.items():
        if not columns or any((column not in X.columns for column in columns)):
            raise ValueError(f"Empty group or missing encoded columns: {name}")
        groups.append(
            np.array([X.columns.get_loc(column) for column in columns], dtype=int)
        )
    if not groups or not np.array_equal(
        np.sort(np.concatenate(groups)), np.arange(values.shape[1])
    ):
        raise ValueError("Groups must be disjoint and cover every encoded column")
    return (values, labels, groups)


def official_stability_class():
    """Import the vendored implementation with compatibility aliases for older sklearn paths."""
    package_root = str(Path(__file__).resolve().parents[1] / "compare_model")
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    import joblib
    import sklearn.linear_model._base as linear_base

    aliases = {
        "sklearn.externals.joblib": joblib,
        "sklearn.linear_model.base": linear_base,
    }
    previous = {key: sys.modules.get(key) for key in aliases}
    try:
        sys.modules.update(aliases)
        from stability_selection import StabilitySelection

        return StabilitySelection
    finally:
        for key, value in previous.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class XGBTeacherCache:

    def __init__(self, options):
        self.options = options
        self.memory = {}
        self.hits = 0
        self.searches = 0

    def context(self, X, y, mapping, *, context):
        key = (X.shape, X.to_numpy().tobytes(), np.asarray(y).tobytes())
        if key in self.memory:
            self.hits += 1
            return self.memory[key]
        import optuna
        from xgboost import XGBClassifier, DMatrix
        from sklearn.metrics import roc_auc_score

        started = perf_counter()
        splits = inner_splits(X, y, self.options["regularization"])

        def objective(trial):
            params = dict(
                suggest_xgb_params(trial, self.options["teacher"]["search_space"]),
                n_jobs=1,
            )
            scores = []
            for train, valid in splits:
                model = XGBClassifier(**params).fit(X.iloc[train], y.iloc[train])
                scores.append(
                    float(
                        roc_auc_score(
                            y.iloc[valid], model.predict_proba(X.iloc[valid])[:, 1]
                        )
                    )
                )
            trial.set_user_attr("fold_auc", scores)
            return float(np.mean(scores))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.options["teacher"]["seed"]),
        )
        self.searches += 1
        study.optimize(
            objective, n_trials=self.options["teacher"]["n_trials"], n_jobs=1
        )
        best = min(study.trials, key=lambda t: (-t.value, t.number))
        params = dict(best.params, random_state=42, n_jobs=1)
        teacher = XGBClassifier(**params).fit(X, y)
        booster = teacher.get_booster()
        matrix = DMatrix(X)
        raw_contributions = booster.predict(
            matrix, pred_contribs=True, approx_contribs=False
        )
        contributions = np.asarray(raw_contributions, float)
        # Exclude the SHAP bias column before averaging absolute contributions.
        columns = np.mean(np.abs(contributions[:, :-1]), axis=0)
        scores = [
            float(columns[[X.columns.get_loc(c) for c in members]].mean())
            for members in mapping.values()
        ]
        item = dict(
            search_config=self.options["teacher"]["search_space"],
            context=context,
            training_rows=X.index.tolist(),
            training_labels=y.tolist(),
            group_mapping={k: list(v) for k, v in mapping.items()},
            n_train=len(X),
            n_events=int(y.sum()),
            columns=list(X.columns),
            groups=list(mapping),
            best_trial=best.number,
            best_auc=float(best.value),
            teacher_params=params,
            xgb_gamma=float(params["gamma"]),
            group_scores=scores,
            elapsed_seconds=perf_counter() - started,
            trials=[
                dict(
                    number=t.number,
                    value=float(t.value),
                    params=t.params,
                    fold_auc=t.user_attrs["fold_auc"],
                )
                for t in study.trials
            ],
        )
        self.memory[key] = item
        return item


def stability_c_candidates(values=None):
    grid = (
        np.logspace(-5, -2, 25) if values is None else np.asarray(values, dtype=float)
    )
    if (
        grid.shape != (25,)
        or not np.isfinite(grid).all()
        or (grid <= 0).any()
        or (np.diff(grid) <= 0).any()
    ):
        raise ValueError(
            "Stability selection requires 25 finite positive strictly increasing C values"
        )
    return grid


def _select_native(
    X,
    y,
    mapping,
    method,
    options,
    *,
    teacher_cache=None,
    max_iter=None,
    afs_k_values=None,
    stability_c_grid=None,
):
    values, labels, group_indices = _selection_data(X, y, mapping)
    if isinstance(y, pd.Series) and (not y.index.equals(X.index)):
        raise ValueError("Training matrix and labels have different row indices")
    y = pd.Series(labels, index=X.index)
    if method not in METHODS:
        raise ValueError("Unsupported method: " + method)
    if stability_c_grid is not None and method != "STABILITY_SELECTION":
        raise ValueError("A stability C grid is only valid for STABILITY_SELECTION")
    if afs_k_values is not None and method != "AFS":
        raise ValueError("AFS candidates are only valid for AFS")
    if method in ("AFS", "mySHAP"):
        return select_nonlambda(
            X,
            y,
            mapping,
            method,
            options,
            teacher_cache=teacher_cache,
            afs_k_values=afs_k_values,
        )
    if method in ("STABILITY_SELECTION", "BORUTA"):
        started = perf_counter()
        if method == "STABILITY_SELECTION":
            from sklearn.linear_model import LogisticRegression
            from sklearn.exceptions import ConvergenceWarning

            c_grid = stability_c_candidates(stability_c_grid)
            StabilitySelection = official_stability_class()
            state = np.random.get_state()
            try:
                np.random.seed(options["stability_selection"]["seed"])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    fitted = StabilitySelection(
                        base_estimator=LogisticRegression(
                            penalty="l1",
                            solver="liblinear",
                            max_iter=options["stability_selection"]["base_max_iter"],
                        ),
                        lambda_name="C",
                        lambda_grid=c_grid,
                        n_bootstrap_iterations=options["stability_selection"][
                            "bootstrap_iterations"
                        ],
                        sample_fraction=options["stability_selection"][
                            "sample_fraction"
                        ],
                        threshold=options["stability_selection"]["threshold"],
                    ).fit(values, labels)
                mask = fitted.get_support()
            finally:
                np.random.set_state(state)
            warning_rows = [
                str(w.message)
                for w in caught
                if issubclass(w.category, ConvergenceWarning)
            ]
            if not np.isfinite(fitted.stability_scores_).all():
                raise FloatingPointError(
                    "Stability selection returned nonfinite frequencies"
                )
            diagnostics = dict(
                package_source="vendored_official_source",
                lambda_grid=fitted.lambda_grid.tolist(),
                n_bootstrap_iterations=fitted.n_bootstrap_iterations,
                sample_fraction=fitted.sample_fraction,
                threshold=fitted.threshold,
                random_state=fitted.random_state,
                base_model=fitted.base_estimator.get_params(),
                stability_scores=fitted.stability_scores_.tolist(),
                convergence_warnings=warning_rows,
                convergence_warning_count=len(warning_rows),
                support_mask=np.asarray(mask, bool).tolist(),
                c_path_diagnostics=[
                    dict(
                        C=float(c),
                        mean_selected_encoded_columns=float(
                            fitted.stability_scores_[:, j].sum()
                        ),
                        stable_encoded_columns=int(
                            (fitted.stability_scores_[:, j] > 0.6).sum()
                        ),
                        stable_model_terms=sum(
                            (
                                any(
                                    (
                                        fitted.stability_scores_[
                                            X.columns.get_loc(col), j
                                        ]
                                        > 0.6
                                        for col in cols
                                    )
                                )
                                for cols in mapping.values()
                            )
                        ),
                    )
                    for j, c in enumerate(c_grid)
                ],
            )
        else:
            from boruta import BorutaPy
            from sklearn.ensemble import RandomForestClassifier

            forest = RandomForestClassifier(
                n_estimators=options["boruta"]["trees"],
                max_depth=options["boruta"]["max_depth"],
                class_weight="balanced",
                n_jobs=1,
                random_state=options["boruta"]["random_state"],
            )
            fitted = BorutaPy(
                forest,
                n_estimators=options["boruta"]["trees"],
                max_iter=options["boruta"]["max_iter"],
                perc=options["boruta"]["perc"],
                alpha=options["boruta"]["alpha"],
                two_step=options["boruta"]["two_step"],
                random_state=options["boruta"]["random_state"],
            ).fit(values, labels)
            mask = fitted.support_
            diagnostics = dict(
                support_mask=mask.tolist(),
                tentative_mask=fitted.support_weak_.tolist(),
                confirmed_only=True,
            )
        columns = X.columns[np.asarray(mask, bool)].tolist()
        return SelectionResult(
            method=method, selected_columns=columns,
            selected_groups=[g for g, members in mapping.items() if set(members) & set(columns)],
            elapsed_seconds=perf_counter() - started,
            stability_summary=diagnostics if method == "STABILITY_SELECTION" else None,
            boruta_summary=diagnostics if method == "BORUTA" else None,
        )
    loss = "logistic"
    cache = teacher_cache if teacher_cache is not None else XGBTeacherCache(options)
    searches_before, hits_before = (cache.searches, cache.hits)
    splits = inner_splits(values, labels, options["regularization"])
    ratios, inner, weight_rows, contexts = (grid(options["regularization"]), [], [], {})
    l1_ratio = options["regularization"]["l1_ratio"] if method == "ELASTIC_NET" else 1.0
    budget = options["regularization"]["max_iter"] if max_iter is None else max_iter
    gamma = (
        float(method.replace("GRASP_GAMMA", ""))
        if method.startswith("GRASP_GAMMA")
        else 1.0
    )
    singletons = [np.array([i]) for i in range(X.shape[1])]
    groups = (
        group_indices
        if method in (*GRASP_METHODS, "PLAIN_GROUP_LASSO", "ADAPTIVE_GROUP_LASSO")
        else singletons
    )
    started = perf_counter()

    def failed(error, stage, order=None, ratio=None):
        failure = RuntimeError(f"{method} {stage}: {error}")
        raise failure from error

    def context(rows, stage):
        matrix, target = (values[rows], labels[rows])
        weights, teacher_context = (np.ones(len(groups)), "")
        pilot_detail = None
        if method in GRASP_METHODS:
            item = cache.context(X.iloc[rows], y.iloc[rows], mapping, context=stage)
            scores = np.array(item["group_scores"])
            scaled = (
                (scores - scores.min()) / np.ptp(scores)
                if np.ptp(scores)
                else np.zeros_like(scores)
            )
            weights = softmax(-gamma * scaled)
            teacher_context = item["context"]
            contexts[stage] = item
            for name, score, scaled_score, weight in zip(
                mapping, scores, scaled, weights
            ):
                weight_rows.append(
                    dict(
                        stage=stage,
                        group=name,
                        raw_score=float(score),
                        scaled_score=float(scaled_score),
                        weight=float(weight),
                        shap_gamma=gamma,
                        teacher_context=teacher_context,
                    )
                )
        elif method == "ADAPTIVE_GROUP_LASSO":
            pilot_beta, _, pilot_detail = solve(
                matrix,
                target,
                singletons,
                np.ones(X.shape[1]),
                0.0,
                l2=1.0 / len(rows),
                max_iter=budget,
                tol=options["regularization"]["tol"],
            )
            pilot_detail["solver_max_iter"] = budget
            weights = np.array(
                [
                    1.0
                    / (
                        np.linalg.norm(pilot_beta[g])
                        + options["regularization"]["adaptive_epsilon"]
                    )
                    for g in groups
                ]
            )
            # Preserve the penalty scale by normalizing inverse ridge group norms.
            weights /= weights.mean()
        if method not in GRASP_METHODS:
            for i, (g, w) in enumerate(zip(groups, weights)):
                weight_rows.append(
                    dict(
                        stage=stage,
                        group=(
                            list(mapping)[i]
                            if len(groups) == len(mapping)
                            else str(X.columns[g[0]])
                        ),
                        weight=float(w),
                        pilot_diagnostics=json.dumps(pilot_detail),
                        teacher_context="",
                    )
                )
        initial_intercept = logit(target.mean())
        gradient = loss_gradient(
            np.zeros(X.shape[1]), initial_intercept, matrix, target, loss
        )[1]
        upper = float(
            max(
                (
                    np.linalg.norm(gradient[g]) / (w * l1_ratio)
                    for g, w in zip(groups, weights)
                )
            )
        )
        if not np.isfinite(upper):
            raise FloatingPointError("Nonfinite lambda_max")
        return (weights, upper, teacher_context)

    def fit(rows, weights, alpha, initial=None):
        matrix = values[rows].copy()
        beta, intercept, detail = solve(
            matrix,
            labels[rows],
            groups,
            weights,
            alpha,
            loss=loss,
            l1_ratio=l1_ratio,
            max_iter=budget,
            tol=options["regularization"]["tol"],
            initial=initial,
        )
        return (beta, intercept, detail)

    def support(beta):
        if groups is singletons:
            return np.flatnonzero(beta != 0)
        active = {
            int(i)
            for group in groups
            if np.linalg.norm(beta[group]) != 0
            for i in group
        }
        return np.array([i for i in range(X.shape[1]) if i in active], int)

    for fold, (train, valid) in enumerate(splits, 1):
        try:
            weights, upper, teacher_context = context(train, "inner_" + str(fold))
        except Exception as error:
            failed(error, "inner_" + str(fold))
        initial = None
        for order, ratio in enumerate(ratios, 1):
            try:
                beta, intercept, detail = fit(train, weights, ratio * upper, initial)
            except Exception as error:
                failed(error, "inner_" + str(fold), order, float(ratio))
            initial = (beta, intercept)
            validation = loss_gradient(
                beta, intercept, values[valid], labels[valid], loss
            )[0]
            if not np.isfinite(validation):
                raise FloatingPointError(
                    "Nonfinite validation loss; all folds must be retained"
                )
            inner.append(
                dict(
                    method=method,
                    inner_fold=fold,
                    candidate_order=order,
                    relative_lambda=float(ratio),
                    actual_lambda=float(ratio * upper),
                    lambda_max=upper,
                    validation_loss=float(validation),
                    selected_encoded_columns=json.dumps(
                        X.columns[support(beta)].tolist()
                    ),
                    teacher_context=teacher_context,
                    **detail,
                )
            )
    candidates = []
    for order, ratio in enumerate(ratios, 1):
        records = [r for r in inner if r["candidate_order"] == order]
        candidates.append(
            dict(
                method=method,
                candidate_order=order,
                relative_lambda=float(ratio),
                mean_validation_loss=float(
                    np.mean([r["validation_loss"] for r in records])
                ),
                valid_inner_folds=5,
            )
        )
    # Candidate order gives stronger penalties priority in exact loss ties.
    best = min(
        range(len(candidates)), key=lambda i: (candidates[i]["mean_validation_loss"], i)
    )
    for i, record in enumerate(candidates):
        record["selected"] = i == best
    for record in inner:
        record["selected"] = record["candidate_order"] == best + 1
    rows = np.arange(len(y))
    try:
        weights, upper, teacher_context = context(rows, "full_training")
        beta, intercept, detail = fit(rows, weights, ratios[best] * upper)
    except Exception as error:
        failed(error, "full_training", best + 1, float(ratios[best]))
    columns = X.columns[support(beta)].tolist()
    selected_groups = [
        name
        for name, members in mapping.items()
        if any((c in columns for c in members))
    ]
    summary = dict(
        method=method,
        selection_status="completed",
        candidate_order=best + 1,
        relative_lambda=float(ratios[best]),
        actual_lambda=float(ratios[best] * upper),
        lambda_max=upper,
        mean_validation_loss=candidates[best]["mean_validation_loss"],
        boundary_hit=best in (0, len(ratios) - 1),
        selected_encoded_columns=json.dumps(columns),
        refit_selected_groups=json.dumps(selected_groups),
        refit_n_columns=len(columns),
        refit_n_groups=len(selected_groups),
        refit_intercept=intercept,
        teacher_context=teacher_context,
        elapsed_seconds=perf_counter() - started,
        n_candidate_models=len(inner),
        candidate_budget_exhausted=sum(
            (r["solver_status"] == "budget_exhausted_best" for r in inner)
        ),
        candidate_budget_exhausted_fraction=float(
            np.mean([not r["converged"] for r in inner])
        ),
        empty_candidate_fraction=float(
            np.mean([not json.loads(r["selected_encoded_columns"]) for r in inner])
        ),
        teacher_searches_executed=cache.searches - searches_before,
        teacher_cache_hits=cache.hits - hits_before,
        **{"refit_" + k: v for k, v in detail.items()},
    )
    stage_names = [*(f"inner_{i}" for i in range(1, 6)), "full_training"]
    stage_weights = {name: {} for name in stage_names}
    for row in weight_rows:
        stage_weights[row["stage"]][row["group"]] = row["weight"]
    stage_upper = {f"inner_{i}": next(r["lambda_max"] for r in inner if r["inner_fold"] == i)
                   for i in range(1, 6)}
    stage_upper["full_training"] = upper
    regularization = RegularizationSummary(
        **{name: summary[name] for name in (
            "candidate_order", "relative_lambda", "lambda_max", "actual_lambda",
            "mean_validation_loss", "boundary_hit", "refit_intercept",
            "candidate_budget_exhausted", "candidate_budget_exhausted_fraction", "empty_candidate_fraction")},
        refit_state=SolverState(**detail), stage_lambda_max=stage_upper, stage_weights=stage_weights,
    )
    return SelectionResult(
        method, columns, selected_groups, summary["elapsed_seconds"], detail["solver_status"],
        float(not detail["converged"]), float(summary["boundary_hit"]), regularization,
        teacher_summary=contexts or None,
    )


def afs_k_candidates(p, values=None):
    if values is None:
        return list(range(5, min(300, p) + 1, 5)) or [p]
    if (
        len(values) != 3
        or any(
            (
                isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
                for k in values
            )
        )
        or len(set(values)) != 3
        or any((k < 1 or k > p for k in values))
    ):
        raise ValueError(
            "AFS requires three distinct integer candidates between 1 and p"
        )
    return sorted((int(k) for k in values))


def select_nonlambda(
    X, y, mapping, method, options, *, teacher_cache=None, afs_k_values=None
):
    started = perf_counter()
    cache = teacher_cache if teacher_cache is not None else XGBTeacherCache(options)
    contexts, candidates, inner = ({}, [], [])
    if method == "mySHAP":
        from xgboost import XGBClassifier, DMatrix

        item = cache.context(X, y, mapping, context="full_training")
        teacher = XGBClassifier(**item["teacher_params"]).fit(X, y)
        booster = teacher.get_booster()
        matrix = DMatrix(X)
        raw = booster.predict(matrix, pred_contribs=True, approx_contribs=False)
        scores = np.mean(np.abs(np.asarray(raw, float)[:, :-1]), axis=0)
        threshold = float(scores.mean())
        mask = scores >= threshold
        diagnostics = dict(
            column_importance=scores.tolist(),
            threshold=threshold,
            support_mask=mask.tolist(),
            teacher_params=item["teacher_params"],
            rule="column_mean_abs_raw_margin_shap_greater_equal_global_mean",
        )
        contexts = dict(full_training=item)
    else:
        ks = afs_k_candidates(X.shape[1], afs_k_values)
        splits = inner_splits(X, y, options["regularization"])
        split_records = [
            dict(train=t.tolist(), validation=v.tolist()) for t, v in splits
        ]
        rankings = []
        for fold, (train, valid) in enumerate(splits, 1):

            start = perf_counter()
            rank = afs_rank_training(X.iloc[train], y.iloc[train])
            scores = afs_evaluate_k(X.iloc[train], y.iloc[train], X.iloc[valid], y.iloc[valid], rank["ranking"], ks)
            rank = dict(**rank, scores=scores, elapsed_seconds=perf_counter() - start)
            rankings.append(rank)
            inner.extend((dict(inner_fold=fold, **row) for row in rank["scores"]))
        candidates, best_k = afs_choose_k(inner, ks)
        refit = afs_rank_training(X, y)
        chosen = set(refit["ranking"][:best_k])
        mask = np.array([i in chosen for i in range(X.shape[1])])
        diagnostics = dict(
            splits=split_records,
            inner_rankings=rankings,
            refit=refit,
            best_k=best_k,
            tied_best_ks=[
                r["k"]
                for r in candidates
                if r["mean_validation_accuracy"]
                == max((c["mean_validation_accuracy"] for c in candidates))
            ],
            support_mask=mask.tolist(),
            training_parameters=vars(afs_training_parameters(len(X), X.shape[1])),
        )
    columns = X.columns[mask].tolist()
    return SelectionResult(
        method, columns,
        [g for g, members in mapping.items() if set(members) & set(columns)],
        perf_counter() - started, teacher_summary=contexts or None,
        shap_summary=diagnostics if method == "mySHAP" else None,
        afs_summary=dict(best_k=best_k, k_scores=inner, candidates=candidates,
                         ranking=refit["ranking"], support_mask=mask.tolist()) if method == "AFS" else None,
    )


def afs_choose_k(inner, ks):
    if len(inner) != 5 * len(ks) or any(
        (r["k"] not in ks or not 0 <= r["validation_accuracy"] <= 1 for r in inner)
    ):
        raise ValueError(
            "AFS candidate scores contain invalid K values, duplicate records, or missing folds"
        )
    records = []
    for k in ks:
        rows = [r for r in inner if r["k"] == k]
        if (
            sorted((r["inner_fold"] for r in rows)) != [1, 2, 3, 4, 5]
            or not np.isfinite([r["validation_accuracy"] for r in rows]).all()
        ):
            raise ValueError(
                "Each AFS candidate requires five finite validation scores"
            )
        records.append(
            dict(
                k=k,
                mean_validation_accuracy=float(
                    np.mean([r["validation_accuracy"] for r in rows])
                ),
                valid_inner_folds=5,
            )
        )
    best = min(records, key=lambda r: (-r["mean_validation_accuracy"], r["k"]))["k"]
    for r in records:
        r["selected"] = r["k"] == best
    return (records, best)


@dataclass
class SelectionResult:
    method: str
    selected_columns: List[str]
    selected_groups: List[str]
    elapsed_seconds: float
    solver_status: str = "not_applicable"
    budget_exhausted: Optional[float] = None
    lambda_boundary: Optional[float] = None
    regularization: Optional[RegularizationSummary] = None
    teacher_summary: Optional[Dict[str, Any]] = None
    stability_summary: Optional[Dict[str, Any]] = None
    boruta_summary: Optional[Dict[str, Any]] = None
    shap_summary: Optional[Dict[str, Any]] = None
    afs_summary: Optional[Dict[str, Any]] = None


def select_features(X, y, mapping, method, options, *, teacher_cache=None):
    """Fit one selector and expose its scientific diagnostics in a typed result."""
    if options["afs"]["seed"] != 48 or options["afs"]["train_step"] != 3000:
        raise ValueError("The AFS benchmark requires seed 48 and 3000 training updates")
    cache = teacher_cache if teacher_cache is not None else XGBTeacherCache(options)
    if cache.options != options:
        raise ValueError("Teacher cache and selector configurations differ")
    stability = options["stability_selection"]
    result = _select_native(
        X,
        y,
        mapping,
        method,
        options,
        teacher_cache=cache,
        afs_k_values=options["afs"]["k_values"] if method == "AFS" else None,
        stability_c_grid=(
            np.logspace(
                stability["c_log10_min"], stability["c_log10_max"], stability["n_grid"]
            )
            if method == "STABILITY_SELECTION"
            else None
        ),
    )
    return result
