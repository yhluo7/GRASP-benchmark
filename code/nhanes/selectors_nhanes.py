

import json
from pathlib import Path
import sys
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
from scipy.special import logit, softmax
CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from solver import SOLVER_MAX_ITER, grid, inner_splits, solve, loss_gradient, cox_loss_gradient
from feature_selection import _selection_data, official_stability_class, stability_c_candidates, afs_k_candidates, afs_choose_k
GRASP_METHODS = ('GRASP', 'GRASP_GAMMA2', 'GRASP_GAMMA3', 'GRASP_GAMMA4', 'GRASP_GAMMA5', 'GRASP_GAMMA10')
TUNED_METHODS = (*GRASP_METHODS,
    'LASSO_LOGISTIC',
    'LASSOCOX',
    'PLAIN_GROUP_LASSO',
    'ADAPTIVE_GROUP_LASSO',
    'ELASTIC_NET')
METHODS = (*TUNED_METHODS, 'STABILITY_SELECTION', 'BORUTA', 'mySHAP', 'AFS')


class TeacherCache:

    def __init__(self):
        self.memory = {}
        self.hits = 0
        self.searches = 0

    @staticmethod
    def key(X, y, mapping):
        return (X.shape,
            tuple(X.columns),
            np.ascontiguousarray(X.to_numpy(dtype=np.float64)).tobytes(),
            np.ascontiguousarray(y.to_numpy()).tobytes(),
            tuple(((group, tuple(cols)) for group, cols in mapping.items())))

    def context(self, X, y, mapping):
        key = self.key(X, y, mapping)
        if key in self.memory:
            self.hits += 1
            return self.memory[key]
        import optuna
        from xgboost import XGBClassifier, DMatrix
        from sklearn.metrics import roc_auc_score
        from xgb_search_space import suggest_xgb_params
        splits = inner_splits(X, y)
        started = perf_counter()

        def objective(trial):
            params = dict(suggest_xgb_params(trial), n_jobs=1)
            scores = []
            for train, valid in splits:
                model = XGBClassifier(**params).fit(X.iloc[train], y.iloc[train])
                scores.append(float(roc_auc_score(y.iloc[valid], model.predict_proba(X.iloc[valid])[:, 1])))

            return float(np.mean(scores))
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
        self.searches += 1
        study.optimize(objective, n_trials=20, n_jobs=1)
        best = min(study.trials, key=lambda trial: (-trial.value, trial.number))
        params = dict(best.params, random_state=42, n_jobs=1)
        teacher = XGBClassifier(**params).fit(X, y)
        booster = teacher.get_booster()
        matrix = DMatrix(X)
        raw = booster.predict(matrix, pred_contribs=True, approx_contribs=False)

        if raw.shape != (len(X), X.shape[1] + 1) or not np.isfinite(raw).all():
            raise ValueError('Teacher SHAP contributions must be finite and match the training matrix')
        columns = np.mean(np.abs(np.asarray(raw, float)[:, :-1]), axis=0)
        scores = [float(columns[[X.columns.get_loc(c) for c in members]].mean()) for members in mapping.values()]


        item = dict(n_train=len(X),
            n_events=int(y.sum()),


            best_trial=best.number,
            best_auc=float(best.value),
            teacher_params=params,
            group_scores=scores,



            elapsed_seconds=perf_counter() - started)
        self.memory[key] = item
        return item

def select(X,
    y,
    mapping,
    method,
    *,
    time=None,
    teacher_cache=None,
    max_iter=None,
    afs_k_values=None,
    stability_c_grid=None):
    if method not in METHODS:
        raise ValueError('Unknown NHANES selection method: ' + str(method))
    from feature_selection import _selection_data
    values, labels, group_indices = _selection_data(X, y, mapping)
    if isinstance(y, pd.Series) and (not y.index.equals(X.index)):
        raise ValueError('Training matrix and outcome row order do not match')
    y = pd.Series(labels, index=X.index)

    if method != 'LASSOCOX':
        time = None
    if method in ('AFS', 'mySHAP'):
        return select_nonlambda(X, y, mapping, method, teacher_cache=teacher_cache, afs_k_values=afs_k_values)
    if method in ('STABILITY_SELECTION', 'BORUTA'):
        started = perf_counter()
        if method == 'STABILITY_SELECTION':
            from sklearn.linear_model import LogisticRegression
            from sklearn.exceptions import ConvergenceWarning
            c_grid = stability_c_candidates(stability_c_grid)
            StabilitySelection = official_stability_class()
            state = np.random.get_state()
            try:
                np.random.seed(42)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', ConvergenceWarning)
                    fitted = StabilitySelection(base_estimator=LogisticRegression(penalty='l1', solver='liblinear', max_iter=100),
                        lambda_name='C',
                        lambda_grid=c_grid).fit(values,
                        labels)
                mask = fitted.get_support()
            finally:
                np.random.set_state(state)
            warning_rows = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            if not np.isfinite(fitted.stability_scores_).all():
                raise FloatingPointError('Official Stability Selection returned non-finite frequencies')


            diagnostics = dict(
                lambda_grid=fitted.lambda_grid.tolist(),
                n_bootstrap_iterations=fitted.n_bootstrap_iterations,
                sample_fraction=fitted.sample_fraction,
                threshold=fitted.threshold,
                random_state=fitted.random_state,
                base_model=fitted.base_estimator.get_params(),
                stability_scores=fitted.stability_scores_.tolist(),
                convergence_warnings=warning_rows)
        else:
            from boruta import BorutaPy
            from sklearn.ensemble import RandomForestClassifier
            forest = RandomForestClassifier(n_estimators=200,
                max_depth=5,
                class_weight='balanced',
                n_jobs=1,
                random_state=42)
            fitted = BorutaPy(forest,
                n_estimators=200,
                max_iter=50,
                perc=100,
                alpha=0.05,
                two_step=True,
                random_state=42).fit(values,
                labels)
            mask = fitted.support_
            diagnostics = dict(tentative_mask=fitted.support_weak_.tolist(),
                confirmed_only=True)
        columns = X.columns[np.asarray(mask, bool)].tolist()
        result = pd.DataFrame({'Selected Groups': pd.Series(columns, dtype=object)})
        result.attrs.update(selection_params=dict(method=method, selection_status='completed', selected_encoded_columns=json.dumps(columns), elapsed_seconds=perf_counter() - started),
            tuning_metadata=dict(method=method,
                status='completed'),
            official_diagnostics=diagnostics,
            tuning_candidates=[],
            tuning_inner_candidates=[],
            group_weights=[])
        return result
    loss = 'cox' if method == 'LASSOCOX' else 'logistic'
    if loss == 'cox':
        if isinstance(time, pd.Series) and (not time.index.equals(X.index)):
            raise ValueError('Cox time indices do not align')
        time = np.array(time, dtype=float, copy=True)
        if time.shape != labels.shape or not np.isfinite(time).all() or np.any(time < 0):
            raise ValueError('Cox times must be aligned, finite and nonnegative')
    cache = teacher_cache if teacher_cache is not None else TeacherCache()
    searches_before, hits_before = (cache.searches, cache.hits)
    splits = inner_splits(values, labels)
    ratios, inner, weight_rows, contexts = (grid(), [], [], {})
    l1_ratio = 0.5 if method == 'ELASTIC_NET' else 1.0
    budget = SOLVER_MAX_ITER if max_iter is None else max_iter
    gamma = float(method.replace('GRASP_GAMMA', '')) if method.startswith('GRASP_GAMMA') else 1.0
    singletons = [np.array([i]) for i in range(X.shape[1])]
    groups = group_indices if method in (*GRASP_METHODS,
        'PLAIN_GROUP_LASSO',
        'ADAPTIVE_GROUP_LASSO') else singletons
    started = perf_counter()

    def failed(error, stage, order=None, ratio=None):
        record = dict(method=method,
            stage=stage,
            candidate_order=order,
            relative_lambda=ratio,
            solver_status='numerical_failure',
            reason=f'{type(error).__name__}: {error}')
        payload = pd.DataFrame({'Selected Groups': pd.Series(dtype=object)})
        payload.attrs.update(selection_params=dict(selection_status='failed', **record),
            tuning_metadata=dict(method=method,


                status='failed'),
            tuning_candidates=[],
            tuning_inner_candidates=inner + [record],
            group_weights=weight_rows,
            teacher_contexts=contexts)
        failure = RuntimeError(f'{method} {stage}: {error}')
        failure.selection_result = payload
        raise failure from error

    def context(rows, stage):
        matrix, target = (values[rows], labels[rows])

        weights = np.ones(len(groups))
        pilot_detail = None
        if method in GRASP_METHODS:
            item = cache.context(X.iloc[rows], y.iloc[rows], mapping)
            scores = np.array(item['group_scores'])
            scaled = (scores - scores.min()) / np.ptp(scores) if np.ptp(scores) else np.zeros_like(scores)
            weights = softmax(-gamma * scaled)

            contexts[stage] = {key: value for key, value in item.items() if key != 'group_scores'}
            for name, score, scaled_score, weight in zip(mapping, scores, scaled, weights):
                weight_rows.append(dict(stage=stage,
                    group=name,
                    raw_score=float(score),
                    scaled_score=float(scaled_score),
                    weight=float(weight),


                    shap_gamma=gamma))
        elif method == 'ADAPTIVE_GROUP_LASSO':
            pilot_beta, _, pilot_detail = solve(matrix,
                target,
                singletons,
                np.ones(X.shape[1]),
                0.0,
                l2=1.0 / len(rows),
                max_iter=budget,
                tol=1e-06)
            pilot_detail['solver_max_iter'] = budget
            weights = np.array([1.0 / (np.linalg.norm(pilot_beta[g]) + 0.001) for g in groups])
            weights /= weights.mean()
        if method not in GRASP_METHODS:
            for i, (g, w) in enumerate(zip(groups, weights)):
                weight_rows.append(dict(stage=stage,
                    group=list(mapping)[i] if len(groups) == len(mapping) else str(X.columns[g[0]]),
                    weight=float(w),


                    pilot_diagnostics=json.dumps(pilot_detail)))
        initial_intercept = logit(target.mean()) if loss == 'logistic' else 0.0
        gradient = loss_gradient(np.zeros(X.shape[1]),
            initial_intercept,
            matrix,
            target,
            loss,
            None if time is None else time[rows])[1]
        if loss == 'cox':
            gradient[np.ptp(matrix, axis=0) == 0] = 0.0
        upper = float(max((np.linalg.norm(gradient[g]) / (w * l1_ratio) for g, w in zip(groups, weights))))
        if not np.isfinite(upper):
            raise FloatingPointError('lambda_max is non-finite')

        return (weights, upper)

    def fit(rows, weights, alpha, initial=None):
        matrix = values[rows].copy()
        constant = np.ptp(matrix, axis=0) == 0 if loss == 'cox' else np.zeros(X.shape[1], bool)
        matrix[:, constant] = 0.0
        if initial is not None:
            initial = (initial[0].copy(), initial[1])
            initial[0][constant] = 0.0
        beta, intercept, detail = solve(matrix,
            labels[rows],
            groups,
            weights,
            alpha,
            loss=loss,
            time=None if time is None else time[rows],
            l1_ratio=l1_ratio,
            max_iter=budget,
            initial=initial)
        beta[constant] = 0.0
        detail['constant_columns'] = json.dumps(X.columns[constant].tolist())
        return (beta, intercept, detail)

    def support(beta):
        if groups is singletons:
            return np.flatnonzero(beta != 0)
        active = {int(i) for group in groups if np.linalg.norm(beta[group]) != 0 for i in group}
        return np.array([i for i in range(X.shape[1]) if i in active], int)
    for fold, (train, valid) in enumerate(splits, 1):
        try:

            weights, upper = context(train, 'inner_' + str(fold))
        except Exception as error:
            failed(error, 'inner_' + str(fold))
        initial = None
        for order, ratio in enumerate(ratios, 1):
            try:
                beta, intercept, detail = fit(train, weights, ratio * upper, initial)
            except Exception as error:
                failed(error, 'inner_' + str(fold), order, float(ratio))
            initial = (beta, intercept)
            if loss == 'cox':

                def deviance(rows):
                    _, deaths = np.unique(time[rows][labels[rows].astype(bool)], return_counts=True)
                    saturated = -float(np.sum(deaths * np.log(deaths)))
                    return 2.0 * (saturated + len(rows) * cox_loss_gradient(beta,
                        values[rows],
                        labels[rows],
                        time[rows])[0])
                validation = (deviance(np.arange(len(y))) - deviance(train)) / len(valid)
            else:
                validation = loss_gradient(beta, intercept, values[valid], labels[valid], loss)[0]
            if not np.isfinite(validation):
                raise FloatingPointError('Candidate validation loss is non-finite; tuning cannot continue by discarding folds')
            inner.append(dict(method=method,
                inner_fold=fold,
                candidate_order=order,
                relative_lambda=float(ratio),
                actual_lambda=float(ratio * upper),
                lambda_max=upper,
                validation_loss=float(validation),
                selected_encoded_columns=json.dumps(X.columns[support(beta)].tolist()),

                **detail))
    candidates = []
    for order, ratio in enumerate(ratios, 1):
        records = [r for r in inner if r['candidate_order'] == order]
        candidates.append(dict(method=method,
            candidate_order=order,
            relative_lambda=float(ratio),
            mean_validation_loss=float(np.mean([r['validation_loss'] for r in records])),
            valid_inner_folds=5))
    best = min(range(len(candidates)), key=lambda i: (candidates[i]['mean_validation_loss'], i))
    for i, record in enumerate(candidates):
        record['selected'] = i == best
    for record in inner:
        record['selected'] = record['candidate_order'] == best + 1
    rows = np.arange(len(y))
    try:

        weights, upper = context(rows, 'outer_train')
        beta, intercept, detail = fit(rows, weights, ratios[best] * upper)
    except Exception as error:
        failed(error, 'outer_train', best + 1, float(ratios[best]))
    columns = X.columns[support(beta)].tolist()
    selected_groups = [name for name, members in mapping.items() if any((c in columns for c in members))]
    summary = dict(method=method,
        selection_status='completed',
        candidate_order=best + 1,
        relative_lambda=float(ratios[best]),
        actual_lambda=float(ratios[best] * upper),
        lambda_max=upper,
        mean_validation_loss=candidates[best]['mean_validation_loss'],
        boundary_hit=best in (0, 99),
        selected_encoded_columns=json.dumps(columns),
        refit_selected_groups=json.dumps(selected_groups),
        refit_n_columns=len(columns),
        refit_n_groups=len(selected_groups),
        refit_intercept=intercept,

        elapsed_seconds=perf_counter() - started,
        n_candidate_models=len(inner),
        candidate_budget_exhausted=sum((r['solver_status'] == 'budget_exhausted_best' for r in inner)),
        candidate_budget_exhausted_fraction=float(np.mean([not r['converged'] for r in inner])),
        empty_candidate_fraction=float(np.mean([not json.loads(r['selected_encoded_columns']) for r in inner])),
        teacher_searches_executed=cache.searches - searches_before,
        teacher_cache_hits=cache.hits - hits_before,
        **{'refit_' + k: v for k, v in detail.items()})
    metadata = dict(method=method,
        status='completed',
        loss=loss,
        penalty='group_l21' if groups is group_indices else 'elasticnet' if l1_ratio == 0.5 else 'l1',
        l1_ratio=l1_ratio,
        fit_intercept=loss != 'cox',
        intercept_penalized=False,
        inner_folds=5,
        selection_rule='minimum_equal_fold_mean_loss_stronger_exact_tie',
        solver_max_iter=budget,
        solver_tolerance=1e-06,
        nonconvergence_policy='best_objective_within_fixed_budget',

        shap_gamma=gamma if method in GRASP_METHODS else None,


        cox_standardization=False)
    result = pd.DataFrame({'Selected Groups': pd.Series(columns, dtype=object)})
    result.attrs.update(selection_params=summary,
        tuning_metadata=metadata,
        tuning_candidates=candidates,
        tuning_inner_candidates=inner,
        group_weights=weight_rows,
        teacher_contexts=contexts)
    return result

def select_nonlambda(X, y, mapping, method, *, teacher_cache=None, afs_k_values=None):
    import importlib.metadata
    started = perf_counter()
    cache = teacher_cache if teacher_cache is not None else TeacherCache()
    metadata = dict(method=method,


        status='completed')
    contexts, candidates, inner = ({}, [], [])
    if method == 'mySHAP':
        from xgboost import XGBClassifier, DMatrix
        item = cache.context(X, y, mapping)
        teacher = XGBClassifier(**item['teacher_params']).fit(X, y)
        booster = teacher.get_booster()
        matrix = DMatrix(X)
        raw = booster.predict(matrix, pred_contribs=True, approx_contribs=False)

        if raw.shape != (len(X), X.shape[1] + 1) or not np.isfinite(raw).all():
            raise ValueError('Teacher SHAP contributions must be finite and match the training matrix')
        scores = np.mean(np.abs(np.asarray(raw, float)[:, :-1]), axis=0)
        threshold = float(scores.mean())
        mask = scores >= threshold
        diagnostics = dict(column_importance=scores.tolist(),
            threshold=threshold,

            rule='column_mean_abs_raw_margin_shap_greater_equal_global_mean')
        contexts = dict(outer_train=item)
    else:
        from feature_selection import afs_rank_training, afs_evaluate_k, afs_training_parameters
        ks = afs_k_candidates(X.shape[1], afs_k_values)
        splits = inner_splits(X, y)
        split_records = [dict(train=t.tolist(), validation=v.tolist()) for t, v in splits]


        metadata.update(inner_folds=5,
            tensorflow=importlib.metadata.version('tensorflow'),
            keras=importlib.metadata.version('keras'),
            selection_rule='maximum_equal_fold_mean_accuracy_smaller_k_exact_tie')
        rankings = []
        for fold, (train, valid) in enumerate(splits, 1):

            def compute():
                start = perf_counter()
                rank = afs_rank_training(X.iloc[train], y.iloc[train])
                scores = afs_evaluate_k(X.iloc[train],
                    y.iloc[train],
                    X.iloc[valid],
                    y.iloc[valid],
                    rank['ranking'],
                    ks)
                return dict(**rank,
                    scores=scores,


                    elapsed_seconds=perf_counter() - start)
            rank = compute()
            rankings.append(rank)
            inner.extend((dict(inner_fold=fold, **row) for row in rank['scores']))
        candidates, best_k = afs_choose_k(inner, ks)
        refit = afs_rank_training(X, y)
        chosen = set(refit['ranking'][:best_k])
        mask = np.array([i in chosen for i in range(X.shape[1])])
        diagnostics = dict(splits=split_records,
            inner_rankings=[{key: value for key, value in rank.items() if key != 'scores'} for rank in rankings],
            refit=refit,
            best_k=best_k,
            tied_best_ks=[r['k'] for r in candidates if r['mean_validation_accuracy'] == max((c['mean_validation_accuracy'] for c in candidates))],
            training_parameters=vars(afs_training_parameters(len(X), X.shape[1])))
    columns = X.columns[mask].tolist()
    result = pd.DataFrame({'Selected Groups': pd.Series(columns, dtype=object)})
    result.attrs.update(selection_params=dict(method=method, selection_status='completed', selected_encoded_columns=json.dumps(columns), elapsed_seconds=perf_counter() - started, **{'best_k': best_k} if method == 'AFS' else {}),
        tuning_metadata=metadata,
        official_diagnostics=diagnostics,
        teacher_contexts=contexts,
        tuning_candidates=candidates,
        tuning_inner_candidates=inner,
        group_weights=[])
    return result
