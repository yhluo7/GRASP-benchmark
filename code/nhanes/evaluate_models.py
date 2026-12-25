
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, matthews_corrcoef
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv
from sksurv.linear_model import CoxPHSurvivalAnalysis








































def fit_readout(model, X, y, survival=False, retain_convergence=False):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from scipy.linalg import LinAlgWarning
    if X.shape[1] == 0:
        return 'empty_selection'
    if survival:
        values = X.to_numpy(dtype=float)
        if np.linalg.matrix_rank(values - values.mean(axis=0)) < X.shape[1]:
            return 'rank_deficient'
    elif len(np.unique(y)) < 2:
        return 'training_labels_have_one_class'
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', LinAlgWarning)
            if retain_convergence:
                warnings.simplefilter('always', ConvergenceWarning)
                with warnings.catch_warnings(record=True) as caught:
                    model.fit(X, y)
                model.evaluation_warning_ = '; '.join((str(w.message) for w in caught if issubclass(w.category,
                    ConvergenceWarning)))
            else:
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(X, y)
    except (ConvergenceWarning, LinAlgWarning, np.linalg.LinAlgError) as error:
        return f'{type(error).__name__}: {error}'
    except ValueError as error:
        if survival and str(error) == 'search direction contains NaN or infinite values':
            return f'ValueError: {error}'
        raise
    if hasattr(model, 'coef_') and (not np.isfinite(model.coef_).all()):
        return 'nonfinite_coefficients'
    return ''

def _classification_models():
    return {'LogisticRegression': lambda: LogisticRegression(random_state=42)}

def _classification_metrics(y, probability, prediction, prefix):
    probability = np.asarray(probability)
    if probability.shape != (len(y),
        ) or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError('Invalid predicted probability length, finite values or range')
    return {f'{prefix}_auc': roc_auc_score(y, probability) if len(np.unique(y)) == 2 else np.nan,
        f'{prefix}_brier': brier_score_loss(y, probability),
        f'{prefix}_mcc': matthews_corrcoef(y, prediction)}

def eval_surv_metrics(model, X_eval, time_eval, y_eval, time_train, y_train, eval_label='test', tolerant=False):
    risk = model.predict(X_eval)
    c_index = concordance_index_censored(y_eval.astype(bool), time_eval, risk)[0]
    tgt_by_eval = float(np.max(time_eval)) - 1e-06
    target_time_raw = min(60.0, tgt_by_eval)
    y_train_bool = y_train.astype(bool)
    cens_mask_train = ~y_train_bool
    if np.any(cens_mask_train):
        max_censor_time_train = float(np.max(time_train[cens_mask_train]))
    else:
        max_censor_time_train = float(np.max(time_train))
    target_time = min(target_time_raw, max_censor_time_train - 1e-06)
    auc_5yr = np.nan
    try:
        if target_time > float(np.min(time_eval)):
            auc_td, _ = cumulative_dynamic_auc(Surv.from_arrays(event=y_train_bool, time=time_train),
                Surv.from_arrays(event=y_eval.astype(bool) & (time_eval <= target_time), time=time_eval),
                risk,
                times=np.array([target_time]))
            auc_5yr = float(auc_td[0])
    except ValueError:
        auc_5yr = np.nan
    t_min_eval = float(np.min(time_eval))
    t_max_eval = float(np.max(time_eval))
    t_max_safe = min(t_max_eval - 0.001, max_censor_time_train - 0.001)
    baseline_surv = model.baseline_survival_
    t_max_baseline = float(baseline_surv.x[-1]) if hasattr(baseline_surv, 'x') else t_max_safe
    t_max_safe = min(t_max_safe, t_max_baseline - 0.001)
    time_grid = np.linspace(t_min_eval + 0.001, t_max_safe, 20)
    brier_reason = ''
    try:
        if t_max_safe <= t_min_eval + 0.001:
            raise ValueError('empty followup interval for IPCW Brier')
        S0_vals = np.asarray(model.baseline_survival_(time_grid))
        ph = np.exp(risk).reshape(-1, 1)
        estimate_surv = np.power(S0_vals.reshape(1, -1), ph)
        brier = float(integrated_brier_score(Surv.from_arrays(event=y_train_bool, time=time_train),
            Surv.from_arrays(event=y_eval.astype(bool), time=time_eval),
            estimate_surv,
            time_grid))
    except ValueError as error:
        if not tolerant or not any((term in str(error).lower() for term in ('time',
            'censor',
            'sample',
            'interval'))):
            raise
        brier = np.nan
        brier_reason = f'{type(error).__name__}: {error}'
    result = {f'{eval_label}_cindex': c_index, f'{eval_label}_auc_5yr': auc_5yr, f'{eval_label}_ipcwbrier': brier}
    if tolerant:
        result[f'{eval_label}_brier_reason'] = brier_reason
    return result



















def validate_data(X, Xt, y, yt, time, test_time, ids, test_ids):
    if list(X.columns) != list(Xt.columns) or not X.columns.is_unique:
        raise ValueError('Encoded column order does not match')
    for matrix, labels, times, people in [(X, y, time, ids), (Xt, yt, test_time, test_ids)]:
        if len(matrix) != len(labels) or len(matrix) != len(times) or len(matrix) != len(people):
            raise ValueError('Input row counts do not match')
        if not np.isfinite(matrix.to_numpy(float)).all() or not np.isin(labels,
            [0, 1]).all() or (not np.isfinite(times).all()) or (times < 0).any():
            raise ValueError('Invalid feature matrices, outcomes or follow-up times')
        if people.isna().any() or people.duplicated().any():
            raise ValueError('Participant IDs are missing or duplicated')
    if set(ids) & set(test_ids):
        raise ValueError('Development and test participant IDs overlap')






