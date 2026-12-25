
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import warnings
from threadpoolctl import threadpool_limits
from feature_method_config import ROOT, load_config
import evaluate_models as evaluator
import compare_methods as stats
METRICS = {'LogisticRegression': ['auc', 'brier', 'mcc'], 'Cox': ['cindex', 'auc_5yr', 'ipcwbrier']}

def patient_matrix(deleted):
    values = np.asarray(deleted, dtype=float)
    if values.ndim != 2 or values.shape[0] != 1 or values.shape[1] < 2:
        raise ValueError('Single-model jackknife arrays must have shape (1, n_patients)')
    return values

def interval(estimate, deleted):
    estimate, se, lower, upper, reason = stats.jackknife_interval([estimate], patient_matrix(deleted))
    status = 'ok' if np.isfinite([estimate, se, lower, upper]).all() else 'interval_unavailable'
    if not np.isfinite(estimate):
        status, reason = ('not_estimable', 'undefined_point_estimate')
    return dict(estimate=estimate, se_jackknife=se, lower=lower, upper=upper, status=status, reason=reason)

def paired(a, b, leave_a, leave_b):
    delta, se, p, reason = stats.jackknife_difference([a], [b], patient_matrix(leave_a), patient_matrix(leave_b))
    lower, upper = (delta - 1.96 * se, delta + 1.96 * se)
    ok = np.isfinite([delta, se, lower, upper, p]).all()
    return dict(difference=delta,
        se_jackknife=se,
        lower=lower,
        upper=upper,
        p_raw=p,
        status='ok' if ok else 'not_estimable',
        reason=reason)

def fit_readout(model, X, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        error = ''
        try:
            model.fit(X, y)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            error = f'{type(exc).__name__}: {exc}'
    messages = [dict(category=w.category.__name__, message=str(w.message)) for w in caught]
    return dict(status='failed' if error else 'warning' if messages else 'ok',
        reason=error,
        warnings=messages,
        parameters=model.get_params())

def survival_entry(model, Xt, tt, tm, y):
    censored = ~y.astype(bool)
    max_censor = float(np.max(tt[censored])) if censored.any() else float(np.max(tt))
    target = min(60.0, float(np.max(tm)) - 1e-06, max_censor - 1e-06)
    end = min(float(np.max(tm)) - 0.001, max_censor - 0.001, float(model.baseline_survival_.x[-1]) - 0.001)
    grid = np.linspace(float(np.min(tm)) + 0.001, end, 20)
    baseline = np.asarray(model.baseline_survival_(grid))
    risk = model.predict(Xt)
    return (dict(risk=risk, time_grid=grid, survival_probability=baseline[None, :] ** np.exp(risk[:, None])),
        target,
        baseline)

def evaluate_fixed(y, time, entry, row, train, readout):
    metrics = METRICS[readout]
    n = len(y)
    actual = {m: np.nan for m in metrics}
    deleted = {m: np.full(n, np.nan) for m in metrics}
    failures = {m: {} for m in metrics}
    full = np.ones(n, dtype=bool)
    if readout == 'LogisticRegression':
        original = evaluator._classification_metrics(y, entry['probability'], entry['prediction'], 'test')

        actual.update({m: original['test_' + m] for m in metrics})
        with np.errstate(invalid='ignore'):
            fast = stats.fast_classification_deleted(y, entry)
        pred = entry['prediction']
        counts = [(mask.sum(dtype=np.int64) - mask.astype(np.int64)).astype(float) for mask in ((y == 1) & (pred == 1),
            (y == 0) & (pred == 0),
            (y == 0) & (pred == 1),
            (y == 1) & (pred == 0))]
        a, b, c, d = counts
        denominator = np.sqrt((a + c) * (a + d) * (b + c) * (b + d))
        fast['mcc'] = np.divide(a * b - c * d, denominator, out=np.zeros(n), where=denominator != 0)
        deleted.update({m: v for m, v in fast.items() if m in metrics})
    else:

        actual.update({m: row['test_' + m] for m in metrics})
        if np.isfinite(actual['ipcwbrier']):



            deleted['ipcwbrier'] = stats.deleted_ibs(y, time, entry, train)
            for i in np.flatnonzero(~np.isfinite(deleted['ipcwbrier'])):
                failures['ipcwbrier'][str(i)] = 'fixed_grid_outside_remaining_followup'



    rank_metrics = ['auc'] if readout == 'LogisticRegression' else ['cindex', 'auc_5yr']
    for i in range(n):
        mask = full.copy()
        mask[i] = False
        for m in rank_metrics:
            if not np.isfinite(actual[m]):
                continue
            try:
                if readout == 'LogisticRegression':
                    value = stats.roc_auc_score(y[mask], entry['probability'][mask])
                else:
                    single = {key: value if key == 'test_' + m or key == 'test_auc_time' else np.nan for key,
                        value in row.items()}
                    value = stats.metric_values(y, time, entry, single, train, mask, True)[m]
                deleted[m][i] = value
                if not np.isfinite(value):
                    failures[m][str(i)] = 'nonfinite_deleted_metric'
            except (ValueError, ArithmeticError) as exc:
                failures[m][str(i)] = f'{type(exc).__name__}: {exc}'
    return (actual, deleted, failures)

def feature_sets(source, clinical):
    from run_selection import mapping_for
    encoded = source['Input_Set'].tolist()
    final = [clinical['variables'][name]['nhanes_encoded'] for name in clinical['predictors']]
    if len(set(encoded)) != 23 or len(mapping_for(encoded)) != 18 or len(set(final)) != 10:
        raise ValueError('Expected GRASP-18 (23 encoded columns) and the final ten predictors')
    if not set(final) <= set(encoded):
        raise ValueError('Final clinical predictors are not contained in the GRASP intersection')
    return {'GRASP-18': encoded, 'FINAL-10': final}

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)
    parser.add_argument('--clinical-config', type=Path, default=ROOT / 'configs/clinical_model_config.json')

    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    config = load_config(args.config)

    output = config['output_dir'] / 'predictor_sets'
    if output.exists():
        raise FileExistsError('Choose an unused predictor-set output directory: ' + str(output))
    folder = config['data_dir']
    X, Xt = [pd.read_csv(folder / name) for name in ('X_train_processed5.csv', 'X_val_processed5.csv')]
    y, yt, time, test_time, ids, test_ids = [pd.read_csv(folder / name).iloc[:,
        0] for name in ('y_train5.csv',
        'y_test5.csv',
        'time_train5.csv',
        'time_test5.csv',
        'SEQN_train5.csv',
        'SEQN_test5.csv')]
    evaluator.validate_data(X, Xt, y, yt, time, test_time, ids, test_ids)
    clinical = json.loads(args.clinical_config.read_text(encoding='utf-8'))
    selected = pd.read_csv(config['output_dir'] / 'final_fea_GRASP_GAMMA2_5_years.csv')
    sets = feature_sets(selected, clinical)
    if not set(sets['GRASP-18']) <= set(X.columns):
        raise ValueError('Selected columns are missing from the prepared matrices')
    if args.check_only:
        print(f'Predictor-set inputs checked: {len(y)} development and {len(yt)} test participants')
        return
    y, yt, time, test_time = (v.to_numpy() for v in (y, yt, time, test_time))
    train = evaluator.Surv.from_arrays(y.astype(bool), time + 1e-06)
    units, rows, fits = ({}, [], {})
    with threadpool_limits(limits=1):
        for name, columns in sets.items():
            fits[name] = {}
            for readout, metrics in METRICS.items():
                model = evaluator._classification_models()[readout]() if readout == 'LogisticRegression' else evaluator.CoxPHSurvivalAnalysis()
                fit = fit_readout(model, X[columns], y if readout == 'LogisticRegression' else train)
                fits[name][readout] = fit
                if fit['status'] == 'failed':
                    raise ValueError(f'{name}/{readout}: ' + fit['reason'])
                if readout == 'LogisticRegression':
                    entry = {'probability': model.predict_proba(Xt[columns])[:, 1],
                        'prediction': model.predict(Xt[columns])}
                    row = {}
                else:
                    entry, target, baseline = survival_entry(model,
                        Xt[columns],
                        time + 1e-06,
                        test_time + 1e-06,
                        y)
                    row = evaluator.eval_surv_metrics(model,
                        Xt[columns],
                        test_time + 1e-06,
                        yt,
                        time + 1e-06,
                        y,
                        tolerant=True)
                    row['test_auc_time'] = target
                point, deleted, failures = evaluate_fixed(yt, test_time, entry, row, train, readout)
                fit['deletion_failures'] = failures
                for metric in metrics:
                    rows.append({'model': name,
                        'readout': readout,
                        'metric': stats.METRICS[metric],
                        **interval(point[metric], deleted[metric][None, :]),
                        'n_patients': len(yt),
                        'n_events': int(yt.sum()),
                        'fit_status': fit['status']})
                    units[name, readout, metric] = (point[metric], deleted[metric][None, :])
    comparisons = []
    for readout, metrics in METRICS.items():
        for metric in metrics:
            a, la = units['FINAL-10', readout, metric]
            b, lb = units['GRASP-18', readout, metric]
            comparisons.append({'reference': 'FINAL-10',
                'comparator': 'GRASP-18',
                'direction': 'GRASP-18 - FINAL-10',
                'readout': readout,
                'metric': stats.METRICS[metric],
                **paired(a, b, la, lb),
                'n_pairs': len(yt)})
    output.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(output / 'funnel_predictivity_summary.csv', index=False, float_format='%.17g')
    pd.DataFrame(comparisons).to_csv(output / 'funnel_paired_comparisons.csv', index=False, float_format='%.17g')
    (output / 'funnel_run_info.json').write_text(json.dumps({'n_train': len(y), 'n_test': len(yt), 'train_events': int(y.sum()), 'test_events': int(yt.sum()), 'fits': fits, 'difference': 'GRASP-18 - FINAL-10', 'inference': 'unadjusted paired patient jackknife'}, indent=2),
        encoding='utf-8')
if __name__ == '__main__':
    main()
