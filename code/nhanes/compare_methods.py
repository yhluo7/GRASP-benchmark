
from pathlib import Path
import argparse
import json

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, matthews_corrcoef
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score
from threadpoolctl import threadpool_limits
from feature_method_config import load_config

METRICS = {'auc': 'AUC',
    'brier': 'BRIER',
    'mcc': 'MCC',
    'cindex': 'CINDEX',
    'auc_5yr': 'AUC_5YR',
    'ipcwbrier': 'IPCWBRIER'}

def jackknife_se(leave):
    leave = np.asarray(leave, dtype=float)
    if leave.ndim != 1 or len(leave) < 2 or (not np.isfinite(leave).all()):
        return np.nan
    n = len(leave)
    return float(np.sqrt((n - 1) / n * np.sum((leave - leave.mean()) ** 2)))

def jackknife_interval(values, deleted):
    estimate = float(np.mean(values))
    leave = np.mean(np.asarray(deleted), axis=0)
    se = jackknife_se(leave)
    reason = '' if np.isfinite(se) else 'undefined_leave_one_patient_out'
    return (estimate, se, estimate - 1.96 * se, estimate + 1.96 * se, reason)

def jackknife_difference(a, b, leave_a, leave_b):
    delta = float(np.mean(np.asarray(b) - a))
    leave = np.mean(np.asarray(leave_b) - leave_a, axis=0)
    if not np.isfinite(leave).all():
        return (delta, np.nan, np.nan, 'undefined_leave_one_patient_out')
    se = jackknife_se(leave)
    if se == 0:
        return (delta,
            se,
            1.0 if delta == 0 else np.nan,
            'identical' if delta == 0 else 'zero_se_nonzero_difference')
    return (delta, se, float(2 * norm.sf(abs(delta / se))), '')

def common_folds(left, right, base, metric):
    return [f for f in range(1, 6) if (base, metric, f) in left and (base, metric, f) in right]

def classification(y, entry, mask):
    z, p, pred = (y[mask], entry['probability'][mask], entry['prediction'][mask])
    return dict(auc=roc_auc_score(z, p), brier=np.mean((z - p) ** 2), mcc=matthews_corrcoef(z, pred))

def metric_values(y, tm, entry, row, train, mask, survival):
    if not survival:
        return classification(y, entry, mask)
    z, t, r = (y[mask].astype(bool), tm[mask] + 1e-06, entry['risk'][mask])
    values = {}
    if np.isfinite(row['test_cindex']):
        values['cindex'] = concordance_index_censored(z, t, r)[0]
    if np.isfinite(row['test_auc_5yr']):
        target = float(row['test_auc_time'])
        test = Surv.from_arrays(z & (t <= target), t)
        values['auc_5yr'] = cumulative_dynamic_auc(train, test, r, [target])[0][0]
    if np.isfinite(row['test_ipcwbrier']):
        values['ipcwbrier'] = integrated_brier_score(train,
            Surv.from_arrays(z, t),
            entry['survival_probability'][mask],
            entry['time_grid'])
    return values

def fast_classification_deleted(y, entry):
    n = len(y)
    p = entry['probability']
    pred = entry['prediction']
    tp = (y == 1) & (pred == 1)
    tn = (y == 0) & (pred == 0)
    fp = (y == 0) & (pred == 1)
    fn = (y == 1) & (pred == 0)
    a, b, c, d = [(x.sum() - x.astype(int)).astype(float) for x in (tp, tn, fp, fn)]
    denominator = np.sqrt((a + c) * (a + d) * (b + c) * (b + d)).astype(float)
    mcc = np.divide(a * b - c * d, denominator, out=np.zeros(n), where=denominator != 0)
    loss = (y - p) ** 2
    return dict(brier=(loss.sum() - loss) / (n - 1), mcc=mcc)

def ibs_losses(y, tm, entry, train):
    from sksurv.nonparametric import CensoringDistributionEstimator
    time = tm + 1e-06
    grid = entry['time_grid']
    prob = entry['survival_probability']
    estimator = CensoringDistributionEstimator().fit(train)
    gt = estimator.predict_proba(grid)
    gy = estimator.predict_proba(time)
    gt[gt == 0] = np.inf
    gy[gy == 0] = np.inf
    event = (time[:, None] <= grid) & y[:, None].astype(bool)
    alive = time[:, None] > grid
    loss = prob ** 2 * event / gy[:, None] + (1 - prob) ** 2 * alive / gt[None, :]
    return np.trapz(loss, grid, axis=1) / (grid[-1] - grid[0])

def deleted_ibs(y, tm, entry, train):
    loss = ibs_losses(y, tm, entry, train)
    result = (loss.sum() - loss) / (len(y) - 1)
    for i in range(len(y)):
        t = (tm + 1e-06)[np.arange(len(y)) != i]
        if entry['time_grid'][0] < t.min() or entry['time_grid'][-1] >= t.max():
            result[i] = np.nan
    return result

def calculate_unit(args):


    method, source, train_by_fold, expected_y, expected_time, expected_ids = args
    bases = ['LogisticRegression', 'Cox']
    source = Path(source)
    result = {}
    unit = source / 'methods' / method
    cache = joblib.load(unit / 'holdout_predictions.joblib')
    if not np.array_equal(cache['y'], expected_y) or not np.array_equal(cache['time'], expected_time):
        raise ValueError('Prediction outcomes do not match the prepared test rows: ' + method)
    if not np.array_equal(cache['row_id'], np.arange(len(expected_y))) or not np.array_equal(cache['sample_id'], expected_ids):
        raise ValueError('Prediction participant order does not match the test IDs: ' + method)
    cls = pd.read_csv(unit / 'classification_folds.csv')
    surv = pd.read_csv(unit / 'survival_folds.csv')
    with threadpool_limits(limits=1):
        for base in bases:


            y, tm = (cache['y'], cache['time'])
            n = len(y)


            table = surv if base == 'Cox' else cls[cls['base model'] == base]
            for _, row in table.iterrows():
                fold = int(row['fold'])
                entry = cache['predictions'][method, fold, base]
                metrics = ['cindex', 'auc_5yr', 'ipcwbrier'] if base == 'Cox' else ['auc', 'brier', 'mcc']
                valid = [m for m in metrics if np.isfinite(row['test_' + m])]
                if not valid:
                    continue
                train = train_by_fold[fold - 1] if base == 'Cox' else None
                full = np.ones(n, dtype=bool)






                actual = {m: float(row['test_' + m]) for m in valid}
                deleted = {m: np.full(n, np.nan) for m in valid}
                rank_metrics = valid.copy()
                if base != 'Cox':
                    deleted.update(fast_classification_deleted(y, entry))
                    rank_metrics = ['auc']
                elif 'ipcwbrier' in valid:



                    deleted['ipcwbrier'] = deleted_ibs(y, tm, entry, train)
                    rank_metrics.remove('ipcwbrier')
                reasons = {}
                if base == 'Cox' and 'ipcwbrier' in valid:
                    reasons.update({int(i): 'fixed_grid_outside_remaining_followup' for i in np.flatnonzero(~np.isfinite(deleted['ipcwbrier']))})
                for i in range(n):
                    mask = full.copy()
                    mask[i] = False
                    try:
                        if base != 'Cox':
                            values = {'auc': roc_auc_score(y[mask], entry['probability'][mask])}
                        else:
                            rank_row = row.copy()
                            rank_row['test_ipcwbrier'] = np.nan
                            values = metric_values(y, tm, entry, rank_row, train, mask, True)
                        for m in rank_metrics:
                            deleted[m][i] = values[m]
                    except (ValueError, FloatingPointError, ZeroDivisionError) as e:
                        reasons[i] = str(e)
                for m in valid:
                    result[base, m, fold] = (float(actual[m]), deleted[m], reasons)
    return (method, result)


def prediction_comparisons(results, methods, reference, n_patients):
    comparisons = []
    ref = results[reference]
    for method in methods:
        if method == reference:
            continue
        for base in ['LogisticRegression', 'Cox']:


            metrics = ['cindex', 'auc_5yr', 'ipcwbrier'] if base == 'Cox' else ['auc', 'brier', 'mcc']
            for metric in metrics:
                folds = common_folds(ref, results[method], base, metric)
                row = dict(reference=reference,
                    method_id=method,
                    readout=base,
                    metric=METRICS[metric],
                    n_pairs=n_patients,
                    n_common_folds=len(folds),
                    common_folds=json.dumps(folds),
                    difference=np.nan,
                    se_jackknife=np.nan,
                    p_value=np.nan,
                    status='not_estimable',
                    reason='no_common_valid_folds')
                if folds:
                    left = [ref[base, metric, f] for f in folds]
                    right = [results[method][base, metric, f] for f in folds]
                    delta, se, p, reason = jackknife_difference([v[0] for v in left],
                        [v[0] for v in right],
                        [v[1] for v in left],
                        [v[1] for v in right])
                    row.update(difference=delta,
                        se_jackknife=se,
                        p_value=p,
                        reason=reason,
                        status='ok' if np.isfinite(p) else 'not_estimable',
                        reference_common_mean=np.mean([v[0] for v in left]),
                        method_common_mean=np.mean([v[0] for v in right]))
                comparisons.append(row)
    return pd.DataFrame(comparisons)

def original_variable_counts(feature_sets, columns, dictionary):
    from run_selection import mapping_for
    groups = mapping_for(columns)
    known = set(dictionary['Feature'].dropna().astype(str))
    if not set(groups) <= known:
        raise ValueError('The matrix contains original variables absent from the dictionary')
    rows = []
    for row in feature_sets.itertuples():
        selected = json.loads(row.features)
        if len(set(selected)) != len(selected) or not set(selected) <= set(columns):
            raise ValueError('The selection contains duplicate or unknown encoded columns')
        count = len(mapping_for(selected))
        if hasattr(row, 'n_original_features') and count != row.n_original_features:
            raise ValueError('Original variable counts do not match the saved selection')
        rows.append(dict(method=row.method,
            fold=row.fold,
            encoded_column_count=len(selected),
            original_variable_count=count))
    return pd.DataFrame(rows)

def interval_rows(results, methods, n):
    rows = []
    for method in methods:
        for base in ['LogisticRegression', 'Cox']:
            metrics = ['cindex', 'auc_5yr', 'ipcwbrier'] if base == 'Cox' else ['auc', 'brier', 'mcc']
            for metric in metrics:
                folds = common_folds(results[method], results[method], base, metric)
                row = dict(method_id=method,
                    readout=base,
                    metric=METRICS[metric],
                    n_patients=n,
                    n_valid_folds=len(folds),
                    valid_folds=json.dumps(folds),
                    estimate=np.nan,
                    se_jackknife=np.nan,
                    lower=np.nan,
                    upper=np.nan,
                    status='not_estimable',
                    reason='no_valid_folds',
                    interval_method='patient_jackknife')
                if folds:
                    units = [results[method][base, metric, f] for f in folds]
                    estimate, se, lo, hi, reason = jackknife_interval([u[0] for u in units], [u[1] for u in units])
                    failures = {str(f): {str(i): u[2].get(i, 'fixed_metric_undefined_after_patient_deletion') for i in np.flatnonzero(~np.isfinite(u[1]))} for f,
                        u in zip(folds, units) if not np.isfinite(u[1]).all()}
                    row.update(estimate=estimate,
                        se_jackknife=se,
                        lower=lo,
                        upper=hi,
                        status='ok' if np.isfinite(se) else 'interval_unavailable',
                        reason=reason,
                        deletion_failures=json.dumps(failures))
                rows.append(row)
    return pd.DataFrame(rows)

def prepare_predictions(config, source):
    from sklearn.model_selection import StratifiedKFold
    folder = config['data_dir']
    y = pd.read_csv(folder / 'y_train5.csv').iloc[:, 0]
    time = pd.read_csv(folder / 'time_train5.csv').iloc[:, 0]
    yt = pd.read_csv(folder / 'y_test5.csv').iloc[:, 0].to_numpy()
    tm = pd.read_csv(folder / 'time_test5.csv').iloc[:, 0].to_numpy()
    splits = StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)
    train = [Surv.from_arrays(y.iloc[t].astype(bool), time.iloc[t] + 1e-06) for t, _ in splits]







    ids = pd.read_csv(folder / 'SEQN_test5.csv').iloc[:, 0].to_numpy()
    return (train, yt, tm, ids)

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)



    parser.add_argument('--jobs', type=int, choices=range(1, 5), default=3)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)

    config = load_config(args.config, required=('data_dir', 'dictionary'))
    methods = config['methods']




    source = (config['output_dir'] / 'evaluation').resolve()
    output = (config['output_dir'] / 'comparison').resolve()
    if source == output or source in output.parents:
        raise ValueError('Prediction input and statistical output must be separate directories')

    train, yt, tm, ids = prepare_predictions(config, source)
    n, events = len(yt), int(yt.sum())
    if args.check_only:

        for method in methods:
            unit = source / 'methods' / method
            for name in ('holdout_predictions.joblib', 'classification_folds.csv', 'survival_folds.csv'):
                if not (unit / name).is_file():
                    raise FileNotFoundError(unit / name)
        print(f'Prediction files checked: {len(methods)} methods, {n} test participants, {events} events')
        return
    if (output / 'prediction_intervals.csv').exists():
        raise FileExistsError('Choose an unused statistical output directory: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)

    tasks = [(method, str(source), train, yt, tm, ids) for method in methods]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(pool.map(calculate_unit, tasks))
    interval_rows(results, methods, n).to_csv(output / 'prediction_intervals.csv', index=False)
    prediction_comparisons(results,
        methods,

        config['reference'],
        n).to_csv(output / 'prediction_comparisons.csv',
        index=False)
    joblib.dump(results, output / 'patient_jackknife_replicates.joblib', compress=3)






    features = pd.read_csv(source / 'feature_sets.csv')
    columns = pd.read_csv(config['data_dir'] / 'X_train_processed5.csv', nrows=0).columns
    dictionary = pd.read_excel(config['dictionary'])
    original_variable_counts(features, columns, dictionary).to_csv(output / 'selection_counts.csv', index=False)











if __name__ == '__main__':
    main()
