
import json


from pathlib import Path
import numpy as np
import pandas as pd




def _holdout_metrics(row, model, columns, train_y, train_time, holdout, evaluator, cache, key, survival=False):
    metrics = ('cindex', 'auc_5yr', 'ipcwbrier') if survival else ('auc', 'brier', 'mcc')
    row.update({f'test_{name}': np.nan for name in metrics})
    row.update(test_status='not_estimable', test_reason=row.get('reason', ''))
    cache[key] = dict(status='not_estimable', reason=row.get('reason', ''))
    if row['status'] == 'not_estimable':
        return
    data, labels = (holdout['X'][columns], holdout['y'])
    try:
        if survival:
            tm = holdout['time'] + 1e-06
            risk = model.predict(data)
            if not np.isfinite(risk).all():
                raise ValueError('nonfinite_survival_predictions')
            row.update(evaluator.eval_surv_metrics(model,
                data,
                tm,
                labels,
                train_time,
                train_y,
                'test',
                tolerant=True))
            censor = train_time[~train_y.astype(bool)]
            upper = float(censor.max()) if len(censor) else float(train_time.max())
            row['test_auc_time'] = min(60.0, float(tm.max()) - 1e-06, upper - 1e-06)
            row['test_brier_start'] = float(tm.min()) + 0.001
            row['test_brier_end'] = min(float(tm.max()) - 0.001,
                upper - 0.001,
                float(model.baseline_survival_.x[-1]) - 0.001)
            grid = np.linspace(row['test_brier_start'], row['test_brier_end'], 20)
            probabilities = None
            if grid[-1] > grid[0]:
                with np.errstate(over='raise', invalid='raise'):
                    probabilities = model.baseline_survival_(grid)[None, :] ** np.exp(risk[:, None])
            cache[key] = dict(risk=risk, time_grid=grid, survival_probability=probabilities)
        else:
            probability, prediction = (model.predict_proba(data)[:, 1], model.predict(data))
            row.update(evaluator._classification_metrics(labels, probability, prediction, 'test'))
            cache[key] = dict(probability=probability, prediction=prediction)
        missing = [name for name in metrics if not np.isfinite(row[f'test_{name}'])]
        row['test_status'] = 'partial' if missing else 'convergence_warning' if row['status'] == 'convergence_warning' else 'ok'
        row['test_reason'] = '; '.join(['unavailable:' + name for name in missing] + ([row['test_brier_reason']] if row.get('test_brier_reason') else []))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        row.update(test_status='not_estimable', test_reason=f'{type(error).__name__}: {error}')
    cache[key].update(status=row['test_status'], reason=row['test_reason'])


def run_folds(run_dir,
    methods,
    X,
    y,
    time,

    splits,
    folds,

    evaluator,
    *,
    holdout=None,
    readouts=None):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from feature_method_config import normalize_readouts, classification_factories
    readouts = normalize_readouts(readouts)
    models = classification_factories(evaluator, readouts)
    holdout_predictions = {}
    classification, survival, status, feature_rows = ([], [], [], [])
    for method in methods:

        for fold, (train_idx, valid_idx) in enumerate(splits, 1):
            selected = folds[method][f'Fold_{fold}'].dropna().tolist()


            columns = selected
            if len(set(columns)) != len(columns) or not set(columns) <= set(X.columns):
                raise ValueError('Selection contains duplicate or unknown encoded columns')
            feature_rows.append(dict(method=method,
                fold=fold,
                n_features=len(columns),
                features=json.dumps(columns, ensure_ascii=False)))
            train, valid = (X.iloc[train_idx][columns], X.iloc[valid_idx][columns])
            yt, yv = (y.iloc[train_idx], y.iloc[valid_idx])
            for base, factory in models.items():
                row = {'method': method, 'fold': fold, 'base model': base, 'n_features': len(columns)}
                reason = ''
                model = factory()
                if not columns:
                    reason = 'empty_selection'
                elif len(np.unique(yt)) < 2:
                    reason = 'training_labels_have_one_class'
                else:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('always', ConvergenceWarning)
                            with warnings.catch_warnings(record=True) as caught:
                                model.fit(train, yt)
                            reason = '; '.join((str(w.message) for w in caught if issubclass(w.category,
                                ConvergenceWarning)))
                        for prefix, data, labels in (('train', train, yt), ('validation', valid, yv)):
                            probability = model.predict_proba(data)[:, 1]
                            prediction = model.predict(data)
                            row.update(evaluator._classification_metrics(labels, probability, prediction, prefix))
                    except np.linalg.LinAlgError as error:
                        reason = f'{type(error).__name__}: {error}'
                fit_status = ('convergence_warning' if 'validation_auc' in row else 'not_estimable') if reason else 'ok'
                if (
                    ('validation_auc' in row)
                    and (not np.isfinite(row['validation_auc']) or not np.isfinite(row['train_auc']))
                ):
                    fit_status, reason = ('partial', reason + '; single_class_auc_unavailable')
                row.update(status=fit_status, reason=reason)
                if holdout is not None:
                    _holdout_metrics(row,
                        model,
                        columns,
                        yt,
                        None,
                        holdout,
                        evaluator,
                        holdout_predictions,
                        (method, fold, base))
                classification.append(row)
                status.append(dict(method=method,
                    fold=fold,
                    stage='classification',
                    **{'base model': base},
                    status=row['status'],

                    reason=reason,
                    test_status=row.get('test_status', ''),
                    test_reason=row.get('test_reason', '')))
            if 'cox' not in readouts:
                continue
            row = dict(method=method, fold=fold, n_features=len(columns))
            reason = ''
            if evaluator.CoxPHSurvivalAnalysis is None:
                reason = 'sksurv unavailable'
            else:
                model = evaluator.CoxPHSurvivalAnalysis()
                tt, tv = (time.iloc[train_idx] + 1e-06, time.iloc[valid_idx] + 1e-06)
                try:

                    reason = evaluator.fit_readout(model,
                        train,
                        evaluator.Surv.from_arrays(event=yt.astype(bool), time=tt),
                        survival=True)
                    if not reason:
                        for prefix, data, tm, labels in (('train', train, tt, yt), ('validation', valid, tv, yv)):
                            if not np.isfinite(model.predict(data)).all():
                                raise np.linalg.LinAlgError('nonfinite_survival_predictions')
                            row.update(evaluator.eval_surv_metrics(model,
                                data,
                                tm,
                                labels,
                                tt,
                                yt,
                                prefix,
                                tolerant=True))
                            censor = tt[~yt.astype(bool)]
                            upper = float(censor.max()) if len(censor) else float(tt.max())
                            row[f'{prefix}_auc_time'] = min(60.0, float(tm.max()) - 1e-06, upper - 1e-06)
                            row[f'{prefix}_brier_start'] = float(tm.min()) + 0.001
                            row[f'{prefix}_brier_end'] = min(float(tm.max()) - 0.001,
                                upper - 0.001,
                                float(model.baseline_survival_.x[-1]) - 0.001)





                            if not np.isfinite(row[f'{prefix}_auc_5yr']):
                                if row[f'{prefix}_auc_time'] <= float(tm.min()):
                                    row[f'{prefix}_auc_reason'] = 'auc_time_not_after_minimum_followup'
                                else:
                                    try:
                                        evaluator.cumulative_dynamic_auc(evaluator.Surv.from_arrays(event=yt.astype(bool), time=tt),
                                            evaluator.Surv.from_arrays(event=labels.astype(bool), time=tm),
                                            model.predict(data),
                                            times=np.array([row[f'{prefix}_auc_time']]))
                                    except ValueError as error:
                                        row[f'{prefix}_auc_reason'] = f'{type(error).__name__}: {error}'
                                    else:
                                        row[f'{prefix}_auc_reason'] = 'nonfinite_auc'
                except (ValueError, np.linalg.LinAlgError) as error:
                    if (
                        (isinstance(error, ValueError))
                        and (not any((term in str(error).lower() for term in ('time', 'censor', 'singular', 'infinite', 'nan', 'comparable'))))
                    ):
                        raise
                    reason = f'{type(error).__name__}: {error}'
            if not reason:
                missing = [f"{prefix}_{metric}: {row[f'{prefix}_{metric}_reason']}" for prefix in ('train',
                    'validation') for metric in ('auc',
                    'brier') if row.get(f'{prefix}_{metric}_reason')]
                if missing:
                    reason = '; '.join(missing)
            row.update(status=('partial' if reason and 'train_cindex' in row else 'not_estimable') if reason else 'ok',
                reason=reason)
            if holdout is not None:
                _holdout_metrics(row,
                    model,
                    columns,
                    yt,
                    time.iloc[train_idx] + 1e-06,
                    holdout,
                    evaluator,
                    holdout_predictions,
                    (method, fold, 'Cox'),
                    survival=True)
            survival.append(row)
            status.append(dict(method=method,
                fold=fold,
                stage='survival',
                **{'base model': 'Cox'},
                status=row['status'],

                reason=reason,
                test_status=row.get('test_status', ''),
                test_reason=row.get('test_reason', '')))
    class_df = pd.DataFrame(classification) if classification else pd.DataFrame(columns=['method',
        'fold',
        'base model'])
    surv_df = pd.DataFrame(survival) if survival else pd.DataFrame(columns=['method', 'fold'])
    for df, names in ((class_df, ('auc', 'brier', 'mcc')), (surv_df, ('cindex', 'auc_5yr', 'ipcwbrier'))):
        for prefix in ('train', 'validation'):
            for name in names:
                if f'{prefix}_{name}' not in df:
                    df[f'{prefix}_{name}'] = np.nan

    def summarize(df, keys):
        numeric = [c for c in df if c.startswith(('train_',
            'validation_',
            'test_')) and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric:
            return df[keys].drop_duplicates().reset_index(drop=True)
        return df.groupby(keys,
            dropna=False)[numeric].agg(['mean', 'std', 'count']).reset_index().pipe(lambda x: x.set_axis(['_'.join(c).strip('_') for c in x.columns], axis=1))
    for name, df in [('classification_folds', class_df),
        ('classification_summary', summarize(class_df, ['method', 'base model'])),
        ('survival_folds', surv_df),
        ('survival_summary', summarize(surv_df, ['method'])),
        ('feature_sets', pd.DataFrame(feature_rows)),
        ('evaluation_status', pd.DataFrame(status))]:
        df.to_csv(Path(run_dir) / f'{name}.csv', index=False)







    if holdout is not None:
        import joblib
        for (m, f, b), entry in holdout_predictions.items():
            entry['columns'] = next((row['features'] for row in feature_rows if row['method'] == m and row['fold'] == f))
        joblib.dump(dict(row_id=np.arange(len(holdout['y'])), sample_id=np.asarray(holdout.get('ids', np.arange(len(holdout['y'])))), y=holdout['y'].to_numpy(), time=holdout['time'].to_numpy(), predictions=holdout_predictions),
            Path(run_dir) / 'holdout_predictions.joblib',
            compress=3)
































































