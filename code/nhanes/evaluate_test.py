
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from feature_method_config import load_config
from cross_validation import run_folds
from evaluate_models import validate_data
import evaluate_models as evaluator

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)

    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)


    config = load_config(args.config, required=('data_dir',))
    folder, output = (config['data_dir'], config['output_dir'] / 'evaluation')
    X, Xt = [pd.read_csv(folder / name) for name in ('X_train_processed5.csv', 'X_val_processed5.csv')]
    y, yt, time, test_time, ids, test_ids = [pd.read_csv(folder / name).iloc[:,
        0] for name in ('y_train5.csv',
        'y_test5.csv',
        'time_train5.csv',
        'time_test5.csv',
        'SEQN_train5.csv',
        'SEQN_test5.csv')]
    validate_data(X, Xt, y, yt, time, test_time, ids, test_ids)
    methods = config['methods']
    selections = {method: pd.read_csv(config['output_dir'] / 'fea_num' / f'{method}_features_5_years.csv') for method in methods}
    if any((list(table.columns) != [f'Fold_{i}' for i in range(1, 6)] for table in selections.values())):
        raise ValueError('Each selection table must contain Fold_1 through Fold_5')
    if args.check_only:
        print(f'Inputs checked: {len(methods)} methods; {len(y)} development and {len(yt)} test participants')
        return
    if output.exists():
        raise FileExistsError('Choose an unused evaluation output directory: ' + str(output))
    output.mkdir(parents=True)

    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    for method in methods:
        unit = output / 'methods' / method
        unit.mkdir(parents=True)
        with threadpool_limits(limits=10):
            run_folds(unit,
                [method],
                X,
                y,
                time,

                splits,
                {method: selections[method]},

                evaluator,
                holdout={'X': Xt, 'y': yt, 'time': test_time, 'ids': test_ids},
                readouts=['lr', 'cox'])
    for name in ('classification_folds',
        'classification_summary',
        'survival_folds',
        'survival_summary',
        'feature_sets',
        'evaluation_status'):
        tables = [pd.read_csv(output / 'methods' / method / (name + '.csv')) for method in methods]
        pd.concat(tables, ignore_index=True).to_csv(output / (name + '.csv'), index=False)






    comparisons = []
    for name, metrics in (('classification_folds', ('auc', 'brier', 'mcc')),
        ('survival_folds', ('cindex', 'auc_5yr', 'ipcwbrier'))):
        data = pd.read_csv(output / (name + '.csv'))
        if name == 'survival_folds':
            data['base model'] = 'Cox'
        for (method, model), group in data.groupby(['method', 'base model'], sort=False):
            for metric in metrics:
                comparisons.append({'method': method,
                    'model': model,
                    'metric': metric,
                    'validation_mean': group['validation_' + metric].mean(),
                    'validation_count': group['validation_' + metric].count(),
                    'test_mean': group['test_' + metric].mean(),
                    'test_count': group['test_' + metric].count()})
    pd.DataFrame(comparisons).to_csv(output / 'validation_test_comparison.csv', index=False)


if __name__ == '__main__':
    main()
