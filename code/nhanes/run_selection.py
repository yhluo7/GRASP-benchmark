
import argparse

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from feature_method_config import load_config
import selectors_nhanes as selectors

def mapping_for(columns):
    mapping = {}
    for column in columns:
        if not isinstance(column, str) or not column.startswith(('num__', 'cat__')):
            raise ValueError('Unknown encoded feature: ' + str(column))
        raw = column.split('__', 1)[1]
        group = raw.split('_')[0] if column.startswith('cat__') else raw
        mapping.setdefault(group, []).append(column)
    return mapping

def load_training(config):
    folder = config['data_dir']
    X = pd.read_csv(folder / 'X_train_processed5.csv')
    y = pd.read_csv(folder / 'y_train5.csv').iloc[:, 0]
    time = pd.read_csv(folder / 'time_train5.csv').iloc[:, 0]


    if len(X) != len(y) or len(time) != len(y) or (time < 0).any() or (not np.isfinite(time).all()):
        raise ValueError('Training columns, outcome rows or follow-up do not align')
    mapping = mapping_for(X.columns)
    selectors._selection_data(X, y, mapping)
    dictionary = pd.read_excel(config['dictionary'])
    if not set(mapping) <= set(dictionary.Feature):
        raise ValueError('Variable dictionary does not cover every training group')
    return (X, y, time, mapping, dictionary)

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
        encoding='utf-8')

def save_fold(folder, result):
    folder.mkdir(parents=True, exist_ok=True)
    result.to_csv(folder / 'selected.csv', index=False)
    for attribute in ('selection_params', 'tuning_metadata', 'official_diagnostics', 'teacher_contexts'):
        if attribute in result.attrs:
            write_json(folder / (attribute + '.json'), result.attrs[attribute])
    for attribute, filename in (('tuning_candidates', 'candidates.csv'),
        ('tuning_inner_candidates', 'inner_candidates.csv'),
        ('group_weights', 'group_weights.csv')):
        if result.attrs.get(attribute):
            pd.DataFrame(result.attrs[attribute]).to_csv(folder / filename, index=False)


def summarize_selection(folder, methods, columns, dictionary):
    lookup = dict(zip(dictionary.Feature, dictionary.Display_Name))
    (folder / 'fea_num').mkdir(exist_ok=True)
    (folder / 'stability_indice').mkdir(exist_ok=True)
    for method in methods:
        sets = [pd.read_csv(folder / 'selection_folds' / method / str(fold) / 'selected.csv').iloc[:,
            0].dropna().tolist() for fold in range(1,
            6)]
        pd.DataFrame({f'Fold_{i}': pd.Series(values, dtype=object) for i, values in enumerate(sets, 1)}).to_csv(folder / 'fea_num' / f'{method}_features_5_years.csv',
            index=False)
        common = set.intersection(*(set(values) for values in sets))
        selected = [column for column in columns if column in common]
        groups = mapping_for(selected)
        raw = {column: group for group, members in groups.items() for column in members}
        pd.DataFrame({'Input_Set': selected, 'Processed_Set': [raw[c] for c in selected], 'Processed_Set_Name': [lookup[raw[c]] for c in selected]}).to_csv(folder / f'final_fea_{method}_5_years.csv',
            index=False)
        pairs = []
        for i in range(5):
            for j in range(i + 1, 5):
                a, b = (set(sets[i]), set(sets[j]))
                intersection = len(a & b)
                denominator = min(len(a), len(b)) - max(0, len(a) + len(b) - len(columns))
                pairs.append({'Fold': f'Fold_{len(pairs) + 1}',
                    'JS Index': intersection / len(a | b) if a | b else 1.0,
                    'ASM Index': (intersection - len(a) * len(b) / len(columns)) / denominator if denominator else 0.0})
        pd.DataFrame(pairs).to_excel(folder / 'stability_indice' / f'{method}_indices.xlsx', index=False)

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)
    parser.add_argument('--fold', type=int, choices=range(1, 6))

    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)

    config = load_config(args.config, required=('data_dir', 'dictionary'))
    X, y, time, mapping, dictionary = load_training(config)
    print(f'Training: {len(X)} participants, {int(y.sum())} events, {X.shape[1]} columns')
    if args.check_only:
        return
    output = config['output_dir']
    output.mkdir(parents=True, exist_ok=True)

    if args.fold is None and (any((output / part).exists() for part in ('fea_num', 'stability_indice'))
            or any(output.glob('final_fea_*.csv'))):
        raise FileExistsError('Selection summaries already exist; choose a new output directory')
    requested = [args.fold] if args.fold is not None else range(1, 6)
    for method in config['methods']:
        for fold in requested:
            unit = output / 'selection_folds' / method / str(fold)
            if unit.exists():
                raise FileExistsError('Choose a new output directory or an unused fold: ' + str(unit))
    cache = selectors.TeacherCache()
    splits = StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)
    with threadpool_limits(limits=1):
        for fold, (train, validation) in enumerate(splits, 1):
            if args.fold is not None and fold != args.fold:
                continue
            for method in config['methods']:
                unit = output / 'selection_folds' / method / str(fold)


                result = selectors.select(X.iloc[train],
                    y.iloc[train],
                    mapping,
                    method,
                    time=time.iloc[train] if method == 'LASSOCOX' else None,
                    teacher_cache=cache)
                save_fold(unit, result)
                print(f'{method} fold={fold} columns={len(result)}', flush=True)
    if args.fold is None:
        summarize_selection(output, config['methods'], X.columns, dictionary)
if __name__ == '__main__':
    main()
