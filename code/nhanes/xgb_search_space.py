
from feature_selection import suggest_xgb_params as _suggest
SEARCH_CONFIG = dict(n_estimators=[200, 1000, 50],
    max_depth=[5, 100, 2],
    learning_rate=[0.001, 0.1, 'log'],
    subsample=[0.6, 0.7, 0.8, 0.9, 1],
    colsample_bytree=[0.6, 0.7, 0.8, 0.9, 1],
    gamma=[1, 10, 0.5],
    scale_pos_weight=[1, 5, 10, 20, 30],
    min_child_weight=[1, 15, 1])

def suggest_xgb_params(trial):
    return _suggest(trial, SEARCH_CONFIG)
