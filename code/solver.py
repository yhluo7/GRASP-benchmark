

from dataclasses import dataclass
from typing import Dict
import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold
SOLVER_MAX_ITER = 10000

def grid(options=None):
    if options is None:
        return np.geomspace(1.0, 0.001, 100)
    return np.geomspace(options['lambda_max_ratio'], options['lambda_min_ratio'], options['n_grid'])

def inner_splits(X, y, options=None):
    if set(np.unique(y)) != {0, 1} or np.bincount(np.asarray(y, int)).min() < 5:
        raise ValueError('Each class requires at least five observations; failed folds cannot be discarded')
    folds = 5 if options is None else options['inner_folds']
    random_state = 42 if options is None else options['random_state']
    return list(StratifiedKFold(folds, shuffle=True, random_state=random_state).split(X, y))

def cox_loss_gradient(beta, X, event, time):
    order = np.argsort(-time, kind='stable')
    times, events, values = (time[order], event[order], X[order])
    eta = values @ beta
    ends = np.r_[np.flatnonzero(times[:-1] != times[1:]), len(times) - 1]
    starts = np.r_[0, ends[:-1] + 1]
    deaths = np.add.reduceat(events, starts)
    log_risk = np.logaddexp.accumulate(eta)[ends]
    log_deaths = np.full(len(deaths), -np.inf)
    np.log(deaths, out=log_deaths, where=deaths > 0)
    log_tail = np.logaddexp.accumulate((log_deaths - log_risk)[::-1])[::-1]
    bucket = np.repeat(np.arange(len(ends)), ends - starts + 1)
    expected = np.exp(eta + log_tail[bucket])
    loss = (deaths @ log_risk - events @ eta) / len(events)
    gradient = values.T @ (expected - events) / len(events)
    return (float(loss), gradient, 0.0)

def loss_gradient(beta, intercept, X, y, loss, time=None):
    if loss == 'cox':
        return cox_loss_gradient(beta, X, y, time)
    eta = X @ beta + intercept
    if loss == 'logistic':
        residual = expit(eta) - y
        value = np.mean(np.logaddexp(0.0, eta) - y * eta)
    else:
        raise ValueError('Unknown loss: ' + loss)
    return (float(value), X.T @ residual / len(y), float(residual.mean()))

def penalty_value(beta, groups, weights, alpha, l1_ratio, l2):
    return float(alpha * l1_ratio * sum((w * np.linalg.norm(beta[g]) for g,
        w in zip(groups, weights))) + 0.5 * (alpha * (1.0 - l1_ratio) + l2) * beta.dot(beta))

def prox(beta, step, groups, weights, alpha, l1_ratio, l2):
    result = beta.copy()
    for group, weight in zip(groups, weights):
        norm = np.linalg.norm(result[group])
        result[group] *= max(0.0, 1.0 - step * alpha * l1_ratio * weight / norm) if norm else 0.0
    return result / (1.0 + step * (alpha * (1.0 - l1_ratio) + l2))

def solve(X,
    y,
    groups,
    weights,
    alpha,
    *,
    loss='logistic',
    time=None,
    l1_ratio=1.0,
    l2=0.0,
    max_iter=SOLVER_MAX_ITER,
    tol=1e-06,
    initial=None,
    visit=None):
    X, y, weights = (np.asarray(X, float), np.asarray(y, float), np.asarray(weights, float))
    if (
        (X.ndim != 2)
        or (y.shape != (len(X),))
        or (not len(y))
        or (not X.shape[1])
        or (not np.isfinite(X).all())
        or (not np.isfinite(y).all())
        or (not np.isfinite([alpha, l1_ratio, l2, tol]).all())
        or (alpha < 0)
        or (l2 < 0)
        or (not 0 <= l1_ratio <= 1)
        or (max_iter < 1)
        or (tol <= 0)
        or (weights.shape != (len(groups),))
        or (np.any(weights <= 0))
        or (not np.isfinite(weights).all())
        or (not groups)
        or (not np.array_equal(np.sort(np.concatenate(groups)), np.arange(X.shape[1])))
    ):
        raise ValueError('Invalid solver inputs, group coverage, penalty or iteration budget')
    fit_intercept = loss != 'cox'
    if (
        (loss in ('cox', 'logistic'))
        and (not np.isin(y, [0, 1]).all() or not y.any() or (loss == 'logistic' and y.mean() == 1))
    ):
        raise ValueError('Invalid logistic/Cox outcomes or no observed events')
    if loss == 'cox':
        time = np.asarray(time, float)
        if time.shape != y.shape or not np.isfinite(time).all() or np.any(time < 0):
            raise ValueError('Cox times must be finite, nonnegative and aligned with outcomes')
    if initial is None:
        beta = np.zeros(X.shape[1])
        intercept = float(logit(y.mean())) if fit_intercept else 0.0
    else:
        beta, intercept = (np.asarray(initial[0], float).copy(), float(initial[1]))
    if beta.shape != (X.shape[1],) or not np.isfinite(beta).all() or (not np.isfinite(intercept)):
        raise ValueError('Initial values must be finite and have the expected dimensions')

    def evaluate(b, a):
        value, gradient, intercept_gradient = loss_gradient(b, a, X, y, loss, time)
        objective = value + penalty_value(b, groups, weights, alpha, l1_ratio, l2)
        residual = max(np.max(np.abs(b - prox(b - gradient, 1.0, groups, weights, alpha, l1_ratio, l2))),
            abs(intercept_gradient) if fit_intercept else 0.0)
        if (
            (not np.isfinite([value, objective, residual, intercept_gradient]).all())
            or (not np.isfinite(gradient).all())
        ):
            raise FloatingPointError('Non-finite objective, gradient or stationarity residual')
        return (objective, float(residual))
    best_objective, residual = evaluate(beta, intercept)
    best_beta, best_intercept, best_iteration = (beta.copy(), intercept, 0)
    if visit:
        visit(0, beta.copy(), intercept, best_objective)
    point, point_intercept, momentum, step = (beta.copy(), intercept, 1.0, 1.0)
    last_objective = best_objective
    for iteration in range(1, max_iter + 1):
        if residual <= tol:
            iteration -= 1
            break
        smooth, gradient, grad_intercept = loss_gradient(point, point_intercept, X, y, loss, time)
        if not np.isfinite(smooth) or not np.isfinite(gradient).all() or (not np.isfinite(grad_intercept)):
            raise FloatingPointError('Non-finite search gradient')
        step = min(step * 1.5, 1000000.0)
        for attempt in range(60):
            updated = prox(point - step * gradient, step, groups, weights, alpha, l1_ratio, l2)
            updated_intercept = point_intercept - step * grad_intercept if fit_intercept else 0.0
            if not np.isfinite(updated).all() or not np.isfinite(updated_intercept):
                raise FloatingPointError('Non-finite proximal iterate')
            new_smooth = loss_gradient(updated, updated_intercept, X, y, loss, time)[0]
            if not np.isfinite(new_smooth):
                raise FloatingPointError('Non-finite candidate training objective')
            delta, delta_a = (updated - point, updated_intercept - point_intercept)
            bound = smooth + gradient @ delta + grad_intercept * delta_a + (delta @ delta + delta_a ** 2) / (2 * step)
            if np.isfinite(new_smooth) and new_smooth <= bound + 1e-14 * max(1.0, abs(smooth)):
                break
            step *= 0.5
        else:
            raise RuntimeError('Numerical backtracking failed; this is not an empty selection')
        last_objective, current_residual = evaluate(updated, updated_intercept)
        if visit:
            visit(iteration, updated.copy(), updated_intercept, last_objective)
        if last_objective <= best_objective:
            best_beta, best_intercept = (updated.copy(), updated_intercept)
            best_objective, best_iteration, residual = (last_objective, iteration, current_residual)
        if residual <= tol:
            break
        next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum ** 2)) / 2.0
        if last_objective > best_objective + 1e-14:
            point, point_intercept, momentum = (best_beta.copy(), best_intercept, 1.0)
        else:
            factor = (momentum - 1.0) / next_momentum
            point, point_intercept = (updated + factor * (updated - beta),
                updated_intercept + factor * (updated_intercept - intercept))
            momentum = next_momentum
        beta, intercept = (updated, updated_intercept)
    converged = residual <= tol
    return (best_beta,
        best_intercept,
        dict(iterations=int(iteration), best_iteration=int(best_iteration), best_objective=float(best_objective), last_objective=float(last_objective), stationarity_residual=float(residual), converged=bool(converged), solver_status='converged' if converged else 'budget_exhausted_best'))

@dataclass
class SolverState:
    iterations: int
    best_iteration: int
    best_objective: float
    last_objective: float
    stationarity_residual: float
    converged: bool
    solver_status: str

@dataclass
class RegularizationSummary:
    candidate_order: int
    relative_lambda: float
    lambda_max: float
    actual_lambda: float
    mean_validation_loss: float
    boundary_hit: bool
    refit_intercept: float
    refit_state: SolverState
    candidate_budget_exhausted: int
    candidate_budget_exhausted_fraction: float
    empty_candidate_fraction: float
    stage_lambda_max: Dict[str, float]
    stage_weights: Dict[str, Dict[str, float]]
