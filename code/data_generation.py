import itertools
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

PROTOCOL = "literature-meier-v1"


def seed(root, *coordinates):
    """Derive reproducible streams from integer coordinates, independent of Python hash randomization."""
    return int(np.random.SeedSequence([root, *coordinates]).generate_state(1)[0])


def tasks(design, phase, replicates=None):
    if phase not in ("smoke", "formal"):
        raise ValueError("Unknown simulation phase")
    count = (
        1
        if phase == "smoke"
        else design["formal_replicates"] if replicates is None else replicates
    )
    if not isinstance(count, int) or count < 1:
        raise ValueError(
            "The replicate count must be a positive integer from the fixed design"
        )
    root, phase_id = (design["root_seed"], {"smoke": 0, "formal": 2}[phase])
    conditions = []
    for case, specification in design["literature"]["cases"].items():
        for rho_index, rho in enumerate(design["literature"]["rho"]):
            for risk_index, risk in enumerate(design["literature"]["bayes_r"]):
                conditions.append(
                    dict(
                        series="literature_meier",
                        case_id=case,
                        scenario=f"{case}_rho{round(rho * 100):03d}_risk{round(risk * 100):03d}",
                        structure_id=specification["structure_id"],
                        rho=rho,
                        bayes_r=risk,
                        kappa=None,
                        s=specification["s"],
                        n_train=specification["n_train"],
                        n_test=specification["n_test"],
                        representation="sum_contrast_interactions",
                        truth_unit="model_term",
                        condition_coordinates=[
                            1,
                            ord(case) - 65,
                            rho_index,
                            risk_index,
                        ],
                    )
                )
    result = []
    for condition in conditions:
        for rep in range(1, count + 1):
            common = [phase_id, rep]
            coordinates = condition["condition_coordinates"]
            shared = [*coordinates, *common]
            structure = {"A": 1, "BC": 2, "D": 3}.get(condition["structure_id"], 0)
            seeds = dict(
                train=seed(root, *shared, 10),
                test=seed(root, *shared, 11),
                support=seed(root, *shared, 12),
                effects=seed(root, *shared, 13),
                outcome=seed(root, *shared, 14),
                inner=seed(root, *shared, 15),
                coefficient=seed(root, 3, structure),
                calibration=seed(root, 4, structure, *coordinates[2:]),
            )
            item = dict(
                condition,
                design_version=PROTOCOL,
                phase=phase,
                replicate=rep,
                seeds=seeds,
                coefficient_seed=(
                    seeds["coefficient"] if structure else seeds["effects"]
                ),
                split_seed=seeds["inner"],
                outcome_seed=seeds["outcome"],
            )
            if phase == "smoke":
                item["n_train"] = design["smoke"]["n_train"]
                if item["series"] == "literature_meier":
                    item["n_test"] = design["smoke"]["n_test"]
            item["task_id"] = f"{item['series']}__{item['scenario']}__rep_{rep:03d}"
            result.append(item)
    return result


def literature_mapping():
    mapping = {f"F{j + 1}": [f"F{j + 1}c{k + 1}" for k in range(3)] for j in range(9)}
    for j, k in itertools.combinations(range(1, 10), 2):
        mapping[f"F{j}xF{k}"] = [
            f"F{j}c{a}xF{k}c{b}" for a in range(1, 4) for b in range(1, 4)
        ]
    return mapping


def factor_contrasts(n, rho, rng):
    covariance = rho ** np.abs(np.arange(9)[:, None] - np.arange(9))
    latent = rng.multivariate_normal(np.zeros(9), covariance, size=n)
    levels = np.digitize(latent, norm.ppf([0.25, 0.5, 0.75]))
    # Level four supplies the negative baseline for sum-to-zero contrasts.
    return np.stack(
        [(levels == k).astype(float) - (levels == 3) for k in range(3)], axis=2
    )


def literature_truth(case):
    if case == "A":
        return ["F1", "F2", "F1xF2"]
    if case in ("B", "C"):
        return [f"F{j}" for j in range(1, 6)] + [
            f"F{j}xF{k}" for j, k in itertools.combinations(range(1, 6), 2)
        ]
    if case == "D":
        return (
            [f"F{j}" for j in range(1, 10)]
            + [f"F{j}xF{j + 1}" for j in range(1, 9)]
            + ["F1xF5", "F3xF9"]
        )
    raise ValueError("Unknown signal structure")


def literature_coefficients(task):
    rng = np.random.default_rng(task["seeds"]["coefficient"])
    mapping = literature_mapping()
    coefficients = {}
    for name in literature_truth(task["case_id"]):
        values = rng.normal(size=len(mapping[name]) + 1)
        coefficients[name] = (values - values.mean())[:-1].tolist()
    return coefficients


def contrast_score(contrasts, coefficients):
    score = np.zeros(len(contrasts))
    for name, beta in coefficients.items():
        factors = [int(item) - 1 for item in name.replace("F", "").split("x")]
        if len(factors) == 1:
            score += contrasts[:, factors[0], :] @ beta
        else:
            score += np.einsum(
                "ni,ij,nj->n",
                contrasts[:, factors[0], :],
                np.asarray(beta).reshape(3, 3),
                contrasts[:, factors[1], :],
            )
    return score


def calibrate_literature(design, task):
    coefficients = literature_coefficients(task)
    rng = np.random.default_rng(task["seeds"]["calibration"])
    n = design["literature"]["calibration_n"]
    block = design["literature"]["calibration_block"]
    scores = np.concatenate(
        [
            contrast_score(
                factor_contrasts(min(block, n - i), task["rho"], rng), coefficients
            )
            for i in range(0, n, block)
        ]
    )

    def difference(scale):
        return float(expit(-np.abs(scale * scores)).mean() - task["bayes_r"])

    upper = 1.0
    while difference(upper) > 0 and upper < 2**30:
        upper *= 2
    if difference(upper) > 0:
        raise ValueError(
            "Cannot bracket the Bayes-risk calibration root; retain the original seed"
        )
    # Calibrate a fixed signal without redrawing its coefficients.
    scale = brentq(difference, 0.0, upper, xtol=1e-12)
    risks = expit(-np.abs(scale * scores))
    mcse = float(risks.std(ddof=1) / np.sqrt(n))
    if abs(difference(scale)) > 1e-08 or mcse > 0.001:
        raise ValueError("Bayes-risk calibration failed the numerical tolerance")
    return dict(
        coefficients=coefficients,
        scale=scale,
        intercept=0.0,
        calibrated_risk=float(risks.mean()),
        risk_mcse=mcse,
        calibration_n=n,
        coefficient_seed=task["seeds"]["coefficient"],
        calibration_seed=task["seeds"]["calibration"],
    )


def literature_sample(task, calibration, n, random_seed, outcome_seed):
    rng = np.random.default_rng(random_seed)
    contrasts = factor_contrasts(n, task["rho"], rng)
    blocks = [contrasts[:, j, :] for j in range(9)]
    blocks += [
        np.einsum("ni,nj->nij", contrasts[:, j, :], contrasts[:, k, :]).reshape(n, 9)
        for j, k in itertools.combinations(range(9), 2)
    ]
    columns = sum(literature_mapping().values(), [])
    X = pd.DataFrame(np.concatenate(blocks, axis=1), columns=columns)
    probability = expit(
        calibration["scale"] * contrast_score(contrasts, calibration["coefficients"])
    )
    uniforms = np.random.default_rng(outcome_seed).random(n)
    return (X, (uniforms < probability).astype(int), probability)




def generate(design, task, calibration=None):
    if task["series"] == "literature_meier":
        calibration = calibration or calibrate_literature(design, task)
        outcome_seeds = dict(
            train=seed(task["seeds"]["outcome"], 0),
            test=seed(task["seeds"]["outcome"], 1),
        )
        train, y, p = literature_sample(
            task,
            calibration,
            task["n_train"],
            task["seeds"]["train"],
            outcome_seeds["train"],
        )
        test, target, q = literature_sample(
            task,
            calibration,
            task["n_test"],
            task["seeds"]["test"],
            outcome_seeds["test"],
        )
        mapping = literature_mapping()
        dictionary = pd.DataFrame(
            {"Feature": train.columns, "Display_Name": train.columns, "Nominal": 0}
        )
        truth = literature_truth(task["case_id"])
        metadata = dict(
            representation=task["representation"],
            mapping=mapping,
            calibration=calibration,
            outcome_partition_seeds=outcome_seeds,
        )
    else:
        raise ValueError("Only literature_meier is supported")
    metadata.update(
        truth_unit=task["truth_unit"],
        train_event_rate=float(y.mean()),
        test_event_rate=float(target.mean()),
        seeds=task["seeds"],
    )
    if set(np.unique(y)) != {0, 1} or set(np.unique(target)) != {0, 1}:
        raise ValueError(
            "A generated partition lacks one class; retain the failure without resampling"
        )
    return ((train, y, test, target, dictionary, truth), metadata, p, q)




def design_parameters(cfg):
    """Translate the public YAML into the generator's numerical design."""
    design = cfg["design"]
    return dict(
        root_seed=cfg["seed"]["root_seed"],
        literature=dict(
            rho=design["rho"],
            bayes_r=design["bayes_risk"],
            calibration_n=design["calibration_n"],
            calibration_block=design["calibration_block"],
            cases=design["cases"],
        ),
        smoke=design["smoke"],
        formal_replicates=design["replicates"],
    )


def build_tasks(cfg, phase):
    return tasks(design_parameters(cfg), phase)
