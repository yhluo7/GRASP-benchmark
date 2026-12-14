"""Run, resume, or summarize the categorical-factor simulation benchmark."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import yaml

import data_generation as generators
import feature_selection as selectors
from metrics import SUPPORT_METRICS, PREDICTION_METRICS, selection_metrics, prediction_metrics, summarize

ROOT = Path(__file__).resolve().parents[1]
TASK_FIELDS = ("series", "scenario", "replicate", "design_version", "phase", "case_id",
               "structure_id", "representation", "truth_unit", "n_train", "n_test",
               "rho", "bayes_r", "kappa", "s", "coefficient_seed", "split_seed", "outcome_seed")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def saved_json(path):
    try:
        return read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def load_or_generate_data(task_dir, cfg, task):
    folder = Path(task_dir) / "data"
    names = ("train.csv", "test.csv", "probabilities.csv", "truth.json", "mapping.json")
    if not all((folder / name).exists() for name in names):
        folder.mkdir(parents=True, exist_ok=True)
        calibration_dir = Path(task_dir).parents[1] / "calibrations"
        calibration_dir.mkdir(exist_ok=True)
        key = f"{task['structure_id']}_{task['rho']}_{task['bayes_r']}.json"
        calibration_path = calibration_dir / key
        design = generators.design_parameters(cfg)
        if not calibration_path.exists():
            write_json(calibration_path, generators.calibrate_literature(design, task))
        values, metadata, p, q = generators.generate(design, task, read_json(calibration_path))
        train, y, test, target, _, truth = values
        train.assign(outcome=y).to_csv(folder / "train.csv", index=False)
        test.assign(outcome=target).to_csv(folder / "test.csv", index=False)
        pd.DataFrame({"partition": ["train"] * len(p) + ["test"] * len(q),
                      "probability": np.r_[p, q]}).to_csv(folder / "probabilities.csv", index=False)
        write_json(folder / "truth.json", {"active_groups": truth})
        write_json(folder / "mapping.json", metadata["mapping"])
    train = pd.read_csv(folder / "train.csv", float_precision="round_trip")
    test = pd.read_csv(folder / "test.csv", float_precision="round_trip")
    probabilities = pd.read_csv(folder / "probabilities.csv", float_precision="round_trip")
    return (train.drop(columns="outcome"), train.outcome, test.drop(columns="outcome"), test.outcome,
            read_json(folder / "mapping.json"), read_json(folder / "truth.json")["active_groups"],
            probabilities.loc[probabilities.partition == "test", "probability"].to_numpy())


def fit_lr_readout(X_train, y_train, X_test, selected_columns, lr_params):
    if not selected_columns:
        return np.full(len(X_test), float(np.mean(y_train))), 0.0, "constant"
    started = time.perf_counter()
    model = LogisticRegression(**lr_params).fit(X_train[selected_columns], y_train)
    seconds = time.perf_counter() - started
    return model.predict_proba(X_test[selected_columns])[:, 1], seconds, "completed"


def run_task(output, cfg, task, methods, resume):
    task_dir = Path(output) / "tasks" / task["task_id"]
    X, y, test, target, mapping, truth, oracle = load_or_generate_data(task_dir, cfg, task)
    succeeded = True
    reference = task_dir / "reference"
    reference.mkdir(exist_ok=True)
    try:
        saved = saved_json(reference / "metrics.json") if resume else []
        if not saved or not all(row.get("status") == "completed" for row in saved):
            probability, seconds, status = fit_lr_readout(X, y, test, list(X), cfg["readout"]["lr"])
            rows = [dict(method="all_features", readout="lr", status="completed", readout_status=status,
                         fit_seconds=seconds, **prediction_metrics(target, probability)),
                    dict(method="oracle_prob", readout="oracle_prob", status="completed", readout_status="completed",
                         fit_seconds=0.0, **prediction_metrics(target, oracle))]
            pd.DataFrame({"y_true": target, "all_features": probability, "oracle_prob": oracle}).to_csv(reference / "predictions.csv", index=False)
            write_json(reference / "metrics.json", rows)
    except Exception as error:
        succeeded = False
        write_json(reference / "metrics.json", [dict(method=m, readout=r, status="failed", error=str(error))
                   for m, r in (("all_features", "lr"), ("oracle_prob", "oracle_prob"))])
        print(f"{task['task_id']} reference: {error}", flush=True)
    cache = selectors.XGBTeacherCache(cfg["methods"])
    for method in methods:
        folder = task_dir / "methods" / method
        folder.mkdir(parents=True, exist_ok=True)
        try:
            saved = saved_json(folder / "metrics.json") if resume else {}
            if saved.get("status") == "completed" and (folder / "selected_features.csv").exists():
                columns = pd.read_csv(folder / "selected_features.csv").encoded_column.tolist()
            else:
                result = selectors.select_features(X, y, mapping, method, cfg["methods"], teacher_cache=cache)
                columns = result.selected_columns
                pd.DataFrame({"encoded_column": columns}).to_csv(folder / "selected_features.csv", index=False)
                write_json(folder / "result.json", asdict(result))
                write_json(folder / "metrics.json", dict(status="completed", **selection_metrics(result, mapping, truth)))
                # A new selection invalidates the previous readout even under --resume.
                (folder / "readout_metrics.json").unlink(missing_ok=True)
        except Exception as error:
            succeeded = False
            write_json(folder / "metrics.json", dict(status="failed", error=str(error)))
            print(f"{task['task_id']} {method} selection: {error}", flush=True)
            continue
        try:
            saved = saved_json(folder / "readout_metrics.json") if resume else {}
            if saved.get("status") != "completed":
                probability, seconds, status = fit_lr_readout(X, y, test, columns, cfg["readout"]["lr"])
                pd.DataFrame({"y_true": target, "probability": probability}).to_csv(folder / "predictions.csv", index=False)
                write_json(folder / "readout_metrics.json", dict(status="completed", readout_status=status,
                           fit_seconds=seconds, **prediction_metrics(target, probability)))
        except Exception as error:
            succeeded = False
            write_json(folder / "readout_metrics.json", dict(status="failed", error=str(error)))
            print(f"{task['task_id']} {method} LR: {error}", flush=True)
        print(f"{task['task_id']} {method}: selection completed, LR {read_json(folder / 'readout_metrics.json')['status']}", flush=True)
    return succeeded


def aggregate(output, cfg, phase):
    selection, prediction, reference, states = [], [], [], []
    for task in generators.build_tasks(cfg, phase):
        task_dir = Path(output) / "tasks" / task["task_id"]
        identity = {key: task[key] for key in TASK_FIELDS}
        reference_path = task_dir / "reference/metrics.json"
        reference_rows = read_json(reference_path) if reference_path.exists() else []
        for row in reference_rows:
            reference.append(dict(identity, **row))
        for method in cfg["methods"]["order"]:
            folder = task_dir / "methods" / method
            selected = read_json(folder / "metrics.json") if (folder / "metrics.json").exists() else dict(status="pending")
            readout = read_json(folder / "readout_metrics.json") if (folder / "readout_metrics.json").exists() else dict(status="pending")
            selection.append({**identity, "method": method, "readout": "selection", **dict.fromkeys(SUPPORT_METRICS), **selected})
            prediction.append({**identity, "method": method, "readout": "lr", **dict.fromkeys(PREDICTION_METRICS), **readout})
            states.append(dict(identity, method=method, selection_status=selected["status"],
                               readout_status=readout["status"], status="completed" if selected["status"] == readout["status"] == "completed" else "partial"))
    selection, prediction = pd.DataFrame(selection), pd.DataFrame(prediction)
    reference = pd.DataFrame(reference, columns=[*TASK_FIELDS, "method", "readout", "status", "readout_status", *PREDICTION_METRICS, "error"])
    status = pd.DataFrame(states)
    for name, frame in (("selection_metrics", selection), ("prediction_metrics", prediction),
                        ("reference_metrics", reference), ("status", status),
                        ("summary", summarize(selection, prediction, reference))):
        frame.to_csv(Path(output) / f"{name}.csv", index=False)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "simulation_config.yml"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/formal")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scenario", nargs="+")
    parser.add_argument("--replicate", nargs="+", type=int)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        phase = "smoke" if args.smoke else "formal"
        tasks = generators.build_tasks(cfg, phase)
        if args.scenario:
            if not set(args.scenario) <= {t["scenario"] for t in tasks}:
                raise ValueError("Unknown scenario")
            tasks = [t for t in tasks if t["scenario"] in args.scenario]
        if args.replicate:
            if not set(args.replicate) <= {t["replicate"] for t in tasks}:
                raise ValueError("Unknown replicate")
            tasks = [t for t in tasks if t["replicate"] in args.replicate]
        if args.max_tasks is not None:
            if args.max_tasks < 1:
                raise ValueError("--max-tasks must be positive")
            tasks = tasks[:args.max_tasks]
        methods = args.methods or cfg["methods"]["order"]
        if not tasks or args.workers < 1 or len(methods) != len(set(methods)) or not set(methods) <= set(cfg["methods"]["order"]):
            raise ValueError("Invalid task, worker, or method selection")
        output = args.output.resolve()
        if args.aggregate_only:
            status = aggregate(output, cfg, phase)
            keys = {(t["scenario"], t["replicate"]) for t in tasks}
            requested = status[pd.MultiIndex.from_frame(status[["scenario", "replicate"]]).isin(keys) & status.method.isin(methods)]
            references = pd.read_csv(output / "reference_metrics.csv")
            references = references[pd.MultiIndex.from_frame(references[["scenario", "replicate"]]).isin(keys)]
            failed = requested[["selection_status", "readout_status"]].eq("failed").any().any()
            return int(failed or references.status.eq("failed").any())
        if output.exists() and any(output.iterdir()) and not args.resume:
            raise ValueError("Use --resume or a new output directory")
        output.mkdir(parents=True, exist_ok=True)
        # Calibrate each signal structure once before workers generate independent datasets.
        calibration_dir = output / "calibrations"
        calibration_dir.mkdir(exist_ok=True)
        for task in tasks:
            key = f"{task['structure_id']}_{task['rho']}_{task['bayes_r']}.json"
            if not (calibration_dir / key).exists():
                write_json(calibration_dir / key, generators.calibrate_literature(generators.design_parameters(cfg), task))
        arguments = [(output, cfg, task, methods, args.resume) for task in tasks]
        if args.workers == 1:
            success = [run_task(*values) for values in arguments]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_task, *values) for values in arguments]
                success = [future.result() for future in futures]
        aggregate(output, cfg, phase)
        return 0 if all(success) else 1
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
