"""Command line entry point: ``factlens <command>`` (or ``python -m factlens``)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="factlens", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download-liar", help="download the LIAR dataset (free, public) into data/external/liar")

    a = sub.add_parser("audit", help="leakage audit: cue-only baselines on raw vs cleaned text")
    a.add_argument("--sample", type=int, default=None, help="stratified subsample size (for quick runs)")

    t = sub.add_parser("train", help="model selection with CV, calibration, evaluation, versioned artifact")
    t.add_argument("--sample", type=int, default=None)
    t.add_argument("--n-jobs", type=int, default=4)
    t.add_argument("--skip-search", action="store_true", help="use the default config instead of grid search")

    e = sub.add_parser("experiments", help="before/after ablation of each leakage fix")
    e.add_argument("--sample", type=int, default=None)
    e.add_argument("--use-selected", action="store_true",
                   help="use the model selected by the latest `factlens train` instead of the default")

    d = sub.add_parser("drift", help="drift report for a prediction log against the model's reference stats")
    d.add_argument("--log", type=Path, default=Path("logs/predictions.jsonl"))
    d.add_argument("--model", default="latest")
    d.add_argument("--last", type=int, default=1000)

    s = sub.add_parser("serve", help="run the FastAPI service with uvicorn")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.cmd == "download-liar":
        from .data import download_liar
        print(download_liar())
    elif args.cmd == "audit":
        from .pipeline import run_audit
        res = run_audit(sample=args.sample)
        print(json.dumps({k: v["baselines"] for k, v in res.items() if k.endswith("_text")}, indent=2, default=str)[:4000])
    elif args.cmd == "train":
        from .pipeline import TrainConfig, train_production
        print(train_production(TrainConfig(sample=args.sample, n_jobs=args.n_jobs, skip_search=args.skip_search)))
    elif args.cmd == "experiments":
        from .pipeline import DEFAULT_MODEL, run_experiments
        model = DEFAULT_MODEL
        if args.use_selected:
            from .registry import load_artifact
            m, meta = load_artifact("latest")
            sel = meta["metrics"]["selection"]
            model = (sel["best_name"], {k: (tuple(v) if isinstance(v, list) else v) for k, v in sel["best_params"].items()})
        res = run_experiments(model=model, sample=args.sample)
        print(json.dumps({k: v["test"]["f1"] for k, v in res["conditions"].items()}, indent=2))
    elif args.cmd == "drift":
        from .monitoring import drift_report, read_log
        from .registry import load_artifact
        _, meta = load_artifact(args.model)
        print(json.dumps(drift_report(read_log(args.log, last=args.last), meta["reference_stats"]), indent=2))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("factlens.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
