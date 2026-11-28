"""Command-line entry point."""

import argparse
import json
from pathlib import Path

from .domain import Config
from .experiment import run_experiment
from .model import train_estimators
from .policies import POLICIES
from .simulation import simulate


def main():
    parser = argparse.ArgumentParser(description="FulfillmentLab synthetic warehouse experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    experiment = sub.add_parser("experiment", help="Paired multi-seed study + report + SQLite logs")
    experiment.add_argument("--seeds", type=int, default=10)
    experiment.add_argument("--orders", type=int, default=240)
    experiment.add_argument("--output", type=Path, default=Path("artifacts/experiment"))
    run = sub.add_parser("simulate", help="One reproducible shift")
    run.add_argument("--policy", choices=POLICIES, default="batch_physics")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--orders", type=int, default=240)
    run.add_argument("--scenario", choices=["normal", "peak", "shift", "slow"], default="normal")
    args = parser.parse_args()
    if args.command == "experiment":
        run_experiment(args.output, args.seeds, args.orders)
        print(f"Report: {args.output / 'report.md'}")
    else:
        estimator = None
        if args.policy in {"batch_ridge", "batch_learned"}:
            estimator = train_estimators()[0][args.policy.removeprefix("batch_")]
        result = simulate(
            Config(seed=args.seed, orders=args.orders, scenario=args.scenario),
            args.policy,
            estimator=estimator,
        )
        print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
