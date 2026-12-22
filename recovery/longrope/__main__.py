"""Run the original Phi comparison before retesting the optimization arms."""

import argparse
import json

from recovery.validation.worker import lock

from .jobs import OUT, pilot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "pilot", "run", "status", "report"])
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--max-train-gpus", type=int, choices=(1, 2, 4, 6, 8), default=4)
    p.add_argument(
        "--max-eval-gpus",
        type=int,
        choices=range(1, 9),
        default=8,
        help="Concurrent evaluation jobs, capped by the selected GPU pool",
    )
    p.add_argument("--seed", type=int, choices=(42,), default=42)
    args = p.parse_args()
    pool = list(map(int, args.gpus.split(",")))
    if len(set(pool)) != len(pool) or min(pool) < 0:
        p.error("Expected distinct GPU indices")
    from . import schedule

    if args.action == "status":
        print(json.dumps(schedule.status(), indent=2))
        return
    if args.action == "report":
        schedule.report()
        print(OUT / "report.md")
        return
    with lock(OUT / "locks/controller", False):
        if args.action == "prepare" or not (OUT / "inputs.json").exists():
            from .audit import audit

            audit()
        if args.action == "prepare":
            return
        if args.action == "pilot" or not (OUT / "pilot/boundary.json").exists():
            pilot(pool, min(4, args.max_train_gpus))
        if args.action == "run":
            schedule.run(pool, args.max_train_gpus, min(len(pool), args.max_eval_gpus))


if __name__ == "__main__":
    main()
