"""Single-seed Phi recovery validation. All writes are isolated under outputs/recovery/validation."""

import argparse
import json

from . import schedule, worker
from .matrix import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "pilot", "run", "status", "report")
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--max-train-gpus", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--max-eval-gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    args = parser.parse_args()
    try:
        pool = [int(x) for x in args.gpus.split(",")]
    except ValueError:
        parser.error("Specify GPU indices separated by commas")
    if not pool or len(set(pool)) != len(pool) or not set(pool) <= set(range(8)):
        parser.error("Expected distinct GPU indices in 0..7")
    if args.action == "status":
        print(json.dumps(schedule.status(), indent=2))
        return
    if args.action == "report":
        from .report import report

        report(final=(OUT / "complete.json").is_file())
        return
    with worker.lock(OUT / "locks/controller", False):
        if args.action == "run":
            schedule.run(pool, args.max_train_gpus, args.max_eval_gpus)
        else:
            schedule.prepare(pool)
            if args.action == "pilot":
                worker.pilot(pool, args.max_train_gpus)


if __name__ == "__main__":
    main()
