"""``python -m tuning <phase> --method a1 --protocol sequential``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import study
from .spaces import METHODS

PHASES = ("calibrate", "lr-sweep", "search", "shortlist", "confirm", "decide")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m tuning", description=__doc__)
    p.add_argument("phase", choices=(*PHASES, "all"))
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--protocol", choices=("sequential", "joint"), required=True)
    p.add_argument("--work-dir", type=Path, default=Path("runs/tuning"))
    p.add_argument("--tuned-dir", type=Path, default=Path("configs/tuned"))
    p.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--runtime-source", default="stories")
    p.add_argument("--runtime-config", type=Path, default=None)
    p.add_argument(
        "--proxy-epochs",
        type=int,
        default=1,
        help="epochs of every calibration, sweep and search run",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="epochs of the full-length confirmation runs",
    )
    p.add_argument("--calib-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--search-seed", type=int, default=0)
    p.add_argument("--confirm-seeds", type=int, nargs="+", default=[10, 11, 12])
    p.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="search trials (default: 10 per search dimension)",
    )
    p.add_argument("--shortlist-n", type=int, default=4)
    p.add_argument("--sampler-seed", type=int, default=0)
    return p.parse_args(argv)


def settings_from(args: argparse.Namespace) -> study.Settings:
    return study.Settings(
        method=args.method,
        protocol=args.protocol,
        work_dir=args.work_dir,
        tuned_dir=args.tuned_dir,
        ranks=tuple(args.ranks),
        runtime_source=args.runtime_source,
        runtime_config=args.runtime_config,
        proxy_epochs=args.proxy_epochs,
        epochs=args.epochs,
        calib_seeds=tuple(args.calib_seeds),
        search_seed=args.search_seed,
        confirm_seeds=tuple(args.confirm_seeds),
        n_trials=args.n_trials,
        shortlist_n=args.shortlist_n,
        sampler_seed=args.sampler_seed,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    s = settings_from(args)
    phases = PHASES if args.phase == "all" else (args.phase,)
    run = {
        "calibrate": study.calibrate,
        "lr-sweep": study.lr_sweep,
        "search": study.search,
        "shortlist": study.shortlist,
        "confirm": study.confirm,
        "decide": study.decide,
    }
    for phase in phases:
        logging.info("== %s %s %s", args.method, args.protocol, phase)
        result = run[phase](s)
        if phase == "decide":
            print(
                json.dumps(
                    {k: result[k] for k in ("status", "winner", "params")},
                    indent=2,
                    default=str,
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
