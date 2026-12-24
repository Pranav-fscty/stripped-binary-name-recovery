"""Command line entry point: python -m namerec.cli <stage> --config configs/smoke.yaml"""
from __future__ import annotations

import argparse

from .config import Paths, load_config, stage_timer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["corpus", "build", "decompile", "dataset", "baselines", "train",
                                      "eval", "rescore", "plugin-test", "interp", "report"])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = Paths(cfg)

    if args.stage in ("corpus", "build", "decompile", "dataset"):
        from . import build, corpus, decompile, split

        mod = {"corpus": corpus, "build": build, "decompile": decompile, "dataset": split}[args.stage]
        with stage_timer(paths, args.stage):
            mod.run(cfg)
    elif args.stage == "baselines":
        from . import baselines
        baselines.run(cfg)
    elif args.stage == "train":
        from . import train
        train.run(cfg)
    elif args.stage == "eval":
        from . import evaluate
        evaluate.run(cfg)
    elif args.stage == "rescore":
        from . import evaluate
        evaluate.rescore(cfg)
    elif args.stage == "plugin-test":
        from . import plugin_test
        plugin_test.run(cfg)
    elif args.stage == "interp":
        from . import interp
        interp.run(cfg)
    elif args.stage == "report":
        from . import report
        report.run(cfg)


if __name__ == "__main__":
    main()
