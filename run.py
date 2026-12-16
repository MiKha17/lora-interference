import argparse

from common import init_run, setup

STAGES = (
    "prepare",
    "features",
    "heads",
    "adapters",
    "pair",
    "ggn",
    "exact",
    "multi",
    "diagnostics",
    "report",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    config = init_run(args.run, args.config)
    device = setup(args.device, args.threads)

    if args.stage == "prepare":
        from prepare import main as prepare

        prepare(args.run, config)
    elif args.stage == "report":
        from report import main as report

        report(args.run, config)
    else:
        from train import feature_cache, train_head, train_adapter
        from geometry import run_ggn, run_exact
        from measure import measure_pair, measure_multi
        from diagnostics import run as run_diagnostics

        stages = {
            "features": feature_cache,
            "heads": train_head,
            "adapters": train_adapter,
            "pair": measure_pair,
            "ggn": run_ggn,
            "exact": run_exact,
            "multi": measure_multi,
            "diagnostics": run_diagnostics,
        }
        stages[args.stage](args.run, config, device, args.index)


if __name__ == "__main__":
    main()
