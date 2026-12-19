"""Run the full analysis or choose a workflow."""

import argparse
from importlib import import_module


WORKFLOWS = {
    "pca": "pca",
    "regions": "regional_followups",
    "loop": "robot_loop",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workflow",
        nargs="?",
        default="all",
        choices=["all", "demo", *WORKFLOWS],
        help="demo runs without recordings. pca includes the core regional analysis.",
    )
    parser.add_argument(
        "options",
        nargs=argparse.REMAINDER,
        help="Pass --help or --stage after a workflow name to select a stage.",
    )
    args = parser.parse_args(argv)
    if args.workflow == "all" and args.options:
        parser.error("Select pca, regions, or loop to pass workflow options.")

    if args.workflow == "demo":
        if args.options:
            parser.error("The demo takes no options.")
        from validation import verify_methods

        endpoints = verify_methods(write_report=False)
        columns = ["Beginning", "Endpoint", "SharedChange", "SpecificChange"]
        print("\nSynthetic results at 227 dimensions (crossnobis per feature)")
        print(endpoints[columns].to_string(float_format="{:.5f}".format))
        return

    selected = (
        WORKFLOWS.values() if args.workflow == "all" else [WORKFLOWS[args.workflow]]
    )
    for module in selected:
        import_module(module).main(args.options)

    if args.workflow == "all":
        from validation import verify_loop

        verify_loop()


if __name__ == "__main__":
    main()
