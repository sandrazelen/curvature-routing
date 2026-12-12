"""Reproduce the curvature-routing report."""

import argparse

from data import generate
from experiments import triangle_equal_hop
from models import link_prediction, mixed_curvature, router

LAYOUT_FLAGS = {
    "spherical-center": [],
    "rotating-center": ["--varying-center"],
    "triangle": ["--simple-triangle"],
}


def run_models(layouts):
    for layout in layouts:
        flags = LAYOUT_FLAGS[layout]
        link_prediction.main(["--unmatched-curvature", *flags])
        link_prediction.main(["--degree-matched", *flags])
    mixed_curvature.main(layouts)
    router.main(layouts)
    router.main(["--fine-tune", *layouts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("generate", "Generate graph splits and statistics for Tables 4–6"),
        ("run", "Run the link-prediction experiments for Tables 2 and 7"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--layout", choices=("all", *LAYOUT_FLAGS), default="all")
    equal_hop = commands.add_parser("equal-hop", help="Reproduce Table 3 after running the triangle layout")
    equal_hop.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.command == "equal-hop":
        if args.workers < 1:
            equal_hop.error("--workers must be positive")
        triangle_equal_hop.run(args.workers)
        return

    layouts = list(LAYOUT_FLAGS) if args.layout == "all" else [args.layout]
    if args.command == "generate":
        for layout in layouts:
            generate.main(varying_center=layout == "rotating-center", simple_triangle=layout == "triangle")
    else:
        run_models(layouts)


if __name__ == "__main__":
    main()
