"""Command line: prepare | evaluate | report | ask "question"."""

import argparse
import sys

from . import data


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="ragbench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="download MuSiQue and build the question set")
    evaluate = commands.add_parser("evaluate", help="run all systems, write results/")
    evaluate.add_argument("--dev", action="store_true", help="quick look at 80 other questions")
    commands.add_parser("report", help="rebuild results/metrics.json from the saved answers")
    ask = commands.add_parser("ask", help="answer one question with each system")
    ask.add_argument("question")
    args = parser.parse_args()

    if args.command == "prepare":
        if not data.RAW.exists():
            data.download()
        data.prepare()
        return

    from .evaluate import again, build_systems, print_report, run

    if args.command == "evaluate":
        print_report(run(args.dev))
        return
    if args.command == "report":
        print_report(again())
        return
    systems, _ = build_systems()
    for name, system in systems.items():
        result = system.answer(args.question)
        print(f"{name:<12} {result.answer}  ({result.calls} calls, {result.seconds:.1f} s)")
        for step in result.trace:
            print(f"    {step['action']}: {step['input']}")


if __name__ == "__main__":
    main()
