#!/usr/bin/env python3
"""
Solve coding problems with MCT Self-Refine.

    uv run python solve.py twoSum --model ollama:gemma3:4b --rollouts 4
    uv run python solve.py --all
"""

import argparse
import contextlib
import json
import os
import sys

from src.client import AISuiteClient, LLMError
from src.constants import DEFAULT_MODEL, EXPERT_PROGRAMMER_PROMPT, PROBLEMS_DATA_FILE
from src.mcts import MCTS


def main():
    with open(PROBLEMS_DATA_FILE) as f:
        all_ids = [problem["id"] for problem in json.load(f)["problems"]]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problems", nargs="*", metavar="problem", help=", ".join(all_ids))
    parser.add_argument("--all", action="store_true", help="run every problem")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--no-early-stop", action="store_true", help="use every rollout, even after a solution is found")
    parser.add_argument("--verbose", action="store_true", help="show every step of the search")
    args = parser.parse_args()

    problems = all_ids if args.all else args.problems
    unknown = set(problems) - set(all_ids)
    if not problems or unknown:
        parser.error(f"choose from: {', '.join(all_ids)}")

    llm = AISuiteClient(model=args.model, system_prompt=EXPERT_PROGRAMMER_PROMPT)
    solved = 0
    for problem_id in problems:
        mcts = MCTS(llm, max_iter=args.rollouts, stop_when_solved=not args.no_early_stop)
        try:
            with open(os.devnull, "w") as devnull:
                with contextlib.redirect_stdout(sys.stdout if args.verbose else devnull):
                    result = mcts.fit(problem_id)
        except LLMError as error:
            raise SystemExit(f"Model error: {error}")
        solved += result["solved"]
        first = mcts.nodes["root.wa"].evaluation_results["accuracy"]
        print(f"{'PASS' if result['solved'] else 'FAIL'}  {problem_id:24} rollouts={result['rollouts']}  "
              f"visible tests: first answer {first:.0%}, best {result['visible_accuracy']:.0%}  "
              f"all tests: {result['full_accuracy']:.0%}", flush=True)
    print(f"\nSolved {solved}/{len(problems)} with {args.model}")


if __name__ == "__main__":
    main()
