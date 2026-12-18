import os
import json
import argparse

from task import *
from tools.astar_with_waypoints import *
from tools.modules import CandidateParseError
from tools.metrics import Profile, checkpoint as _checkpoint

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QUESTION_PATH = os.path.join(_BASE_DIR, "problem", "q_all.json")


def main(limit=None, start=0):
    with open(QUESTION_PATH, encoding="utf-8") as f:
        all_questions = json.load(f)
    _checkpoint("post_q")
    total = len(all_questions)
    questions = all_questions[start:]
    if limit is not None:
        questions = questions[:limit]

    for offset, q in enumerate(questions):
        idx = start + offset
        try:
            task = Task(q)
            with Profile() as task_profile:
                result, query_time = task.operate()

            run(q, result, query_time=query_time, task_profile=task_profile)
            print(f"[{idx + 1}/{total}] done", flush=True)

        except CandidateParseError:
            with open(PATH, "a", encoding="utf-8") as f:
                print(file=f)
                print(f"Start {q['Start Point']} -> Goal {q['Goal Point']}", file=f)
                print("LDNN:", file=f)
                print("    CPU time    = NA", file=f)
                print("    Peak memory = NA", file=f)
                print("    Query time  = NA", file=f)
                print("    Wall Clock  = NA", file=f)
                print("", file=f)
            with open(ABLATION_PATH, "a", encoding="utf-8") as f:
                print(file=f)
                print(f"Waypoints: NA  (Start {q['Start Point']} -> Goal {q['Goal Point']})", file=f)
                print("  Result: NA", file=f)
                print("", file=f)
            print(f"[{idx + 1}/{total}] Start {q['Start Point']} -> Goal {q['Goal Point']}  NA", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0, help="0-based start index")
    parser.add_argument("--limit", type=int, default=None, help="max number of cases")
    args = parser.parse_args()
    main(limit=args.limit, start=args.start)
