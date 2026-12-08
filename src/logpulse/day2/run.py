"""Day 2 in one command: correlate -> predict -> recommend -> LLM-only check -> advisor eval -> report.
Every LLM call is cached and budgeted (config/day2.yaml llm.*), so a re-run on the same data costs 0 calls.

    python -m logpulse.day2.run                 # everything
    python -m logpulse.day2.run --no-llm        # no API calls at all (template titles/plans, rule-path advisor; LLM check skipped)
    python -m logpulse.day2.run --skip predict  # reuse an existing stage
"""
from __future__ import annotations

import os
import sys
import time


def main(argv: list[str]) -> None:
    if "--no-llm" in argv:
        os.environ["LLM_PROVIDER"] = "none"
    skip = set(argv[argv.index("--skip") + 1].split(",")) if "--skip" in argv else set()
    from logpulse.day2 import correlate, eval_advisor, llm_check, predict, recommend, report
    from logpulse import llm
    from logpulse.config import load_config
    no_llm = llm.provider(load_config()) == "none"
    stages = [("correlate", correlate.run), ("predict", lambda: predict.run(True)), ("recommend", recommend.run),
              ("llm_check", (lambda: None) if no_llm else llm_check.run), ("eval_advisor", lambda: eval_advisor.run(not no_llm)),
              ("report", report.build)]
    t0 = time.time()
    for name, fn in stages:
        if name in skip:
            print(f"== {name}: skipped")
            continue
        t = time.time()
        print(f"== {name}")
        fn()
        print(f"   {name} done in {time.time() - t:.0f}s")
    print(f"Day 2 done in {time.time() - t0:.0f}s · LLM calls this run: {llm.CALLS}")


if __name__ == "__main__":
    main(sys.argv[1:])
