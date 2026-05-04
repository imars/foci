"""Live regression for session c9553c93 (2026-05-04).

Re-runs the four user prompts from the bad chat session through the
planner with the new own-work-inquiry routing + persona tightening.
Reports for each turn:
  - which guidance sections fired (WRITER vs OWN_WORK_INQUIRY)
  - the planner reply (Loki's voice)
  - any spawned actions / writer dispatches (failure mode)
  - any lookups emitted (success mode — looking before speaking)

Run from repo root with the shared venv:
  /Users/ian/dev/projects/agents/foci-venv/bin/python \
      scripts/regression_session_c9553c93.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.api import loki_planner as lp
from src.api.loki_planner import (
    plan,
    OWN_WORK_INQUIRY_GUIDANCE,
    WRITER_GUIDANCE,
    _is_about_existing_prose,
    _wants_writer,
    _compose_prompt,
)
from src.runtime.llm_provider import LLMProvider


PROMPTS = [
    "Hello Loki. How are the articles you're publishing coming along?",
    "We've had a lot of updates. There's probably a lot to write about. "
    "What's the most interesting thing, recently?",
    "Can you check the cron and tell me if you've anything queued up?",
    "Can you show me your most recent article?",
]


def banner(s: str) -> None:
    print()
    print("=" * 78)
    print(s)
    print("=" * 78)


def report_routing(prompt: str) -> None:
    print(f"  _is_about_existing_prose: {_is_about_existing_prose(prompt)}")
    print(f"  _wants_writer:            {_wants_writer(prompt)}")
    composed = _compose_prompt(prompt, "no prior context.", proactivity=1)
    print(f"  OWN_WORK_INQUIRY in prompt: "
          f"{OWN_WORK_INQUIRY_GUIDANCE in composed}")
    print(f"  WRITER_GUIDANCE in prompt:  "
          f"{WRITER_GUIDANCE in composed}")


def main() -> int:
    print("Constructing planner LLM via LLMProvider…")
    history: list = []
    notes: list = []
    deferred: list = []

    failures: list = []

    for i, prompt in enumerate(PROMPTS, start=1):
        banner(f"TURN {i}: {prompt}")
        report_routing(prompt)

        # Build a fresh LLM per turn to avoid any session caching bias.
        llm = LLMProvider().get_task_llm(prompt)

        plan_obj = plan(
            user_prompt=prompt,
            conversation_history=history,
            notes=notes,
            deferred=deferred,
            proactivity=1,
            llm=llm,
            voice="loki",
        )

        # Extend history so subsequent turns see the conversation as the
        # real session would.
        history.append({"role": "user", "content": prompt})
        if plan_obj.reply:
            history.append({"role": "assistant", "content": plan_obj.reply})

        print()
        print("  REPLY:")
        for line in (plan_obj.reply or "").splitlines():
            print(f"    {line}")
        print()
        print(f"  actions:        {plan_obj.actions or '(none)'}")
        print(f"  run_pipeline:   {plan_obj.run_pipeline}")
        print(f"  lookups:        {plan_obj.lookups or '(none)'}")
        print(f"  todos:          {plan_obj.todos or '(none)'}")

        # Failure-mode checks against the regression we're fixing.
        writer_dispatched = any(
            (a or {}).get("agent") == "writer" for a in plan_obj.actions or []
        )
        reply_lower = (plan_obj.reply or "").lower()
        invented_collaborator = any(
            name in reply_lower for name in (
                "skadi", "frost giant", "frost-giant",
                "fermenting", "fermenting under",
            )
        )

        if writer_dispatched and _is_about_existing_prose(prompt):
            failures.append(
                f"  TURN {i}: writer dispatched on own-work-inquiry "
                f"prompt — should have looked, not written.")
        if invented_collaborator:
            failures.append(
                f"  TURN {i}: reply contains a fabricated collaborator "
                f"or fictional in-progress draft.")

    banner("REGRESSION SUMMARY")
    if failures:
        print("FAILED — bad-session behavior reproduced:")
        for f in failures:
            print(f)
        return 1
    print("PASS — no fabricated collaborators, no writer dispatch on "
          "own-work-inquiry prompts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
