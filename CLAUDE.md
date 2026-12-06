# Project: Safer Position Sizing with Volatility Forecasts (AI unit group project)

You are building a university group project end to end. The full specification is `docs/PROJECT_BRIEF.md`.
Read it completely before doing anything else, and re-read the section for the phase you are working on.
The approved proposal is `docs/proposal.pdf`; where the brief is more precise than the proposal, the brief wins.

## Who you work for

- "The lead" is the group leader running you. Checkpoints in the brief mean: stop, summarise what you did and what
  you found in plain language, show the key numbers and figures, and wait for the lead to say "continue".
- Other group members will read and present this work. Write code and docs that a second-year student can follow.

## Non-negotiable rules

1. **Never touch the 2024 test year before Phase 5.** All development, tuning and model choice use 2019-2023 only.
   The code must enforce this (see the brief, "Test-year lock"). Phase 5 runs once. If something breaks after the
   final run, fix it and report both runs; never quietly re-run until the numbers look better.
2. **No look-ahead.** Every feature at decision time must use only data available at that time. The
   future-perturbation test in the brief must pass before any model is trained.
3. **No invented numbers.** Every number in a report, README, slide or app text must come from a file a script
   wrote. If a step fails or data is missing, stop and tell the lead. Do not fill gaps with assumptions.
4. **Report results honestly.** If machine learning ties or loses to the HAR baseline, say so plainly. That is a
   valid result. Never change the success criterion, the metric or the test split after seeing results.
5. **Data stays out of git.** Raw and processed data go under `data/` (git-ignored). The lead downloads HistData
   files by hand; do not scrape sites whose terms forbid it. Never commit API keys; read them from environment
   variables.
6. **Stay in scope.** Core objectives O1-O6 first. Stretch goals only after the lead approves Phase 7.
7. **Keep it simple.** Plain functions, pandas, clear names, short modules, docstrings that say what and why. No
   frameworks, no clever abstractions, no premature optimisation. CPU only.
8. **Windows-friendly.** The lead's laptop may run Windows: use `pathlib`, no shell-specific scripts, no `make`.
   Every step runs as `python -m volsize <command>`.
9. **Tests before "done".** Run `pytest` before declaring any phase finished. A phase is done only when its
   acceptance checks in the brief pass.
10. **Commit at the end of every phase** with a clear message. Push to the group's GitHub remote only when the lead
    has set it up and asks.

## How to work

- Work phase by phase (brief, section 10). At the start of a phase, write a short plan; at the end, write
  `docs/progress/phase_N.md` (what was built, commands to reproduce, key results, open issues) and stop at the
  checkpoint.
- Keep `docs/DECISIONS.md` as a running log of every choice the brief left open (date, decision, reason).
- When the brief says "verify", check against the real data or official source and record what you found.
- Ask the lead instead of guessing when a decision changes results.
