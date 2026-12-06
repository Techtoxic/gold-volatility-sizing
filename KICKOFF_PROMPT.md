Paste this as your first message to Claude Code, from inside the project folder:

---

Read CLAUDE.md, then docs/PROJECT_BRIEF.md in full, and skim docs/proposal.pdf. Then:

1. Tell me in five lines what you will build and in what order, and list anything in the brief you think is unclear
   or wrong before writing code.
2. Do Phase 0 (setup). Create the virtual environment, install the libraries, write the config, the CLI skeleton
   and the tests, and run `python -m volsize setup-check` and `pytest`.
3. Tell me exactly which HistData files to download and where to put them, then stop at the end of Phase 0 and wait
   for me.

Follow the checkpoints in the brief: stop after each phase and wait for me to say "continue".
