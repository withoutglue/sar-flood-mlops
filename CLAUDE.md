## Human-run steps

The user runs every Databricks CLI command, every Roihu (SSH/Slurm) step, and every `git commit` / `git push`. The agent never runs them; `.claude/settings.json` denies them.

When work reaches one of these steps:

1. Finish the code and run the local checks (ruff, tests).
2. Stop and give the user:
   - the exact commands, in order, in one copy-pasteable block. Mark Databricks commands to run with the `!` prefix so their output lands in the session
   - what output means success
   - what to send back. For Roihu: the `sacct` line and the end of the job's `slurm-*.out`
3. Check the acceptance criteria against the output the user returns. Don't mark a ticket criterion done from code alone when it says "ran", "run once" or similar.

Skills that commit (for example `/implement`) stop before committing. Propose a commit message and leave the commit to the user. `/code-review` reviews the uncommitted changes against `HEAD`.

Roihu runs whatever the user has pulled. Before a Roihu step, remind the user to commit, push, then `git pull` on Roihu.

## Agent skills

### Issue tracker

Issues and specs live as local markdown under `.scratch/<feature>/` (gitignored). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five roles (needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix), recorded as a `Status:` line in each issue file. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root, created lazily. See `docs/agents/domain.md`.
