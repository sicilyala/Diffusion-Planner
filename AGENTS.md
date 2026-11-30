# AGENTS.md

## Non-negotiable Working Rules

- Do **NOT** delete any user file without explicit approval.
- Do **NOT** run destructive commands such as `rm -rf`, `git reset --hard`.
- Do **NOT** stage, commit, push, or pull without explicit approval.
- Do **NOT** edit or write outside repository except temporary files in `/tmp`.
- You can **ONLY** use the Python interpreter in `.venv` by running `cd $(git rev-parse --show-toplevel) && source .venv/bin/activate && uv sync --frozen`.
- You can use `uv add <package>` & `uv sync` when necessary.
- When adding a new user workflow:
  - Create a shell script in `script/feature_folder` with a descriptive name.
  - Codes in `src`, `test` and configs in `config`, **MUST** be structured with the same feature folder name as the name in `script`.
  - Write only the purpose in no more than 30 words for the new workflow in `script/README.md` by using `writing-for-agents` skill.
- Talk in ASD-STE100 simplified technical language for explanations and instructions.
- Use `my-coding-practices` skill when coding.
- Use the `commit-messages` skill to write commit messages on current working branch when you are approved to commit.

## Repository Map

- User Workflows: `script/README.md`
- Data
  - `data/nuPlan`: source data, do not edit, read-only

## Coding Scope Limits

=== These bound what you PROPOSE, never what you look for ===
Report anything that is actually wrong here — including a rare-looking case,
if this project actually produces it. Then keep the fix in scope:

1. This is not a security paper. Verification is welcome; over-defense is not.
   Unless this project states otherwise, assume a cooperating operator on their
   own machine; if it has a real adversary, it will say so and that scope wins.
2. Do not add hashes, checksums or fingerprints unless the hash replaces a
   materially more expensive operation AND its result changes what happens next.
3. No defensive scaffolding: no feature flags, migration frameworks, compact
   layers or wrappers for cases that do not occur here.
4. No corner-case obsession: exotic encoding, symlink races, RTL text and
   millisecond races are out of scope unless the case is reachable through this
   project's supported use — its documented inputs, its published interface, its
   real data. Reachable is enough; you do not need a reproduction. Constructible
   in principle is not enough.
5. Where judgement is needed, judge. Do not replace it with a scoring table, a
   checklist, or a re-verification loop over something already settled.
6. None of this override security, migration, verification or review that the
   user, this project's own conventions, or a higher-priority rule asked for.
   Those were requested; they are the work, not scope creep.
