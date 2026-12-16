"""CI check for the session-memory files (plan §11.6.8).

- CLAUDE.md is a symlink whose target is exactly AGENTS.md.
- AGENTS.md Part 1 (everything before "## Part 2") is at most 150 lines.
- HANDOFF.md has the required headings and a parseable "Last updated" date.
- No AI-attribution trailers in the latest commit message (AGENTS.md invariant 13).
"""

import os
import re
import subprocess
import sys

errors = []
if not (os.path.islink("CLAUDE.md") and os.readlink("CLAUDE.md") == "AGENTS.md"):
    errors.append("CLAUDE.md must be a symlink to AGENTS.md")
agents = open("AGENTS.md").read()
part1 = agents.split("## Part 2", 1)[0]
if part1.count("\n") > 150:
    errors.append(f"AGENTS.md Part 1 is {part1.count(chr(10))} lines (max 150)")
handoff = open("HANDOFF.md").read()
for h in ("## Project status", "## In flight", "## Workstream A", "## Workstream B", "## Session log"):
    if h not in handoff:
        errors.append(f"HANDOFF.md missing heading: {h}")
if not re.search(r"_Last updated: \d{4}-\d{2}-\d{2}", handoff):
    errors.append("HANDOFF.md 'Last updated' line missing or malformed")
msg = subprocess.run(["git", "log", "-1", "--format=%B"], capture_output=True, text=True, check=False).stdout
if re.search(r"co-authored-by:.*(claude|anthropic)|generated with", msg, re.I):
    errors.append("commit message carries AI attribution (invariant 13)")
for e in errors:
    print("ERROR:", e)
sys.exit(1 if errors else 0)
