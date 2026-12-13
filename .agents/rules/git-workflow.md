---
trigger: always_on
---

# Git & GitHub Workflow

For all code changes in this repository:
1. **Never commit directly to `main`**: Always create a new, descriptive branch from `main` before making changes (e.g., `feat/<short-name>`, `fix/<short-name>`, `refactor/<short-name>`, `chore/<short-name>`).
2. **Keep secrets out of Git**: Never stage or commit `.env`, `.env.*`, local databases (`*.sqlite3`), or build artifacts.
3. **Commit & push**: Stage relevant files, write a clear commit message summarizing the change, and push the branch to `origin` (`git push -u origin <branch-name>`).
4. **Keep `main` in sync**: Pull/merge updates cleanly and leave `main` in a working state.
