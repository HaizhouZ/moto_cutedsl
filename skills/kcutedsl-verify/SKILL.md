---
name: kcutedsl-verify
description: Run the unified kcutedsl check verification triage loop and resolve anti-cheating & sealed-module CI findings (KA101-KA404).
contract:
  applies_to: [ci_gate, sealed_module]
  handles_stages: [audit]
  requires: [strict_ci_config, sealed_module_whitelist, justified_ignores]
  forbids: [bare_ignores, typing_cast_bypass, reflection_mutation_hacks, escaped_gpu_kernels, silent_fallback]
---

# Skill: Unified Verification Loop & Anti-Cheating Audit (`kcutedsl check` / `run`)

Use this skill as the outer verification loop before finishing any change, or whenever stage `audit` flags `KA101`–`KA404`.

## 1. Unified Verification & Triage Loop
Run the single unified gate (automatically checks `ruff`, `basedpyright --strict`, `kcutedsl lint`, CrossHair, `pytest`, `kcutedsl audit` including sealed modules `KA401`–`KA404`, and `tach check`):

```bash
uv run kcutedsl check --changed --fix --stop-on-fail --format json    # fast incremental loop
uv run kcutedsl check --strict-ci                                     # full pre-commit/CI gate
```

When any stage fails:
1. Inspect `first_error` and execute `next_command` (or read `recommended_skill`).
2. Look up the exact rule definition & fix recipe from code:
   ```bash
   uv run kcutedsl explain KA401
   ```
3. Fix the root cause — **zero fallbacks**: never fall back to weaker configs, `--no-verify`, `typing.cast`, bare ignores, skipped tests, CPU mock fallbacks, or loose tolerances. Re-run until `overall_ok: true`.

## 2. Sealed-Module CI (`[tool.kcutedsl]`)
Register every operator directory under `[tool.kcutedsl].enforced_modules` and set `strict_ci = true` in `pyproject.toml` so AI agents and contributors cannot introduce rogue bypass code.
