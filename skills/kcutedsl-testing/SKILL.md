---
name: kcutedsl-testing
description: Write unified Hypothesis PBT, RuleBasedStateMachine protocol tests, GPU differential/CUDA-Graph tests, and opt-in CrossHair @symbolic_verified business contracts.
contract:
  applies_to: [host_model, test_suite]
  handles_stages: [symbolic, property_and_runtime]
  requires: [hypothesis_min_examples, tight_tolerances, leading_trailing_symbolic_asserts]
  forbids: [skipped_tests, loose_tolerances, trivial_contracts, silent_fallback]
---

# Skill: kCuteDSL Unified Testing & Symbolic Contracts

Use this skill when writing tests for a CuTe DSL operator or debugging failures in `symbolic` (CrossHair) or `property_and_runtime` (`pytest` / Hypothesis / GPU differential).

## 1. Hypothesis Property-Based & Stateful Tests
- Use strategies from `kCuteDSL.testing` (`power_of_two_alignment`, `tile_and_problem_dims`, `aligned_1d_shapes`, `matrix_shapes_with_tails`) so every run covers exact multiples, sub-tile shapes, and `±1` tail edges.
- Keep `@settings(max_examples >= 10)` and NEVER use `suppress_health_check` (`KA102`).
- For stateful pipelines (`SmemPipeline`, `SmemWorkspace`, `binding_change`, refill windows), add a `RuleBasedStateMachine` checking protocol invariants across random action sequences.

## 2. Real GPU Differential & CUDA Graph Equivalence
- **Zero fallback policy**: NEVER fabricate CPU-only fake kernel mocks, NEVER silently fall back to CPU execution when a GPU kernel or CuTe DSL call fails, and NEVER hide failures with `pytest.skip()`.
- On CUDA hosts, verify every kernel with `assert_kernel_matches_ref(..., atol=..., rtol=...)` (`atol`/`rtol <= 0.1`, `KA103`) and `assert_graph_capture_matches_eager(...)` on an explicit non-default `CudaStream`.
- Verify `CudaGraphRunner` stale-workspace protection (`binding_change` -> `StaleGraphError` or `auto_recapture=True`) and `SmemArenaLayout.verify_with_z3()` when using dynamic SMEM.

## 3. Opt-In CrossHair `@symbolic_verified` Business Contracts
- Only verify **pure-Python business invariants** (DOF partition disjointness, grid coverage, contact/tile bounds) — never rewrite CuTe DSL hardware primitives in Python.
- Every `@symbolic_verified` function MUST start with leading precondition `assert`(s) and end with genuine postcondition `assert`(s) (`KA101`), otherwise CrossHair silently skips it (`no checkable functions`).
- Run directly:
```bash
uv run python -m crosshair check --analysis_kind=asserts --per_condition_timeout=2 <model_file.py>
```
- When Z3 reports a counterexample, fix the invariant or guard in `Spec`/`IndexModel` rather than weakening assertions.
