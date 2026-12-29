---
name: kcutedsl-arch
description: Enforce complete Design by Contract (DbC) & modular architecture using Tach (tach.toml module/interface boundaries), icontract (@require/@ensure/@invariant + CrossHair Z3), and beartype (@host_contract O(1) runtime types).
contract:
  applies_to: [host_interface, host_spec, host_model, host_workspace]
  handles_stages: [audit]
  requires: [tach_boundaries, host_dbc_contracts]
  forbids: [circular_imports, trivial_contracts]
---

# Skill: Complete Design by Contract & Modular Architecture (`Tach` + `icontract` + `beartype`)

Use this skill whenever designing project-level module boundaries, public package interfaces, or host-layer behavioral & runtime-type contracts.

## The 4-Layer Design-by-Contract (DbC) Stack

1. **Module & Public-Interface Boundary Contracts -> `Tach` (`tach.toml`)**:
   - Declare `[[modules]]` (`path`, `depends_on`, `layer`, `utility`) and `[[interfaces]]` (`expose`, `from`) in `tach.toml`.
   - Enforce with `uv run tach check` (automatically executed inside `uv run kcutedsl check` whenever `tach.toml` exists!).
   - Use `uv run tach sync` to bootstrap/update `tach.toml` on legacy repositories, and `uv run tach show` to visualize the dependency graph.
2. **Host Behavioral Contracts & Inherited Invariants (LSP) -> `icontract` (`kCuteDSL.contracts`)**:
   - Subclass `ContractBase` (wraps `icontract.DBC` + `ABC`) on abstract interfaces such as `PhysicsDomain` so `@invariant`, `@require`, and `@ensure` are **automatically inherited** by every concrete subclass.
   - CrossHair natively verifies `@require`/`@ensure`/`@invariant` with Z3 via `--analysis_kind=asserts,icontract`.
   - Never write trivially-true contracts like `@require(lambda ...: True)` (`KA101`).
3. **Host O(1) Runtime Type Contracts -> `beartype` (`@host_contract`, `@dbc_class`)**:
   - Decorate host boundaries (`contracts.py`, `Workspace` constructors, `AotCompiler`, host APIs) with `@host_contract` (or `@beartype`) to catch dynamic type violations in $O(1)$ time alongside static `basedpyright`.
4. **Device Safety Boundary (`KC303`)**:
   - **NEVER** decorate `@cute.kernel` or `@cute.jit` functions with `@icontract.*`, `@beartype`, or `@host_contract` — runtime decorators break CuTe DSL's MLIR AST tracer and are statically rejected by `KC303`.
   - Keep GPU tensor boundaries zero-overhead using `GMemRead`, `GMemWrite`, `GMemReadWrite`, `GMemAtomicWrite`, `SmemArenaLayout`, `KernelWorkspace`, and `KernelComponent`.

## Quick Commands
```bash
uv run tach check                 # Rust-fast module & public-interface boundary enforcement
uv run tach sync                  # Sync tach.toml on an existing/legacy repository
uv run kcutedsl check             # Unified DbC gate: tach + ruff + basedpyright + lint + CrossHair + pytest + audit
```
