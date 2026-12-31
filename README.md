# `moto_cutedsl`

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-blue.svg)](LICENSE)

Agentic-optimized trajectory optimizer collection based on **`kCuteDSL`** with a 100% sealed `src/moto_cutedsl` package (`enforced_modules = ["src/moto_cutedsl"]`), directed-graph `ProblemFormulation` / heterogeneous `OCPGraph` (cycles and nesting allowed), orthogonal `ConstraintHandlingSpec` presets (`.nullspace_ipm()`, `.pmm()`, `.implicit_pdipm()`, `.piqp()`), unified `ParamUpdate` (`BarrierUpdate`, `ProximalParamUpdate`, `PmmParamUpdate`, `PiqpParamUpdate`), fused FP64 `SymmetricLdltKernel` (`n <= 64`), shared `O(log T)` `ParallelAffineScan`, polymorphic `BCE`/`Hybrid` residual fusion (`1.569 ms` end-to-end `T=256` on RTX 4090 `CudaGraphRunner`, `syncs == 0`), `CompiledStageFunc` hot-path guard, out-of-the-box `ScheduleDefaults` + `ScheduleAutotuner`, PMM-backed IPOPT Sec. 3.3 `FeasibilityRestorationPhase`, single generic `SubBlockSolver`, and single unified `LqOptimizer`.

## Quick Start (Declarative, Zero Config)

```python
from moto_cutedsl import OCPBuilder
from moto_cutedsl.solver import LqOptimizer
from moto_cutedsl.symbolic import SymbolicEdgeConstraint

ocp = OCPBuilder("go2_gait", batch_size=4)
x_st = ocp.sym("x_stance", 12)
u_st = ocp.sym("u_stance", 12)
x_fl = ocp.sym("x_flight", 12)

n0 = ocp.add_node("stance", state=x_st, input=u_st, vars=(x_st, u_st))
n1 = ocp.add_node("flight", state=x_fl, input=0, vars=(x_fl,))
eq = SymbolicEdgeConstraint(lambda x_k, x_next: x_next - x_k)  # dims inferred
formulation = ocp.add_edge(n0, n1, eq).build()

result = LqOptimizer(spec, formulation, backend=backend, autotune=True).solve()
state = ocp.node_state_view(n0, flat_solution)
x_val, u_val = state[x_st], state[u_st]
```

## Documentation

- User Guide: [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- Auto-generated API Reference: [docs/API.md](docs/API.md)
- Architecture & Mermaid Workflow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Unified Scheduling & Persistence Design: [docs/SCHEDULING_DESIGN.md](docs/SCHEDULING_DESIGN.md)
- Governance & Domain Rules: [AGENTS.md](AGENTS.md)

## Quick Verification

```bash
uv run --no-sync kcutedsl check --strict-ci
```

## Attribution

The minimal pure-Python CasADi `SXFunction` → `SerialProgram` / `LevelPlan` extractor in [`src/moto_cutedsl/symbolic/_vendor_cusadi2/`](src/moto_cutedsl/symbolic/_vendor_cusadi2/NOTICE.md) is vendored from [`johnviljoen/cusadi2`](https://github.com/johnviljoen/cusadi2) (commit `2c54db97d4f64263601cc157060e77724b26faa3`) under the [MIT License](src/moto_cutedsl/symbolic/_vendor_cusadi2/LICENSE).

The agentic kernel optimization harness under [`tools/ako/`](tools/ako/LICENSE) is adapted from [`TongmingLAIC/AKO4ALL`](https://github.com/TongmingLAIC/AKO4ALL) under the [MIT License](tools/ako/LICENSE).

## License

Licensed under [MITNC-1.1](LICENSE).
