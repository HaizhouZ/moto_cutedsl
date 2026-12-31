# AKO4ALL Iterations — `moto_cutedsl`

| Label | Kernel / Change | `RUNTIME` (ms) | `HZ` | `NODES` | `REL_ERR` | `SYNCS` | `CORRECT` | Notes |
|---|---|---:|---:|---:|---:|---:|---|---|
| `baseline` | `FlatBcrSchurKernel` (`block=256`, `inv_d` reuse in `ldlt_l_flat`) + `FlatBcrRhsFwdKernel` (pure parallel matvec, zero `tidx==0`) + `SymmetricLdltKernel` root (`ir=1`) | `~0.60` | `~1656` | `71` | `~8.46e-14` | `0` | `True` | Go2 Full-Body (`B=2, M=101, nx=36, ir=1`) via `MegakernelRunner` |
