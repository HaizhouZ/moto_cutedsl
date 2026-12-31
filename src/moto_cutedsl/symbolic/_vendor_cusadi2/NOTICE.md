# NOTICE — Vendored `cusadi2` Frontend Subset

This directory contains a minimal pure-Python subset vendored from:

- **Upstream Repository**: https://github.com/johnviljoen/cusadi2
- **Upstream Commit SHA**: `2c54db97d4f64263601cc157060e77724b26faa3`
- **Upstream Version**: `0.3.0`
- **License**: MIT License (verbatim copy in [LICENSE](LICENSE), Copyright (c) 2012-2024 Se Hwan Jeon and others)

## Vendored Files
- `LICENSE`: verbatim copy of upstream `LICENSE.txt`.
- `model.py`: minimal `SerialProgram`, `LevelPlan`, `extract_serial_program`, and `extract_level_plan` logic adapted from upstream `cusadi2/dag.py` and `cusadi2/ops.py` (no C++/CUDA/CMake/JAX/NVCC code).

## Modifications
- Wrapped `extract_serial_program` and `extract_level_plan` inside `Cusadi2VendorFrontend(ContractBase)` to comply with `moto_cutedsl` sealed-module (`enforced_modules = ["src/moto_cutedsl"]`) and strict `basedpyright` rules.
- Removed unused host I/O, `numpy`, `OP_LOAD`, and native CUDA runtime loader code.
