"""Sealed ``LQOCSubBlockSolver`` package for ``moto_cutedsl``."""

from __future__ import annotations

from moto_cutedsl.lqoc.model import (
    CompositeSubBlockSolver,
    LqocBaseState,
    StateMigrator,
    SubBlockSolver,
)

migrate_pmm_to_ipm = StateMigrator.migrate_pmm_to_ipm
migrate_ipm_to_pmm = StateMigrator.migrate_ipm_to_pmm
migrate_subblock_state = StateMigrator.migrate

__all__ = [
    "CompositeSubBlockSolver",
    "LqocBaseState",
    "StateMigrator",
    "SubBlockSolver",
    "migrate_ipm_to_pmm",
    "migrate_pmm_to_ipm",
    "migrate_subblock_state",
]
