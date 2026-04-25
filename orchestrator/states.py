"""Circadian state machine: explicit phases and legal transitions.

A malformed transition (e.g., Phase A → Phase C without REM) raises
IllegalTransition. The daemon's correctness depends on this enum being
the ONLY path to state mutation.
"""
from __future__ import annotations

from enum import Enum


class Phase(str, Enum):
    IDLE = "idle"
    PHASE_A_AWAKE = "phase_a_awake"
    PHASE_B_REM = "phase_b_rem"
    PHASE_C_DEEP = "phase_c_deep"
    VRAM_AIRLOCK = "vram_airlock"
    ADAPTER_MERGE = "adapter_merge"
    EVAL_GATE = "eval_gate"
    HALTED = "halted"


LEGAL_TRANSITIONS: dict[Phase, set[Phase]] = {
    Phase.IDLE: {Phase.PHASE_A_AWAKE, Phase.HALTED},
    Phase.PHASE_A_AWAKE: {Phase.PHASE_B_REM, Phase.HALTED},
    Phase.PHASE_B_REM: {Phase.VRAM_AIRLOCK, Phase.PHASE_A_AWAKE, Phase.HALTED},
    Phase.VRAM_AIRLOCK: {Phase.PHASE_C_DEEP, Phase.HALTED},
    Phase.PHASE_C_DEEP: {Phase.ADAPTER_MERGE, Phase.HALTED},
    Phase.ADAPTER_MERGE: {Phase.EVAL_GATE, Phase.HALTED},
    Phase.EVAL_GATE: {Phase.PHASE_A_AWAKE, Phase.HALTED},
    Phase.HALTED: set(),
}


class IllegalTransition(RuntimeError):
    pass


def assert_legal(src: Phase, dst: Phase) -> None:
    if dst not in LEGAL_TRANSITIONS[src]:
        raise IllegalTransition(f"{src.value} → {dst.value} not permitted")
