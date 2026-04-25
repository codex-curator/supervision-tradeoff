"""Circadian daemon: drives generation cycles on a single L4, orchestrated from Katana Edge.

Responsibilities
----------------
- Transition between Phase A (vLLM serve), Phase B (Densification), Phase C (Unsloth QLoRA)
- Wake/sleep the L4 VM via gcloud (only pay for GPU when doing compute)
- VRAM airlock: verify clean GPU state BEFORE loading the next engine
- CogBench tripwire: >5% cognitive fingerprint drop halts the loop

Not implemented yet
-------------------
- Actual gcloud invocations (requires service account + explicit approval)
- vLLM / Unsloth subprocess management
- NEST schema-dependent Phase B handoff (pending reasoning_nest_schema.json)

This is the skeleton. Hooks are marked TODO(phase1).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from .states import Phase, assert_legal

log = logging.getLogger(__name__)


@dataclass
class GenerationRecord:
    gen: int
    started_at: datetime
    current_phase: Phase = Phase.IDLE
    adapter_version: str | None = None
    halted_reason: str | None = None
    events: list[dict] = field(default_factory=list)

    def log_event(self, kind: str, **data) -> None:
        self.events.append({"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **data})


class VMController(Protocol):
    def wake(self) -> None: ...
    def sleep(self) -> None: ...
    def is_running(self) -> bool: ...


class VRAMProbe(Protocol):
    def allocated_bytes(self) -> int: ...


class CognitiveFingerprint(Protocol):
    def score(self, adapter_version: str) -> dict[str, float]: ...
    def delta_vs_baseline(self, scores: dict[str, float]) -> float: ...


@dataclass
class CircadianDaemon:
    vm: VMController
    vram: VRAMProbe
    fingerprint: CognitiveFingerprint
    vram_drain_threshold_bytes: int = 1 * 1024**3  # 1 GiB residual ceiling
    cogbench_tripwire_pct: float = 0.05            # halt if cultural depth drops >5%
    current: GenerationRecord | None = None

    def transition(self, dst: Phase) -> None:
        assert self.current is not None, "no active generation"
        src = self.current.current_phase
        assert_legal(src, dst)
        log.info("transition %s → %s (gen %d)", src.value, dst.value, self.current.gen)
        self.current.current_phase = dst
        self.current.log_event("transition", src=src.value, dst=dst.value)

    def start_generation(self, gen: int) -> None:
        self.current = GenerationRecord(gen=gen, started_at=datetime.now(timezone.utc))
        self.transition(Phase.PHASE_A_AWAKE)

    def enter_rem(self) -> None:
        """Phase A → B. vLLM still loaded, but user traffic is cut off."""
        self.transition(Phase.PHASE_B_REM)
        # TODO(phase1): dispatch today's sparse log batch to dual_oracle.densify()

    def enter_airlock(self) -> None:
        """Phase B → VRAM airlock. Kills vLLM and verifies GPU drain."""
        self.transition(Phase.VRAM_AIRLOCK)
        # TODO(phase1): send SIGTERM to vLLM subprocess, await exit, then poll VRAM
        residual = self.vram.allocated_bytes()
        if residual > self.vram_drain_threshold_bytes:
            self.halt(f"vram_drain_failed: {residual:,} bytes still allocated")
            return

    def enter_deep_sleep(self) -> None:
        """VRAM airlock → Phase C. Unsloth QLoRA training on today's dense reflections."""
        self.transition(Phase.PHASE_C_DEEP)
        # TODO(phase1): spawn training/unsloth_sft.py subprocess, stream logs

    def merge_adapter(self, version: str) -> None:
        self.transition(Phase.ADAPTER_MERGE)
        assert self.current is not None
        self.current.adapter_version = version
        # TODO(phase1): merge LoRA into base, write to gs://.../adapters/{version}/

    def evaluate_and_gate(self) -> bool:
        """Returns True if gen passes CogBench tripwire; False means HALT."""
        self.transition(Phase.EVAL_GATE)
        assert self.current is not None and self.current.adapter_version is not None
        scores = self.fingerprint.score(self.current.adapter_version)
        delta = self.fingerprint.delta_vs_baseline(scores)
        self.current.log_event("eval", scores=scores, delta=delta)
        if delta < -self.cogbench_tripwire_pct:
            self.halt(f"cogbench_tripwire: Δ={delta:.3f} below -{self.cogbench_tripwire_pct}")
            return False
        return True

    def halt(self, reason: str) -> None:
        log.error("HALT: %s", reason)
        if self.current is not None:
            self.current.halted_reason = reason
            self.current.current_phase = Phase.HALTED
            self.current.log_event("halt", reason=reason)
        # TODO(phase1): sleep the VM, notify Tad via Slack/email, leave artifact for inspection
