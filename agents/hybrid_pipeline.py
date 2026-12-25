"""Two-Tier Hybrid ML + Agentic AI SecOps Pipeline.

Explicit Gating Rule:
- Tier-1 ML computes `(p_benign, p_anomaly)`.
- If Tier-1 predicts `benign` AND `p_benign >= confidence_threshold` (default 0.85),
  short-circuit locally (zero LLM call).
- Otherwise (predicted attack OR uncertain `p_benign < threshold`), escalate to Tier-2
  Google ADK Agent for semantic RCA, MITRE mapping, and verified Ansible remediation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from agents.baseline_ml import MLPrediction, Tier1MLRouter
from agents.secops_agent import AgentCallOutcome, SecOpsRCAAgent
from data.schema import TelemetryEvent


@dataclass
class HybridDecision:
    event_id: str
    is_anomaly: bool
    attack_category: str
    mitre_technique: str
    escalated_to_llm: bool
    tier1_pred: MLPrediction
    tier2_outcome: AgentCallOutcome | None
    total_latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class HybridSecOpsPipeline:
    """Two-Tier ML-gated Agentic SecOps pipeline."""

    def __init__(
        self,
        tier1: Tier1MLRouter,
        tier2: SecOpsRCAAgent,
        confidence_threshold: float = 0.85,
    ):
        if not (0.0 < confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be in (0.0, 1.0].")
        self.tier1 = tier1
        self.tier2 = tier2
        self.confidence_threshold = confidence_threshold

    def should_escalate(self, tier1_pred: MLPrediction) -> bool:
        """Escalate every suspected attack OR low-confidence benign event to Tier-2."""
        if tier1_pred.is_anomaly:
            return True
        return tier1_pred.p_benign < self.confidence_threshold

    def process(self, event: TelemetryEvent) -> HybridDecision:
        t0 = time.perf_counter()
        tier1_pred = self.tier1.predict_event(event)

        if not self.should_escalate(tier1_pred):
            total_ms = (time.perf_counter() - t0) * 1000.0
            return HybridDecision(
                event_id=event.event_id,
                is_anomaly=False,
                attack_category="benign",
                mitre_technique="NONE",
                escalated_to_llm=False,
                tier1_pred=tier1_pred,
                tier2_outcome=None,
                total_latency_ms=total_ms,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
            )

        tier2_outcome = self.tier2.analyze(event)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return HybridDecision(
            event_id=event.event_id,
            is_anomaly=tier2_outcome.response.is_anomaly,
            attack_category=tier2_outcome.response.attack_category,
            mitre_technique=tier2_outcome.response.mitre_technique,
            escalated_to_llm=True,
            tier1_pred=tier1_pred,
            tier2_outcome=tier2_outcome,
            total_latency_ms=total_ms,
            input_tokens=tier2_outcome.input_tokens,
            output_tokens=tier2_outcome.output_tokens,
            estimated_cost_usd=tier2_outcome.estimated_cost_usd,
        )
