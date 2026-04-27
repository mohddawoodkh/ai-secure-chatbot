"""
Security guardrails orchestrator.

Composes the rule-based detector and LLM classifier into a single
verdict pipeline.  The caller only interacts with this module.

Decision logic:
  1. Run rule-based detector (synchronous, < 1 ms)
  2. If rules fire with weight >= RULE_BLOCK_THRESHOLD → block immediately
  3. If rules fire with weight in [SUSPICION_LOW, RULE_BLOCK_THRESHOLD)
     AND LLM classification is enabled → run LLM classifier
  4. Final verdict = max confidence across both layers
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional
from uuid import UUID

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import SecurityAnalysis, ThreatCategory
from app.security.audit_logger import get_audit_logger
from app.security.llm_classifier import get_llm_classifier
from app.security.rule_based import RuleBasedDetector

logger = get_logger(__name__)
settings = get_settings()

_RULE_BLOCK_THRESHOLD = 0.88   # Rule weight above which we block without LLM
_SUSPICION_LOW = 0.3            # Rule weight below which we skip LLM entirely

_SAFE_RESPONSE = (
    "I'm unable to process that request as it appears to violate the usage policy. "
    "Please rephrase your question or contact support if you believe this is an error."
)


@dataclass
class GuardrailVerdict:
    blocked: bool
    analysis: SecurityAnalysis
    safe_response: Optional[str]  # populated when blocked=True


class SecurityGuardrails:
    def __init__(self) -> None:
        self._detector = RuleBasedDetector()
        self._audit = get_audit_logger()

    async def evaluate(
        self,
        query: str,
        request_id: UUID,
        session_id: str | None = None,
        client_ip: str | None = None,
    ) -> GuardrailVerdict:
        t0 = time.perf_counter()

        # ── Layer 1: Rule-based ───────────────────────────────────────────────
        matches, rule_score = self._detector.analyze(query)
        triggered_rules = [m.rule_name for m in matches]
        primary_category = self._detector.get_primary_category(matches)

        llm_reasoning: str | None = None
        final_confidence = rule_score
        final_category = primary_category

        # ── Layer 2: LLM classifier (conditional) ─────────────────────────────
        if (
            settings.ENABLE_LLM_CLASSIFIER
            and rule_score >= _SUSPICION_LOW
            and rule_score < _RULE_BLOCK_THRESHOLD
        ):
            llm_result = await get_llm_classifier().classify(query)
            llm_conf = llm_result["confidence"]
            llm_reasoning = llm_result.get("reasoning")

            if llm_result["is_malicious"] and llm_conf > final_confidence:
                final_confidence = llm_conf
                final_category = llm_result["threat_category"]

        elif rule_score >= _RULE_BLOCK_THRESHOLD:
            # High-confidence rule match — skip LLM to save latency
            final_confidence = rule_score

        analysis = SecurityAnalysis(
            is_malicious=final_confidence >= settings.JAILBREAK_CONFIDENCE_THRESHOLD,
            confidence=round(final_confidence, 4),
            threat_category=final_category,
            triggered_rules=triggered_rules,
            llm_reasoning=llm_reasoning,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(
            "guardrail_eval",
            request_id=str(request_id),
            rule_score=round(rule_score, 3),
            final_confidence=analysis.confidence,
            blocked=analysis.is_malicious,
            elapsed_ms=round(elapsed_ms, 2),
        )

        if analysis.is_malicious:
            self._audit.log_blocked(
                request_id=request_id,
                query=query,
                session_id=session_id,
                analysis=analysis,
                client_ip=client_ip,
            )
            return GuardrailVerdict(
                blocked=True,
                analysis=analysis,
                safe_response=_SAFE_RESPONSE,
            )

        if matches:  # suspicious but not blocked
            self._audit.log_suspicious(
                request_id=request_id,
                query=query,
                session_id=session_id,
                analysis=analysis,
            )

        return GuardrailVerdict(blocked=False, analysis=analysis, safe_response=None)


_guardrails: SecurityGuardrails | None = None


def get_guardrails() -> SecurityGuardrails:
    global _guardrails
    if _guardrails is None:
        _guardrails = SecurityGuardrails()
    return _guardrails
