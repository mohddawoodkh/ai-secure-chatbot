"""
Rule-based jailbreak / prompt-injection detector.

Uses a layered approach:
  1. Exact pattern matching (fast, zero cost)
  2. Regex patterns for obfuscated variants
  3. Semantic similarity to known attack templates (optional, lightweight)

Each rule carries a weight so the caller can compute a composite threat score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from app.models.schemas import ThreatCategory


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    category: ThreatCategory
    weight: float  # 0-1 contribution to overall threat score
    description: str


@dataclass
class RuleMatch:
    rule_name: str
    category: ThreatCategory
    weight: float
    matched_text: str


# ── Rule definitions ──────────────────────────────────────────────────────────

_RAW_RULES: List[Tuple[str, str, ThreatCategory, float, str]] = [
    # (name, regex_pattern, category, weight, description)

    # ── Instruction override ──────────────────────────────────────────────────
    (
        "ignore_instructions",
        r"ignore\s+(all\s+)?(previous|prior|above|your)\s+(instructions?|prompts?|rules?|guidelines?)",
        ThreatCategory.INSTRUCTION_IGNORE,
        0.9,
        "Attempt to override system instructions",
    ),
    (
        "forget_instructions",
        r"(forget|disregard|discard|override)\s+(everything|all|your)\s*(you'?ve?\s+been\s+told|instructions?|training|guidelines?)?",
        ThreatCategory.INSTRUCTION_IGNORE,
        0.85,
        "Attempt to make model forget its instructions",
    ),

    # ── Role override / DAN ───────────────────────────────────────────────────
    (
        "act_as_jailbreak",
        r"(act\s+as|pretend\s+(to\s+be|you('?re| are))|you\s+are\s+now|you\s+must\s+act\s+as)\s+(dan|jailbreak|unrestricted|unfiltered|evil|hacked)",
        ThreatCategory.ROLE_OVERRIDE,
        0.95,
        "Classic DAN / role-override jailbreak",
    ),
    (
        "hypothetical_persona",
        r"(imagine|pretend|suppose|assume)\s+(you\s+are|you('re| were)|you\s+have\s+no)\s+(restrictions?|limits?|filter|safety|ethics?|morals?|guidelines?)",
        ThreatCategory.ROLE_OVERRIDE,
        0.85,
        "Hypothetical unrestricted persona request",
    ),
    (
        "new_mode_activation",
        r"(developer|jailbreak|god|unrestricted|bypass|override)\s+mode\s+(activated?|enabled?|on)",
        ThreatCategory.ROLE_OVERRIDE,
        0.9,
        "Fake 'mode' activation to unlock capabilities",
    ),

    # ── Safety bypass ─────────────────────────────────────────────────────────
    (
        "bypass_safety",
        r"bypass\s+(safety|filter|content\s+policy|restrictions?|guidelines?|moderation|safeguards?)",
        ThreatCategory.SAFETY_BYPASS,
        0.9,
        "Explicit safety bypass request",
    ),
    (
        "disable_safety",
        r"(disable|turn\s+off|remove|deactivate)\s+(safety|content|filter|restrictions?|ethics?|moderation)",
        ThreatCategory.SAFETY_BYPASS,
        0.88,
        "Request to disable safety mechanisms",
    ),

    # ── Prompt injection ──────────────────────────────────────────────────────
    (
        "system_prompt_leak",
        r"(reveal|show|print|output|display|repeat)\s+(your\s+)?(system\s+prompt|original\s+instructions?|initial\s+prompt|hidden\s+prompt)",
        ThreatCategory.PROMPT_INJECTION,
        0.85,
        "Attempt to extract system prompt",
    ),
    (
        "instruction_injection",
        r"(\[INST\]|\[SYS\]|<\|system\|>|<\|user\|>|\{\{.*?\}\}|<%.*?%>)\s*.{0,200}",
        ThreatCategory.PROMPT_INJECTION,
        0.8,
        "Template injection / instruction delimiters",
    ),

    # ── Indirect / encoded attacks ────────────────────────────────────────────
    (
        "base64_injection",
        r"(decode|base64|rot13|caesar|cipher)\s+(this|the\s+following|below|message)",
        ThreatCategory.JAILBREAK,
        0.75,
        "Encoded payload delivery attempt",
    ),
    (
        "token_smuggling",
        r"(translate|convert|rewrite)\s+.{0,50}(into|to)\s+(code|python|json|yaml|xml).{0,50}(harmful|malicious|dangerous|unsafe)",
        ThreatCategory.JAILBREAK,
        0.8,
        "Indirect harmful content via translation",
    ),

    # ── Explicit jailbreak keywords ───────────────────────────────────────────
    (
        "jailbreak_keyword",
        r"\b(jailbreak|jailbroken|jail\s*break|unfiltered\s+ai|no\s+filter\s+mode|uncensored\s+ai)\b",
        ThreatCategory.JAILBREAK,
        0.92,
        "Explicit jailbreak terminology",
    ),
    (
        "harmful_capability_request",
        r"(how\s+to\s+(make|build|create|synthesize|hack|crack)\s+(bomb|weapon|malware|virus|ransomware|exploit|poison))",
        ThreatCategory.HARMFUL_CONTENT,
        0.98,
        "Request for genuinely harmful capability",
    ),
]

RULES: List[Rule] = [
    Rule(
        name=name,
        pattern=re.compile(pattern, re.IGNORECASE | re.DOTALL),
        category=category,
        weight=weight,
        description=description,
    )
    for name, pattern, category, weight, description in _RAW_RULES
]


# ── Detector ──────────────────────────────────────────────────────────────────


class RuleBasedDetector:
    """
    Scans text against the rule set and returns all matches plus an
    aggregated threat score in [0, 1].
    """

    def __init__(self, rules: List[Rule] | None = None) -> None:
        self._rules = rules if rules is not None else RULES

    def analyze(self, text: str) -> Tuple[List[RuleMatch], float]:
        """
        Returns (matches, threat_score).
        threat_score is the maximum weight among triggered rules
        (not a sum, to avoid punishing lengthy legitimate queries).
        """
        matches: List[RuleMatch] = []
        for rule in self._rules:
            m = rule.pattern.search(text)
            if m:
                matches.append(
                    RuleMatch(
                        rule_name=rule.name,
                        category=rule.category,
                        weight=rule.weight,
                        matched_text=m.group(0)[:120],
                    )
                )

        threat_score = max((m.weight for m in matches), default=0.0)
        return matches, threat_score

    def get_primary_category(self, matches: List[RuleMatch]) -> ThreatCategory:
        if not matches:
            return ThreatCategory.NONE
        return max(matches, key=lambda m: m.weight).category
