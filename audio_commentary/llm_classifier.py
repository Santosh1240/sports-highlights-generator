"""LLM-based cricket commentary classifier using Gemini Flash API.

Uses a small, fast LLM to semantically classify cricket commentary
into event types (SIX, FOUR, WICKET, NONE) instead of brittle keyword matching.
Falls back to an enhanced keyword classifier when the API is unavailable.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from utils.logger import build_logger

logger = build_logger("llm_classifier")

# ---------------------------------------------------------------------------
# Gemini Flash API integration
# ---------------------------------------------------------------------------

try:
    from google import genai
except ImportError:
    genai = None

_CLASSIFICATION_PROMPT = (
    "You are a cricket match event classifier. "
    "Given a line of commentary, classify the event into exactly one category.\n\n"
    "Categories:\n"
    "- SIX: The batsman hit a six (ball cleared/went over the boundary without bouncing)\n"
    "- FOUR: The batsman hit a four (ball reached the boundary along the ground or bounced over)\n"
    "- WICKET: A batsman got out (bowled, caught, lbw, run out, stumped, etc.)\n"
    "- NONE: No scoring event or wicket happened (dot ball, single, double, general talk)\n\n"
    "IMPORTANT: Only classify as SIX/FOUR/WICKET if the event is ACTUALLY happening right now. "
    "If the commentator is discussing a past event, a replay, or a hypothetical, classify as NONE.\n\n"
    "Reply with ONLY a JSON object, no other text:\n"
    '{{"event": "<SIX|FOUR|WICKET|NONE>", "confidence": <0.0-1.0>}}\n\n'
    'Commentary: "{text}"'
)


@dataclass
class ClassificationResult:
    """Result of commentary classification."""
    event: str  # SIX, FOUR, WICKET, or NONE
    confidence: float
    source: str  # "llm" or "keyword_fallback"


class LLMCommentaryClassifier:
    """Classifies cricket commentary using Gemini Flash with keyword fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.0-flash",
        timeout_seconds: float = 1.5,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.model_name = model_name
        self._client = None
        self._api_available = False

        resolved_key = api_key or os.getenv("LLM_API_KEY", "")
        if resolved_key and genai is not None:
            try:
                self._client = genai.Client(api_key=resolved_key)
                self._api_available = True
                logger.info("Gemini Flash classifier initialized (model=%s)", model_name)
            except Exception as exc:
                logger.warning("Failed to init Gemini client: %s — using keyword fallback", exc)
        else:
            if genai is None:
                logger.warning("google-genai not installed — using keyword fallback only")
            else:
                logger.warning("No LLM_API_KEY set — using keyword fallback only")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, text: str) -> ClassificationResult:
        """Classify commentary text into a cricket event type.

        Tries the LLM first, falls back to enhanced keywords on failure.
        """
        if not text or not text.strip():
            return ClassificationResult(event="NONE", confidence=0.0, source="empty")

        normalized = self._normalize(text)

        # Pre-filter negation and replay patterns for both LLM and keyword fallbacks.
        negation_patterns = [
            r"almost a six",
            r"nearly a six",
            r"not out",
            r"no four",
            r"not a four",
            r"not a six",
            r"could have been four",
            r"would have been four",
            r"would have been six",
        ]
        replay_patterns = [
            r"\breplay\b",
            r"\bre showing\b",
            r"\bone more look\b",
            r"\blet s look again\b",
        ]

        for pat in negation_patterns:
            if re.search(pat, normalized):
                logger.info("Negation pattern matched, classifying as NONE: %s", text)
                return ClassificationResult(event="NONE", confidence=1.0, source="pre_filter_negation")

        for pat in replay_patterns:
            if re.search(pat, normalized):
                logger.info("Replay pattern matched, classifying as NONE: %s", text)
                return ClassificationResult(event="NONE", confidence=1.0, source="pre_filter_replay")

        # Try LLM first
        if self._api_available:
            result = self._classify_with_llm(normalized)
            if result is not None:
                return result

        # Fallback to enhanced keyword classifier
        return self._classify_with_keywords(normalized)

    # ------------------------------------------------------------------
    # LLM classification
    # ------------------------------------------------------------------

    def _classify_with_llm(self, text: str) -> Optional[ClassificationResult]:
        """Send text to Gemini Flash for classification."""
        prompt = _CLASSIFICATION_PROMPT.format(text=text)
        try:
            start = time.monotonic()
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={
                    "temperature": 0.0,
                    "max_output_tokens": 60,
                },
            )
            elapsed = time.monotonic() - start
            raw = response.text.strip()
            logger.info("LLM response in %.2fs: %s", elapsed, raw)

            parsed = self._parse_llm_response(raw)
            if parsed:
                return parsed

            logger.warning("Failed to parse LLM response: %s", raw)
            return None

        except Exception as exc:
            logger.warning("LLM API call failed: %s — falling back to keywords", exc)
            return None

    def _parse_llm_response(self, raw: str) -> Optional[ClassificationResult]:
        """Parse JSON response from the LLM."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to extract JSON from text
            match = re.search(r'\{[^}]+\}', cleaned)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    return None
            else:
                return None

        event = str(data.get("event", "NONE")).upper()
        confidence = float(data.get("confidence", 0.0))

        if event not in ("SIX", "FOUR", "WICKET", "NONE"):
            return None

        return ClassificationResult(event=event, confidence=confidence, source="llm")

    # ------------------------------------------------------------------
    # Enhanced keyword fallback
    # ------------------------------------------------------------------

    def _classify_with_keywords(self, text: str) -> ClassificationResult:
        """Enhanced keyword/phrase classifier as fallback.

        Goes well beyond single-word matching by using cricket commentary
        idioms and phrases that strongly indicate events.
        """
        # --- SIX patterns (high confidence phrases first) ---
        six_strong = [
            r"(?:that s|that is|it s|its) a six",
            r"six(?:er)?(?:\s|!|$)",
            r"gone (?:all )?the (?:whole )?way",
            r"into the (?:stands?|crowd|second tier|third tier)",
            r"out of the (?:ground|park|stadium)",
            r"(?:huge|massive|big|enormous|monster) (?:hit|shot|six)",
            r"maximum",
            r"sailed (?:over|into)",
            r"deposited (?:into|over)",
            r"over the (?:boundary|rope|fence|long[\s-]?on|long[\s-]?off|midwicket)",
            r"(?:landed|lands) in the (?:stands|crowd)",
            r"(?:flat|high) into the (?:stands|crowd)",
            r"(?:clears?|cleared) the (?:boundary|rope|fence)",
        ]
        six_weak = [
            r"\bsix\b",
        ]

        # --- FOUR patterns ---
        four_strong = [
            r"(?:that s|that is|it s|its) a (?:four|boundary)",
            r"(?:races?|racing) (?:away|to the (?:fence|boundary|rope))",
            r"to the (?:boundary|fence|rope)",
            r"(?:through|past|pierced?) the (?:gap|field|ring|covers?)",
            r"along the (?:ground|carpet) to the (?:fence|boundary)",
            r"(?:finds?|found) the (?:boundary|fence|gap)",
            r"(?:beats?|beaten?) the (?:fielder|field|man)",
            r"(?:four|boundary) (?:more|again|runs?)",
            r"(?:square cut|cover drive|pull(?:ed)?|hook(?:ed)?|sweep) for (?:a )?four",
            r"(?:driven|hit|pushed|cut|flicked|swept|pulled|hooked) (?:to|for|through).*(?:four|boundary)",
            r"no one (?:can|could) (?:stop|catch|reach) (?:that|it)",
        ]
        four_weak = [
            r"\bfour\b",
            r"\bboundary\b",
        ]

        # --- WICKET patterns ---
        wicket_strong = [
            r"(?:he s|he is|she s|she is) (?:gone|out|departed|walking back)",
            r"(?:that s|that is) out",
            r"(?:clean(?:ly)? )?bowled(?: him| her)?",
            r"(?:caught|taken) (?:by|at|behind|in the)",
            r"(?:caught and bowled|c(?:\s)?&(?:\s)?b)",
            r"(?:given|declared|adjudged) (?:out|lbw)",
            r"\blbw\b",
            r"(?:run out|stumped|hit wicket|mankad)",
            r"(?:edge(?:d)?|nick(?:ed)?) (?:and|to) (?:taken|caught|the keeper|slip)",
            r"(?:great|brilliant|stunning|fantastic|spectacular) catch",
            r"(?:takes?|took) the wicket",
            r"(?:walks?|walking) back (?:to the|pavilion|dressing)",
            r"\btimber\b",
            r"(?:middle stump|off stump|leg stump) (?:out of|knocked|flying|goes|gone|cartwheels?)",
            r"(?:castle(?:d)?|demolished|destroyed|uprooted|rattled|shattered) (?:the|his|her)? ?(?:stumps?|wicket)?",
            r"(?:breakthrough|big wicket|huge wicket|important wicket)",
            r"(?:plumb|dead|stone dead) (?:in front|lbw)",
        ]
        wicket_weak = [
            r"\bout\b",
            r"\bbowled\b",
            r"\bcaught\b",
            r"\bwicket\b",
        ]

        # Check strong patterns first (higher confidence)
        for pat in six_strong:
            if re.search(pat, text):
                return ClassificationResult(event="SIX", confidence=0.80, source="keyword_fallback")
        for pat in four_strong:
            if re.search(pat, text):
                return ClassificationResult(event="FOUR", confidence=0.78, source="keyword_fallback")
        for pat in wicket_strong:
            if re.search(pat, text):
                return ClassificationResult(event="WICKET", confidence=0.82, source="keyword_fallback")

        # Check weak patterns (lower confidence)
        for pat in six_weak:
            if re.search(pat, text):
                return ClassificationResult(event="SIX", confidence=0.55, source="keyword_fallback")
        for pat in four_weak:
            if re.search(pat, text):
                return ClassificationResult(event="FOUR", confidence=0.52, source="keyword_fallback")
        for pat in wicket_weak:
            if re.search(pat, text):
                return ClassificationResult(event="WICKET", confidence=0.50, source="keyword_fallback")

        return ClassificationResult(event="NONE", confidence=0.0, source="keyword_fallback")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text
