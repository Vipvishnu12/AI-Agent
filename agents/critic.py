from __future__ import annotations

from typing import Any, Dict, List

from tools.gemini_client import GeminiClient


class CriticAgent:
    def __init__(self, gemini_client: GeminiClient) -> None:
        self.gemini = gemini_client

    def evaluate(self, question: str, answer: str, sources: List[str]) -> Dict[str, Any]:
        source_count = len([s for s in sources if s.strip()])

        prompt = f"""
You are a strict research critic.
Question: {question}
Answer: {answer}
Sources: {sources}

Evaluate for:
1) Evidence support
2) Internal consistency
3) Clarity and uncertainty communication

Output JSON:
{{
  "confidence_score": 0,
  "issues": ["..."],
  "validated_answer": "..."
}}

Rules:
- Confidence between 0 and 100.
- Lower confidence if sources are weak or absent.
- If unsupported, explicitly mention missing evidence.
"""

        data = self.gemini.generate_json(
            prompt,
            default={
                "confidence_score": 35 if source_count == 0 else 60,
                "issues": ["Automatic fallback evaluation due to validation failure."],
                "validated_answer": answer or "Insufficient data",
            },
        )

        if not isinstance(data, dict):
            data = {}

        confidence = data.get("confidence_score", 35 if source_count == 0 else 60)
        if not isinstance(confidence, int):
            try:
                confidence = int(confidence)
            except Exception:  # noqa: BLE001
                confidence = 35 if source_count == 0 else 60

        confidence = max(0, min(100, confidence))
        issues = data.get("issues", [])
        if not isinstance(issues, list):
            issues = [str(issues)]
        issues = [str(item) for item in issues if str(item).strip()]

        validated_answer = str(data.get("validated_answer", answer or "Insufficient data")).strip()
        if not validated_answer:
            validated_answer = "Insufficient data"

        if source_count == 0 and confidence > 55:
            confidence = 55
            issues.append("No sources provided; confidence adjusted downward.")

        return {
            "confidence_score": confidence,
            "issues": issues,
            "validated_answer": validated_answer,
        }
