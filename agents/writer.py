from __future__ import annotations

from typing import Any, Dict, List

from tools.gemini_client import GeminiClient
from utils.helpers import dedupe_keep_order


class WriterAgent:
    def __init__(self, gemini_client: GeminiClient) -> None:
        self.gemini = gemini_client

    def write_report(self, topic: str, sub_question_results: List[Dict[str, Any]], confidence_score: int) -> Dict[str, Any]:
        prompt = f"""
You are a senior technical writer.
Topic: {topic}
Average confidence score: {confidence_score}
Sub-question results:
{sub_question_results}

Generate a structured report with EXACT section titles:
1. Introduction
2. Key Concepts
3. Detailed Analysis
4. Insights
5. Limitations
6. Conclusion

Rules:
- Mention uncertainty clearly.
- Avoid unsupported claims.
- Be concise but substantive.

Output JSON:
{{
  "summary": "...",
  "sections": [
    {{"title": "Introduction", "content": "..."}},
    {{"title": "Key Concepts", "content": "..."}},
    {{"title": "Detailed Analysis", "content": "..."}},
    {{"title": "Insights", "content": "..."}},
    {{"title": "Limitations", "content": "..."}},
    {{"title": "Conclusion", "content": "..."}}
  ]
}}
"""

        data = self.gemini.generate_json(prompt, default={"summary": "", "sections": []})
        sections = data.get("sections", []) if isinstance(data, dict) else []
        summary = data.get("summary", "") if isinstance(data, dict) else ""

        if not isinstance(sections, list) or len(sections) == 0:
            sections = self._fallback_sections(topic, sub_question_results)
            summary = self._fallback_summary(sub_question_results)

        sources = dedupe_keep_order(
            [source for item in sub_question_results for source in item.get("sources", []) if isinstance(source, str)]
        )

        return {
            "topic": topic,
            "summary": str(summary).strip() or self._fallback_summary(sub_question_results),
            "sections": sections,
            "sources": sources,
            "confidence_score": max(0, min(100, int(confidence_score))),
        }

    def _fallback_summary(self, sub_question_results: List[Dict[str, Any]]) -> str:
        answered = sum(1 for item in sub_question_results if item.get("answer") and item.get("answer") != "Insufficient data")
        total = len(sub_question_results)
        return f"Research completed for {total} sub-questions, with {answered} producing evidence-backed answers."

    def _fallback_sections(self, topic: str, sub_question_results: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        detailed_lines = []
        for idx, item in enumerate(sub_question_results, start=1):
            detailed_lines.append(f"{idx}. {item.get('question', '')}: {item.get('answer', 'Insufficient data')}")

        detailed = "\n".join(detailed_lines) if detailed_lines else "Insufficient data"

        return [
            {"title": "Introduction", "content": f"This report investigates: {topic}."},
            {"title": "Key Concepts", "content": "Key concepts were identified from web and retrieved documents."},
            {"title": "Detailed Analysis", "content": detailed},
            {"title": "Insights", "content": "Patterns were derived from cross-question synthesis where evidence was available."},
            {"title": "Limitations", "content": "Some sub-questions may have insufficient data due to weak or missing evidence."},
            {"title": "Conclusion", "content": "The report should be treated as evidence-bound and updated when new sources are added."},
        ]
