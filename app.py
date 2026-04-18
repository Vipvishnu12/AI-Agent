from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

from agents.critic import CriticAgent
from agents.planner import PlannerAgent
from agents.researcher import ResearchAgent
from agents.writer import WriterAgent
from db.db import ResearchDB
from tools.gemini_client import GeminiClient
from tools.rag import RAGStore
from tools.web_search import WebSearchTool
from utils.helpers import dedupe_keep_order


load_dotenv()


@dataclass
class SubQuestionResult:
    question: str
    answer: str
    key_facts: List[str]
    sources: List[str]
    confidence_score: int
    critic_issues: List[str]


@st.cache_resource
def build_runtime() -> Dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY") or "AIzaSyBkhplrmTbp6vEu-hfNzWwPkhFlMTSXOis"
    gemini = GeminiClient(api_key=api_key, model_name="gemini-pro")
    planner = PlannerAgent(gemini)
    web_search = WebSearchTool()
    rag_store = RAGStore()
    researcher = ResearchAgent(gemini, web_search, rag_store)
    critic = CriticAgent(gemini)
    writer = WriterAgent(gemini)
    db = ResearchDB(database_url=os.getenv("DATABASE_URL"))
    db.initialize()

    return {
        "planner": planner,
        "researcher": researcher,
        "critic": critic,
        "writer": writer,
        "rag": rag_store,
        "db": db,
    }


def load_uploaded_documents(uploaded_files: List[Any]) -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    for file in uploaded_files:
        try:
            content = file.read().decode("utf-8", errors="ignore")
            if content.strip():
                docs.append({"source": file.name, "text": content})
        except Exception:  # noqa: BLE001
            continue
    return docs


def render_report(topic: str, report: Dict[str, Any], sub_results: List[SubQuestionResult]) -> None:
    st.subheader("Sub-questions")
    for idx, item in enumerate(sub_results, start=1):
        with st.expander(f"Q{idx}: {item.question}", expanded=False):
            st.markdown(f"**Answer:** {item.answer}")
            st.markdown(f"**Confidence:** {item.confidence_score}")
            if item.key_facts:
                st.markdown("**Key facts:**")
                for fact in item.key_facts:
                    st.write(f"- {fact}")
            if item.critic_issues:
                st.markdown("**Critic notes:**")
                for issue in item.critic_issues:
                    st.write(f"- {issue}")
            if item.sources:
                st.markdown("**Sources:**")
                for source in item.sources:
                    st.write(f"- {source}")

    st.subheader("Final report")
    st.metric("Overall confidence", report.get("confidence_score", 0))

    for section in report.get("sections", []):
        st.markdown(f"### {section.get('title', 'Untitled')}")
        st.write(section.get("content", ""))

    st.subheader("Structured JSON")
    structured_json = {
        "topic": topic,
        "sub_questions": [item.question for item in sub_results],
        "summary": report.get("summary", ""),
        "sections": report.get("sections", []),
        "sources": report.get("sources", []),
        "confidence_score": report.get("confidence_score", 0),
    }
    st.json(structured_json)


def run_research(topic: str, runtime: Dict[str, Any]) -> Dict[str, Any]:
    planner: PlannerAgent = runtime["planner"]
    researcher: ResearchAgent = runtime["researcher"]
    critic: CriticAgent = runtime["critic"]
    writer: WriterAgent = runtime["writer"]

    sub_questions = planner.plan(topic)
    if not sub_questions:
        sub_questions = [
            "What are the core concepts of this topic?",
            "What are current trends and real-world evidence?",
            "What are major risks, limitations, and open questions?",
        ]

    sub_results: List[SubQuestionResult] = []

    for question in sub_questions:
        research = researcher.research(topic, question)
        critique = critic.evaluate(question, research.get("answer", "Insufficient data"), research.get("sources", []))

        result = SubQuestionResult(
            question=question,
            answer=critique.get("validated_answer", "Insufficient data") or "Insufficient data",
            key_facts=research.get("key_facts", []),
            sources=research.get("sources", []),
            confidence_score=int(critique.get("confidence_score", 0)),
            critic_issues=critique.get("issues", []),
        )
        sub_results.append(result)

    avg_conf = int(sum(item.confidence_score for item in sub_results) / max(1, len(sub_results)))

    report = writer.write_report(topic, [asdict(item) for item in sub_results], avg_conf)

    # Align strict workflow format by preserving non-overlapping sub-question list and DB-ready JSON.
    structured_output = {
        "topic": topic,
        "sub_questions": [x.question for x in sub_results],
        "summary": report.get("summary", ""),
        "sections": report.get("sections", []),
        "sources": report.get("sources", []),
        "confidence_score": report.get("confidence_score", avg_conf),
    }

    return {
        "sub_results": sub_results,
        "report": report,
        "structured_output": structured_output,
    }


def main() -> None:
    st.set_page_config(page_title="Autonomous Research AI Agent", layout="wide")
    st.title("Autonomous Research AI Agent")
    st.caption("Multi-Agent + RAG + Gemini + Streamlit + PostgreSQL")

    topic = st.text_input("Enter research topic")
    uploaded_files = st.file_uploader(
        "Optional: Upload knowledge files for RAG (.txt/.md)",
        accept_multiple_files=True,
        type=["txt", "md"],
    )

    run_btn = st.button("Run Research", type="primary")

    if run_btn:
        if not topic.strip():
            st.warning("Please enter a research topic.")
            return

        try:
            runtime = build_runtime()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to initialize runtime: {exc}")
            return

        docs = load_uploaded_documents(uploaded_files)
        if docs:
            added = runtime["rag"].add_documents(docs)
            st.success(f"Added {added} document chunks to FAISS index.")

        with st.spinner("Running planner, researcher, critic, and writer agents..."):
            try:
                result = run_research(topic, runtime)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Research failed: {exc}")
                return

        sub_results: List[SubQuestionResult] = result["sub_results"]
        report: Dict[str, Any] = result["report"]
        structured_output = result["structured_output"]

        try:
            db: ResearchDB = runtime["db"]
            report_id = db.save_report(
                topic=topic,
                summary=structured_output.get("summary", ""),
                confidence_score=int(structured_output.get("confidence_score", 0)),
                sub_questions=[asdict(item) for item in sub_results],
                sections=report.get("sections", []),
                sources=dedupe_keep_order(report.get("sources", [])),
            )
            st.success(f"Research saved to PostgreSQL with report_id={report_id}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to save to PostgreSQL: {exc}")

        render_report(topic, report, sub_results)


if __name__ == "__main__":
    main()
