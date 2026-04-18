from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


class ResearchDB:
    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or os.getenv(
            "DATABASE_URL",  "postgresql+psycopg2://postgres:12345@localhost:5432/AI_Agent"
        )
        self.engine: Engine = create_engine(self.database_url, future=True, pool_pre_ping=True)

    def initialize(self, schema_path: str | None = None) -> None:
        schema_file = Path(schema_path or Path(__file__).with_name("schema.sql"))
        schema_sql = schema_file.read_text(encoding="utf-8")
        with self.engine.begin() as conn:
            conn.execute(text(schema_sql))

    def save_report(
        self,
        topic: str,
        summary: str,
        confidence_score: int,
        sub_questions: List[Dict[str, Any]],
        sections: List[Dict[str, str]],
        sources: List[str],
    ) -> int:
        with self.engine.begin() as conn:
            report_id = conn.execute(
                text(
                    """
                    INSERT INTO research_reports (topic, summary, confidence_score)
                    VALUES (:topic, :summary, :confidence)
                    RETURNING id
                    """
                ),
                {"topic": topic, "summary": summary, "confidence": confidence_score},
            ).scalar_one()

            for item in sub_questions:
                conn.execute(
                    text(
                        """
                        INSERT INTO sub_questions (report_id, question, answer)
                        VALUES (:report_id, :question, :answer)
                        """
                    ),
                    {
                        "report_id": report_id,
                        "question": item.get("question", ""),
                        "answer": item.get("answer", "Insufficient data"),
                    },
                )

            for section in sections:
                conn.execute(
                    text(
                        """
                        INSERT INTO sections (report_id, title, content)
                        VALUES (:report_id, :title, :content)
                        """
                    ),
                    {
                        "report_id": report_id,
                        "title": section.get("title", "Untitled"),
                        "content": section.get("content", ""),
                    },
                )

            for source in sources:
                conn.execute(
                    text(
                        """
                        INSERT INTO sources (report_id, source)
                        VALUES (:report_id, :source)
                        """
                    ),
                    {"report_id": report_id, "source": source},
                )

        return int(report_id)
