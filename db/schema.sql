CREATE TABLE IF NOT EXISTS research_reports (
    id SERIAL PRIMARY KEY,
    topic TEXT,
    summary TEXT,
    confidence_score INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sub_questions (
    id SERIAL PRIMARY KEY,
    report_id INT REFERENCES research_reports(id) ON DELETE CASCADE,
    question TEXT,
    answer TEXT
);

CREATE TABLE IF NOT EXISTS sections (
    id SERIAL PRIMARY KEY,
    report_id INT REFERENCES research_reports(id) ON DELETE CASCADE,
    title TEXT,
    content TEXT
);

CREATE TABLE IF NOT EXISTS sources (
    id SERIAL PRIMARY KEY,
    report_id INT REFERENCES research_reports(id) ON DELETE CASCADE,
    source TEXT
);
