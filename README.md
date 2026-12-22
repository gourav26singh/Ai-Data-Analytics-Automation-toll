# AI Data Analyst Tool v2

A Streamlit + Python analytics workspace that takes raw data from ingestion and cleaning through EDA, insights, dashboards, and reporting.

## Setup

```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
copy .env.example .env
```

Set `GROQ_API_KEY`, `XAI_API_KEY`, or `OPENAI_API_KEY` in `.env` for AI-assisted narratives. Profiling, cleaning, and deterministic Plotly charting work even without an API key.

## Run

```bash
streamlit run app.py
```

## Test

```bash
pytest
```
