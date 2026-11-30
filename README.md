# Explainable AI-Based Resume Screening and Candidate Ranking System
CSE435 — Shubham Kumar (12223730)

## Run (Python 3.11 recommended)
```bash
python -m venv .venv
```
Windows: `.venv\Scripts\activate`  
macOS/Linux: `source .venv/bin/activate`
```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_md
python -m streamlit run app.py
```
Open http://localhost:8501. Enter the job description, choose role, confirm skills and minimum requirements, upload PDF/DOCX resumes, and review the five tabs.

## Implementation decisions
The three weight profiles match the report. TF-IDF uses pairwise unigram/bigram vectors. Semantic similarity uses spaCy document vectors, clipped to 0–1. Skill matching is dictionary based; experience uses explicit year phrases; education uses degree keywords. Missing requirements are treated as satisfied, so configure requirements explicitly. Feedback is session-local, logistic regression is exploratory and never changes rankings. Hold labels are excluded from training. No OCR, no validated hiring accuracy, and no comprehensive fairness guarantee. This is a new implementation from the report, not a recovered original repository. Historical report scores are not guaranteed to reproduce. Use synthetic or consented resumes only.
