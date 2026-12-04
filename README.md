# Study Notes Assistant

Students often have dozens of pages of lecture notes and question banks and need quick, verifiable answers without skimming every PDF.
This app answers questions strictly from uploaded typed PDFs, cites the exact source file and page number for every claim, and declines to answer when the information is not in the notes.

## Stack & Model

- **Backend:** FastAPI (`api.py`)
- **Frontend:** Streamlit (`app.py`)
- **LLM:** Gemini (`gemini-3.5-flash-lite`)
- **Retrieval:** Chunked PDF text with vector similarity search (top-5 chunks per query)
- **Containerization:** Docker & Docker Compose (`Dockerfile`, `docker-compose.yml`)

## Study Material Evaluated

The evaluation was run on **3 typed PDFs** (69 pages total) covering undergraduate computer science and management coursework:

- `E-Commerce_ERP_40_MCQ_Question_Bank.pdf` (6 pages)
- `SUGGESTION_IOT_2026.pdf` (55 pages)
- `Practice set MCQ HSMC701.pdf` (8 pages)

No copyrighted or personal study PDFs are committed to this repository.

## Method & Tuning

1. **Question sets:** Created two non-overlapping question sets with ground-truth files, page numbers, and reference answers:
   - `questions/practice.csv`: 20 questions (15 answerable, 5 unanswerable) used only for tuning.
   - `questions/final.csv`: 50 questions (40 answerable, 10 unanswerable) held out for final evaluation.
2. **Hyperparameter tuning (`evaluate.py tune`):** Tested three chunk sizes on `practice.csv`:

| Chunk size | Overlap | Chunks | Correct page in top 5 | MRR | Suggested `min_score` |
| --- | --- | --- | --- | --- | --- |
| 128 | 26 | 224 | 86.7% (13/15) | 0.7722 | 0.15 |
| **192** | **38** | **149** | **93.3% (14/15)** | **0.6722** | **0.10** |
| 250 | 50 | 131 | 86.7% (13/15) | 0.7889 | 0.10 |

3. **Selected settings (`settings.json`):** `chunk_size = 192`, `overlap = 38`, `min_score = 0.10`. Because the generator reads all top-5 retrieved chunks, maximizing top-5 page recall (`93.3%`) was prioritized over exact rank order (`MRR`).

## Final Evaluation Results

Evaluated on the held-out 50-question set (`questions/final.csv`) using `Gemini — gemini-3.5-flash-lite`:

| Measure (final set) | Result | 95% interval |
| --- | --- | --- |
| Correct page in top 5 | 40/40 (100%) | 91% to 100% |
| Correct answers, of all answerable | 40/40 (100%) | 91% to 100% |
| Correct citations, of answered | 40/40 (100%) | 91% to 100% |
| Unanswerable questions declined | 10/10 (100%) | 72% to 100% |
| Answerable questions wrongly declined | 0/40 (0%) | 0% to 9% |

### Where it fails / Edge cases observed

- **Cut-off threshold too low (`0.10`):** On the final set, unanswerable questions scored between `0.1032` and `0.2941`, while answerable questions scored between `0.3055` and `0.8237`. Because `min_score` was set to `0.10`, `0/10` unanswerable questions were blocked prior to calling the LLM. The refusal prompt still caught all `10/10`, but raising `min_score` toward `0.30` would avoid unnecessary API calls.
- **Near-duplicate sections (`F15`):** On the wearable sensor battery question, the expected page (page 1) ranked 5th, so the model answered using a similar general battery-operated IoT section (page 7) instead, omitting the wearable-specific *"energy-aware sensing"* detail.
- **Chunk-boundary overlap (`F02`, `F08`):** A few MCQ answers straddled two overlapping chunks, causing the model to cite a second chunk (`[S5]`) that only contained a partial fragment.

## Limitations

- Works only on typed (text-selectable) PDFs; scanned image PDFs require OCR first.
- Answers are only as accurate as the uploaded notes and can still be wrong—always verify the cited page.
- Single-turn Q&A only; follow-up questions do not retain conversation history.
- Evaluation was performed by one reviewer on 50 questions from 3 PDFs.

## Run it

Python 3.10 to 3.12 is recommended.

### Local Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

Copy `.env.example` to `.env` and add your API key (e.g., `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...`).

Start the backend and frontend in two separate terminals:

```bash
# Terminal 1: FastAPI backend
uvicorn api:app

# Terminal 2: Streamlit frontend
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Docker

```bash
docker compose up --build
```

### Reproducing the Evaluation

```bash
python evaluate.py check --questions questions/practice.csv --pdf-dir notes_pdfs
python evaluate.py check --questions questions/final.csv --pdf-dir notes_pdfs --final
python evaluate.py tune --questions questions/practice.csv --pdf-dir notes_pdfs
python evaluate.py choose --chunk-size 192 --overlap 38 --min-score 0.10
python evaluate.py run --questions questions/final.csv --pdf-dir notes_pdfs --name final
python evaluate.py score --name final
```