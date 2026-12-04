"""Test the system with your own questions.

    python evaluate.py check  --questions questions/practice.csv --pdf-dir data/notes
    python evaluate.py tune   --questions questions/practice.csv --pdf-dir data/notes
    python evaluate.py choose --chunk-size 192 --overlap 38 --min-score 0.30
    python evaluate.py run    --questions questions/practice.csv --pdf-dir data/notes --name practice1
    python evaluate.py check  --questions questions/final.csv --pdf-dir data/notes --final
    python evaluate.py run    --questions questions/final.csv --pdf-dir data/notes --name final
    python evaluate.py score  --name final

After `run`, fill answer_correct and citation_correct (yes or no) in
results/<name>/results.csv by hand, then run `score`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import config
from generator import SYSTEM_PROMPT, LLMError, answer_question
from ingest import extract_pages, file_id, find_pdfs, ingest_pdf, open_collection, Embedder
from retriever import retrieve

RESULTS_DIR = config.ROOT / "results"
HAND_COLUMNS = ["answer_correct", "citation_correct", "checker_note"]
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10 to 0.70


# ---------- question files ----------

def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return [{k: (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_pages(value: str) -> set[int]:
    """'4' or '4;5'"""
    return {int(part) for part in re.split(r"[;,\s]+", value.strip()) if part}


def load_questions(path: Path) -> list[dict]:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found.")
    rows = read_csv(path)
    required = {"id", "question", "answerable", "expected_file", "expected_pages", "reference_answer"}
    if not rows or not required <= set(rows[0]):
        raise SystemExit(f"{path} needs these columns: {sorted(required)}")
    problems, seen = [], set()
    for row in rows:
        row["answerable"] = row["answerable"].lower()
        label = row["id"] or "(no id)"
        if not row["id"] or row["id"] in seen:
            problems.append(f"{label}: id is missing or repeated")
        seen.add(row["id"])
        if not row["question"]:
            problems.append(f"{label}: question is empty")
        if row["answerable"] not in ("yes", "no"):
            problems.append(f"{label}: answerable must be yes or no")
        if row["answerable"] == "yes":
            if not row["expected_file"] or not row["expected_pages"]:
                problems.append(f"{label}: answerable questions need expected_file and expected_pages")
            try:
                parse_pages(row["expected_pages"])
            except ValueError:
                problems.append(f"{label}: expected_pages must be numbers such as 4 or 4;5")
    if problems:
        raise SystemExit("Fix these in the question file:\n  " + "\n  ".join(problems))
    return rows


def normalise(question: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", question.lower()).split())


def check_against_corpus(rows: list[dict], pdf_dir: Path) -> list[str]:
    pages = {}
    for pdf in find_pdfs(pdf_dir):
        pages[pdf.name] = {number for number, _ in extract_pages(pdf.read_bytes())[0]}
    problems = []
    for row in rows:
        if row["answerable"] != "yes":
            continue
        if row["expected_file"] not in pages:
            problems.append(f"{row['id']}: file '{row['expected_file']}' is not in {pdf_dir}")
        elif not parse_pages(row["expected_pages"]) <= pages[row["expected_file"]]:
            problems.append(f"{row['id']}: a listed page does not exist or has no text")
    return problems


# ---------- metrics ----------

def first_correct_rank(row: dict, hits) -> int | None:
    pages = parse_pages(row["expected_pages"])
    for rank, hit in enumerate(hits, start=1):
        if hit.file_name == row["expected_file"] and hit.page in pages:
            return rank
    return None


def wilson(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson interval: shows how uncertain a share from few questions is."""
    if total == 0:
        return (0.0, 1.0)
    z, p = 1.96, successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale))


def share(successes: int, total: int) -> str:
    if total == 0:
        return "no cases"
    low, high = wilson(successes, total)
    return f"{successes}/{total} = {successes / total:.0%} (95% interval {low:.0%} to {high:.0%})"


def threshold_table(answerable_scores: list[float], unanswerable_scores: list[float]) -> list[dict]:
    return [{
        "min_score": t,
        "answerable_kept": sum(s >= t for s in answerable_scores),
        "unanswerable_blocked": sum(s < t for s in unanswerable_scores),
    } for t in THRESHOLDS]


def suggest_threshold(table: list[dict], answerable_total: int, keep: float = 0.95) -> float:
    """Block the most unanswerable questions while keeping >= `keep` of answerable ones.

    On a tie, use the lowest threshold: the model prompt is the second check.
    """
    allowed = [r for r in table if r["answerable_kept"] >= math.ceil(keep * answerable_total - 1e-9)]
    if not allowed:
        return table[0]["min_score"]
    most = max(r["unanswerable_blocked"] for r in allowed)
    return min(r["min_score"] for r in allowed if r["unanswerable_blocked"] == most)


# ---------- commands ----------

def build_index(settings, pdf_dir: Path, embedder):
    """A fresh index from the folder, so every evaluation is repeatable."""
    collection = open_collection(settings, config.EVAL_CHROMA_DIR, reset=True)
    pdfs = find_pdfs(pdf_dir)
    if not pdfs:
        raise SystemExit(f"No PDFs in {pdf_dir}")
    for pdf in pdfs:
        result = ingest_pdf(pdf.read_bytes(), pdf.name, collection, embedder, settings)
        if result["status"] == "already_indexed":
            print(f"Note: {pdf.name} has the same content as {result['file_name']} and was skipped.")
    return collection


def corpus_fingerprint(pdf_dir: Path) -> str:
    parts = sorted(f"{p.name}:{file_id(p.read_bytes())}" for p in find_pdfs(pdf_dir))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def cmd_check(args) -> None:
    rows = load_questions(args.questions)
    yes = sum(r["answerable"] == "yes" for r in rows)
    print(f"{len(rows)} questions: {yes} answerable, {len(rows) - yes} not answerable")
    problems = check_against_corpus(rows, args.pdf_dir)
    if args.final:
        if (yes, len(rows) - yes) != (40, 10):
            problems.append("The final set should have 40 answerable and 10 unanswerable questions.")
        if Path(args.practice).exists():
            practice = {normalise(r["question"]) for r in load_questions(args.practice)}
            problems += [f"{r['id']}: this question is also in the practice set"
                         for r in rows if normalise(r["question"]) in practice]
        else:
            problems.append(f"Practice file {args.practice} not found, so overlap was not checked.")
    if problems:
        raise SystemExit("Problems:\n  " + "\n  ".join(problems))
    print("No problems found.")


def cmd_tune(args) -> None:
    if Path(args.questions).name.lower().startswith("final"):
        raise SystemExit("Never tune on the final questions. Use your practice set.")
    rows = load_questions(args.questions)
    if len({r["answerable"] for r in rows}) < 2:
        raise SystemExit("The practice set needs both answerable and unanswerable questions.")
    embedder = Embedder()
    base = config.load_settings()
    summary = []
    for size in args.chunk_sizes:
        settings = replace(base, chunk_size=size, overlap=round(size * 0.2)).validate()
        collection = build_index(settings, args.pdf_dir, embedder)
        ranks, yes_scores, no_scores = [], [], []
        for row in rows:
            hits = retrieve(row["question"], collection, embedder, settings.top_k)
            top = hits[0].score if hits else -1.0
            if row["answerable"] == "yes":
                ranks.append(first_correct_rank(row, hits))
                yes_scores.append(top)
            else:
                no_scores.append(top)
        found = sum(r is not None for r in ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        table = threshold_table(yes_scores, no_scores)
        suggestion = suggest_threshold(table, len(yes_scores))
        print(f"\n=== chunk size {size}, overlap {settings.overlap}: {collection.count()} chunks ===")
        print(f"Correct page in top {settings.top_k}: {share(found, len(ranks))}")
        print(f"Mean reciprocal rank: {mrr:.3f}")
        print("min_score | answerable kept | unanswerable blocked")
        for line in table:
            print(f"  {line['min_score']:.2f}    | {line['answerable_kept']:>3}/{len(yes_scores):<11} | "
                  f"{line['unanswerable_blocked']}/{len(no_scores)}")
        print(f"Suggested min_score: {suggestion}")
        summary.append({"chunk_size": size, "overlap": settings.overlap, "chunks": collection.count(),
                        "hit_at_k": found / len(ranks), "mrr": round(mrr, 4), "suggested_min_score": suggestion})
    write_csv(RESULTS_DIR / "tuning.csv", summary)
    print(f"\nSaved {RESULTS_DIR / 'tuning.csv'}. Pick a setting, then run `python evaluate.py choose`.")


def cmd_choose(args) -> None:
    settings = replace(config.load_settings(), chunk_size=args.chunk_size,
                       overlap=args.overlap, min_score=args.min_score)
    config.save_settings(settings)
    print(f"Saved {config.SETTINGS_PATH}: {asdict(settings)}")
    print("Restart the API. If chunking changed, upload your notes again.")


def run_signature(settings, args) -> dict:
    return {
        "settings": asdict(settings), "provider": config.llm_provider(), "model": config.llm_model(),
        "embedding_model": config.EMBEDDING_MODEL,
        "prompt_hash": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12],
        "corpus": corpus_fingerprint(args.pdf_dir),
        "questions": hashlib.sha256(Path(args.questions).read_bytes()).hexdigest()[:16],
    }


def cmd_run(args) -> None:
    rows = load_questions(args.questions)
    problems = check_against_corpus(rows, args.pdf_dir)
    if problems:
        raise SystemExit("Problems:\n  " + "\n  ".join(problems))
    settings = config.load_settings()
    folder = RESULTS_DIR / args.name
    info_path, results_path = folder / "run_info.json", folder / "results.csv"
    signature = run_signature(settings, args)

    done: list[dict] = []
    if info_path.exists():
        saved = json.loads(info_path.read_text())["signature"]
        if saved != signature:
            raise SystemExit("Settings, model, notes or questions changed since this run started. "
                             "Use a new --name.")
        done = read_csv(results_path) if results_path.exists() else []
    else:
        folder.mkdir(parents=True, exist_ok=True)
        info_path.write_text(json.dumps(
            {"started": datetime.now().isoformat(timespec="seconds"), "signature": signature}, indent=2))

    embedder = Embedder()
    collection = build_index(settings, args.pdf_dir, embedder)
    finished = {r["id"] for r in done}
    for number, row in enumerate(rows, start=1):
        if row["id"] in finished:
            continue
        try:
            result = answer_question(row["question"], collection, embedder, settings)
        except LLMError as error:
            raise SystemExit(f"Stopped at {row['id']}: {error}\nRun the same command later to continue.")
        rank = None
        if row["answerable"] == "yes":
            hits = retrieve(row["question"], collection, embedder, settings.top_k)
            rank = first_correct_rank(row, hits)
        cited = [s for s in result["sources"] if s["cited"]]
        done.append({
            "id": row["id"], "question": row["question"], "answerable": row["answerable"],
            "reference_answer": row["reference_answer"], "expected_file": row["expected_file"],
            "expected_pages": row["expected_pages"], "correct_page_rank": rank or "",
            "found": "yes" if result["found"] else "no", "reason": result["reason"],
            "top_score": "" if result["top_score"] is None else round(result["top_score"], 4),
            "answer": result["answer"], "warning": result["warning"] or "",
            "cited": " | ".join(f"{s['label']} {s['file_name']} p.{s['page']}" for s in cited),
            "cited_text": "\n---\n".join(f"{s['label']}: {s['text']}" for s in cited),
            **{column: "" for column in HAND_COLUMNS},
        })
        write_csv(results_path, done)  # saved after every question
        print(f"[{number}/{len(rows)}] {row['id']}: {result['reason']}", flush=True)
        if result["reason"] in ("answered", "model_declined"):
            time.sleep(args.pause)
    print(f"\nSaved {results_path}\nNow check the answers by hand, then run: python evaluate.py score --name {args.name}")


def score_rows(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"] == "yes"]
    unanswerable = [r for r in rows if r["answerable"] == "no"]
    answered = [r for r in answerable if r["found"] == "yes"]
    missing = [r["id"] for r in answered
               if any(r[c].strip().lower() not in ("yes", "no") for c in ("answer_correct", "citation_correct"))]
    if missing:
        raise SystemExit(f"Fill answer_correct and citation_correct with yes or no for: {', '.join(missing)}")
    yes = lambda r, c: r[c].strip().lower() == "yes"  # noqa: E731
    declined = [r for r in unanswerable if r["found"] == "no"]
    return {
        "correct_page_in_top_k": (sum(bool(str(r["correct_page_rank"]).strip()) for r in answerable), len(answerable)),
        # A wrongly declined question counts as a wrong answer here.
        "answers_correct_of_all_answerable": (sum(yes(r, "answer_correct") for r in answered), len(answerable)),
        "answers_correct_when_answered": (sum(yes(r, "answer_correct") for r in answered), len(answered)),
        "citations_correct_when_answered": (sum(yes(r, "citation_correct") for r in answered), len(answered)),
        "unanswerable_declined": (len(declined), len(unanswerable)),
        "answerable_wrongly_declined": (len(answerable) - len(answered), len(answerable)),
        "unanswerable_declined_by_score": (sum(r["reason"] == "low_score" for r in declined), len(declined)),
        "unanswerable_declined_by_model": (sum(r["reason"] == "model_declined" for r in declined), len(declined)),
    }


def cmd_score(args) -> None:
    path = RESULTS_DIR / args.name / "results.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found.")
    metrics = score_rows(read_csv(path))
    lines = [f"- {name.replace('_', ' ')}: {share(*values)}" for name, values in metrics.items()]
    report = "\n".join(lines)
    print(report)
    (path.parent / "summary.md").write_text(report + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in [("check", cmd_check), ("tune", cmd_tune), ("run", cmd_run)]:
        sub = commands.add_parser(name)
        sub.add_argument("--questions", type=Path, required=True)
        sub.add_argument("--pdf-dir", type=Path, required=True)
        sub.set_defaults(handler=handler)
        if name == "check":
            sub.add_argument("--final", action="store_true")
            sub.add_argument("--practice", type=Path, default=Path("questions/practice.csv"))
        if name == "tune":
            sub.add_argument("--chunk-sizes", type=int, nargs="+", default=[128, 192, 250])
        if name == "run":
            sub.add_argument("--name", required=True)
            sub.add_argument("--pause", type=float, default=15.0, help="Seconds between model calls")
    choose = commands.add_parser("choose")
    choose.add_argument("--chunk-size", type=int, required=True)
    choose.add_argument("--overlap", type=int, required=True)
    choose.add_argument("--min-score", type=float, required=True)
    choose.set_defaults(handler=cmd_choose)
    score = commands.add_parser("score")
    score.add_argument("--name", required=True)
    score.set_defaults(handler=cmd_score)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
