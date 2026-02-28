"""End-to-end RAG pipeline.

Takes a JSON file of questions, retrieves relevant chunks,
generates answers using an LLM, and saves results.

Usage:
    python pipeline.py --questions queries/leaderboard_queries.json --output system_outputs/system_output_1.json

    # Use specific retrieval mode
    python pipeline.py --questions queries/leaderboard_queries.json --output system_outputs/system_output_1.json --retrieval-mode dense

    # Closed-book baseline (no retrieval)
    python pipeline.py --questions data/eval/eval_set.json --output system_outputs/closedbook.json --retrieval-mode none

    # Log retrieval details
    python pipeline.py --questions data/eval/eval_set.json --output system_outputs/hybrid.json --log-retrieval
"""

import argparse
import json
import os
import time
from pathlib import Path

from retrievers.dense_retriever import DenseRetriever
from retrievers.sparse_retriever import SparseRetriever
from retrievers.hybrid_retriever import HybridRetriever

from generation.generator_ollama import Generator, build_prompt

DEFAULT_FAISS_INDEX = "data/indices/faiss.index"
DEFAULT_BM25_INDEX = "data/indices/bm25.pkl"
DEFAULT_CHUNK_LOOKUP = "data/indices/chunk_lookup.json"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "mistral"


def build_closedbook_prompt(question: str) -> str:
    return (
        "Answer the following question about Pittsburgh or CMU.\n"
        "Be concise -- answer in a few words or a short sentence.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def load_questions(path: str) -> dict:
    """Load questions from JSON file.

    Handles two formats:
      - List: [{"id": "1", "question": "..."}, ...]
      - Dict: {"1": "question text", ...}  or  {"1": {"question": "...", "answer": "...", "type": "..."}, ...}

    Returns dict mapping id -> question text.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        questions = {item["id"]: item["question"] for item in raw}
    else:
        questions = {qid: (v["question"] if isinstance(v, dict) else v) for qid, v in raw.items()}
    print(f"Loaded {len(questions)} questions")
    return questions


def _load_chunk_lookup() -> dict:
    with open(DEFAULT_CHUNK_LOOKUP, encoding="utf-8") as f:
        return json.load(f)


def init_retriever(mode: str):
    """Initialize the appropriate retriever based on mode."""
    chunk_lookup = _load_chunk_lookup()
    dense = DenseRetriever(DEFAULT_FAISS_INDEX, chunk_lookup=chunk_lookup)
    sparse = SparseRetriever(DEFAULT_BM25_INDEX, chunk_lookup=chunk_lookup)
    retrievers = {"dense": dense, "sparse": sparse, "hybrid": HybridRetriever(dense, sparse)}
    if mode not in retrievers:
        raise ValueError(f"Unknown mode: {mode}")
    return retrievers[mode]


def run_pipeline(questions: dict, retriever, generator, top_k: int,
                 log_retrieval: bool = False, retrieval_mode: str = "hybrid") -> tuple[dict, dict | None]:
    """Run the full RAG pipeline on all questions."""
    answers = {}
    retrieval_log = {} if log_retrieval else None
    total = len(questions)

    for qid, question in questions.items():
        print(f"[{qid}/{total}] {question}")

        if retrieval_mode == "none":
            prompt = build_closedbook_prompt(question)
        else:
            if log_retrieval:
                chunks_with_scores = retriever.retrieve_with_scores(question, top_k)
                chunks = [c for c, _ in chunks_with_scores]
                retrieval_log[qid] = {
                    "question": question,
                    "retrieved_chunks": [
                        {"rank": rank + 1, "id": c.get("id", ""), "score": round(s, 4),
                         "source_url": c.get("source_url", ""), "text_preview": c.get("text", "")[:200]}
                        for rank, (c, s) in enumerate(chunks_with_scores)
                    ],
                }
            else:
                chunks = retriever.retrieve(question, top_k)
            prompt = build_prompt(question, chunks)

        answer = generator.generate(prompt)
        if log_retrieval and retrieval_mode != "none":
            retrieval_log[qid]["answer"] = answer
        answers[qid] = answer
        print(f"  -> {answer}")
        time.sleep(1)

    return answers, retrieval_log


def save_answers(answers: dict, output_path: str):
    """Save answers to JSON file in submission format."""
    output = {"andrewid": "yau", **answers}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"Saved answers to {output_path}")


def save_retrieval_log(retrieval_log: dict, output_path: str):
    """Save retrieval log to evaluation/results/."""
    stem = Path(output_path).stem
    log_dir = os.path.join("evaluation", "results")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{stem}_retrieval_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(retrieval_log, f, indent=2, ensure_ascii=False)
    print(f"Saved retrieval log to {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Run RAG pipeline")
    parser.add_argument("--questions", required=True,
                        help="Path to questions JSON file")
    parser.add_argument("--output", required=True,
                        help="Path to save output JSON file")
    parser.add_argument("--retrieval-mode", default="hybrid",
                        choices=["dense", "sparse", "hybrid", "none"],
                        help="Retrieval strategy to use (none = closed-book)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve per question")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL,
                        help="Ollama model name for generation")
    parser.add_argument("--log-retrieval", action="store_true",
                        help="Save retrieval details per question to evaluation/results/")
    args = parser.parse_args()

    questions = load_questions(args.questions)

    if args.retrieval_mode == "none":
        retriever = None
        print("Using closed-book mode (no retrieval)")
    else:
        retriever = init_retriever(args.retrieval_mode)
        print(f"Using {args.retrieval_mode} retrieval mode")

    generator = Generator(model_name=args.model)
    print(f"Using {args.model} model")

    answers, retrieval_log = run_pipeline(
        questions, retriever, generator, args.top_k,
        log_retrieval=args.log_retrieval,
        retrieval_mode=args.retrieval_mode,
    )

    print(f"\nAnswered {len(answers)} questions")
    save_answers(answers, args.output)

    if retrieval_log:
        save_retrieval_log(retrieval_log, args.output)


if __name__ == "__main__":
    main()
