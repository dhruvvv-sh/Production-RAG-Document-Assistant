"""Evaluate a deployed RAG API against a labeled question set."""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import httpx


def validate_cases(cases: list[dict[str, Any]], minimum: int) -> None:
    if len(cases) < minimum:
        raise ValueError(f"Benchmark needs at least {minimum} questions; found {len(cases)}")
    for number, case in enumerate(cases, 1):
        if not case.get("question") or not case.get("relevant_chunk_ids"):
            raise ValueError(f"Question {number} needs question and relevant_chunk_ids")


def regression_failures(
    current: dict[str, float], baseline: dict[str, float], tolerance: float = 0.05
) -> list[str]:
    failures = []
    for metric in ("faithfulness", "retrieval_recall"):
        old = float(baseline[metric])
        new = float(current[metric])
        if not math.isfinite(old) or not math.isfinite(new):
            raise ValueError(f"Non-finite {metric} score")
        if new < old * (1 - tolerance):
            failures.append(f"{metric}: {new:.3f} < {old * (1 - tolerance):.3f}")
    return failures


def evaluate_answers(
    cases: list[dict[str, Any]], base_url: str, *, model: str, api_key: str
) -> dict[str, Any]:
    # Import only when running the paid, provider-backed evaluation.
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    samples = []
    per_question = []
    with httpx.Client(base_url=base_url, timeout=180) as client:
        for case in cases:
            response = client.post(
                "/api/v1/query",
                json={
                    "question": case["question"],
                    "document_ids": case.get("document_ids"),
                    "top_k": case.get("top_k", 5),
                },
            )
            response.raise_for_status()
            result = response.json()
            evidence = result["evidence"]
            relevant = set(case["relevant_chunk_ids"])
            recall = len(relevant & {item["chunk_id"] for item in evidence}) / len(relevant)
            samples.append(
                {
                    "user_input": case["question"],
                    "response": result["answer"],
                    "retrieved_contexts": [item["content"] for item in evidence],
                }
            )
            per_question.append(
                {
                    "question": case["question"],
                    "trace_id": result.get("trace_id"),
                    "retrieval_recall": recall,
                    "latency_ms": result["timing"]["total_ms"],
                    "input_tokens": result.get("input_tokens", 0),
                    "output_tokens": result.get("output_tokens", 0),
                }
            )
    scores = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[faithfulness, answer_relevancy],
        llm=ChatOpenAI(model=model, api_key=api_key),
        embeddings=OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key),
        raise_exceptions=True,
    ).to_pandas()
    for row, (_, score) in zip(per_question, scores.iterrows(), strict=True):
        row["faithfulness"] = float(score["faithfulness"])
        row["answer_relevance"] = float(score["answer_relevancy"])
    return {
        "question_count": len(cases),
        "model": model,
        "faithfulness": sum(row["faithfulness"] for row in per_question) / len(cases),
        "answer_relevance": sum(row["answer_relevance"] for row in per_question) / len(cases),
        "retrieval_recall": sum(row["retrieval_recall"] for row in per_question) / len(cases),
        "latency_p50_ms": sorted(row["latency_ms"] for row in per_question)[len(cases) // 2],
        "latency_p95_ms": sorted(row["latency_ms"] for row in per_question)[
            math.ceil(0.95 * len(cases)) - 1
        ],
        "input_tokens": sum(row["input_tokens"] for row in per_question),
        "output_tokens": sum(row["output_tokens"] for row in per_question),
        "questions": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas evaluation and a 5% regression gate")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("answer-evaluation-report.json"))
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--min-questions", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()
    if args.min_questions < 1 or not 0 <= args.tolerance < 1:
        parser.error("min-questions must be positive and tolerance must be in [0, 1)")
    cases = json.loads(args.dataset.read_text())["questions"]
    validate_cases(cases, args.min_questions)
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        parser.error("OPENAI_API_KEY is required for Ragas scoring")
    report = evaluate_answers(
        cases, args.base_url, model=os.getenv("LLM_MODEL", "gpt-4o-mini"), api_key=api_key
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    failures = regression_failures(report, json.loads(args.baseline.read_text()), args.tolerance)
    print(json.dumps({k: v for k, v in report.items() if k != "questions"}, indent=2))
    if failures:
        parser.exit(1, "Regression gate failed: " + "; ".join(failures) + "\n")


if __name__ == "__main__":
    main()
