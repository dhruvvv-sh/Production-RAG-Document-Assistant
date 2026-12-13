from app.answer_evaluation import regression_failures, validate_cases
from app.services.llm import GeneratedAnswer, GeneratedClaim, LLMResult
from app.services.pdf import PdfPage


def test_query_exposes_usage_and_metrics(client, monkeypatch):
    from app.main import app
    from app.services.llm import get_llm_provider

    class MeteredProvider:
        def generate_with_usage(self, question, evidence):
            return LLMResult(
                answer=GeneratedAnswer(
                    insufficient_evidence=False,
                    claims=[
                        GeneratedClaim(text="The answer is in the document", evidence_ids=["E1"])
                    ],
                ),
                input_tokens=42,
                output_tokens=9,
            )

    monkeypatch.setattr(
        "app.services.ingestion.extract_pages",
        lambda _: [PdfPage(number=1, text="The answer is in the document. " * 60)],
    )
    client.post("/api/v1/documents", files={"file": ("a.pdf", b"%PDF-test", "application/pdf")})
    app.dependency_overrides[get_llm_provider] = lambda: MeteredProvider()
    response = client.post("/api/v1/query", json={"question": "Where is the answer?"})
    assert response.status_code == 200
    assert response.json()["input_tokens"] == 42
    assert response.json()["output_tokens"] == 9
    metrics = client.get("/metrics").text
    assert 'rag_llm_tokens_total{direction="input",model="gpt-4o-mini"}' in metrics
    assert 'rag_http_requests_total{method="POST",route="/api/v1/query",status="200"}' in metrics


def test_regression_gate_requires_labeled_benchmark_and_fails_at_more_than_five_percent():
    cases = [{"question": "What is the policy?", "relevant_chunk_ids": ["chunk-1"]}]
    validate_cases(cases, 1)
    try:
        validate_cases(cases, 100)
    except ValueError as exc:
        assert "100 questions" in str(exc)
    else:
        raise AssertionError("small benchmark must fail")

    baseline = {"faithfulness": 0.8, "retrieval_recall": 0.9}
    assert regression_failures({"faithfulness": 0.76, "retrieval_recall": 0.855}, baseline) == []
    assert len(
        regression_failures({"faithfulness": 0.75, "retrieval_recall": 0.85}, baseline)
    ) == 2
