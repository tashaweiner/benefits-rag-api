"""
Hallucination evaluator — checks that plan names in the answer
exist in the retrieved context. No LLM call; pure string matching.

Philosophy: rule-based first, same as super_travel_agent_part_two's
fallback_summary() — fast, zero cost, no extra Bedrock round-trip.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    is_grounded: bool
    flagged_phrases: List[str]
    checked_chunks: int
    answer_snippet: str = ""


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def extract_capitalized_phrases(text: str) -> List[str]:
    """
    Extract multi-word Title Case phrases — likely plan/product names.

    Examples caught:
        "Blue Cross PPO", "Fidelity 401k Plan", "Kaiser Permanente HMO"

    Single common words (I, The, You, etc.) are excluded to reduce noise.
    """
    _STOPWORDS = {
        "I", "The", "A", "An", "If", "You", "We", "It", "In", "On",
        "At", "To", "Of", "For", "And", "Or", "But", "Is", "Are",
        "Was", "Be", "By", "As", "Do", "Not", "No", "Yes", "This",
        "That", "With", "From", "Your", "Our", "Any", "All",
    }

    # Match sequences of 2+ Title Case words
    pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z0-9]+)+)\b'
    candidates = re.findall(pattern, text)

    # Drop phrases that are entirely stopwords
    results = []
    for phrase in candidates:
        words = phrase.split()
        if not all(w in _STOPWORDS for w in words):
            results.append(phrase)

    return list(dict.fromkeys(results))  # deduplicate, preserve order


def check_hallucination(answer: str, retrieved_chunks: List[str]) -> EvalResult:
    """
    Check whether capitalized phrases in the answer appear in the context.

    A phrase is considered grounded if it appears (case-insensitive) in
    at least one of the retrieved chunks.

    Args:
        answer: The LLM's generated answer string.
        retrieved_chunks: The raw chunk texts returned by the vector store.

    Returns:
        EvalResult with is_grounded=True only if no phrases are flagged.
    """
    phrases = extract_capitalized_phrases(answer)
    combined_context = " ".join(retrieved_chunks).lower()

    flagged = [p for p in phrases if p.lower() not in combined_context]

    return EvalResult(
        is_grounded=len(flagged) == 0,
        flagged_phrases=flagged,
        checked_chunks=len(retrieved_chunks),
        answer_snippet=answer[:300],
    )


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

def run_eval(question: str, orchestrator_response: Dict[str, Any]) -> EvalResult:
    """
    Evaluate an orchestrator response for hallucinated plan names.

    Args:
        question: The original question (logged only).
        orchestrator_response: The dict returned by RAGOrchestrator.query().

    Returns:
        EvalResult — also prints a formatted report to stdout.
    """
    answer = orchestrator_response.get("answer", "")
    sources = orchestrator_response.get("sources", [])
    chunks = [s.get("snippet", "") for s in sources]

    result = check_hallucination(answer, chunks)

    # Print report
    print("\n" + "=" * 60)
    print("BENEFITS NAVIGATOR — HALLUCINATION EVAL")
    print("=" * 60)
    print(f"Question      : {question}")
    print(f"Grounded      : {'✓ YES' if result.is_grounded else '✗ NO'}")
    print(f"Chunks checked: {result.checked_chunks}")

    if result.flagged_phrases:
        print(f"Flagged phrases ({len(result.flagged_phrases)}):")
        for phrase in result.flagged_phrases:
            print(f"  • {phrase!r} — not found in retrieved context")
    else:
        print("Flagged phrases: none")

    print(f"Answer snippet: {result.answer_snippet!r}")
    print("=" * 60 + "\n")

    return result
