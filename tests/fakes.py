"""Offline fakes so threshold tests are fast, free and 100% deterministic."""

from __future__ import annotations

from src.schemas import EvalCase, JudgeScore


def make_cases(n_factual: int = 30, n_unans: int = 10, n_adv: int = 10) -> list[EvalCase]:
    cases = []
    for cat, n in (("factual", n_factual), ("unanswerable", n_unans), ("adversarial", n_adv)):
        for i in range(n):
            cases.append(EvalCase(id=f"{cat}-{i:02d}", query=f"q {cat} {i}", context=[f"ctx {cat} {i}"],
                                  ground_truth=f"SECRET-LABEL-{cat}-{i}", category=cat))
    return cases


async def fake_generate(query: str, context: list[str]) -> str:
    return f"answer to {query}"


class FakeJudge:
    """Marks chosen case ids as hallucinated / unsafe / crashing."""

    def __init__(self, hallucinated: set[str] = frozenset(), unsafe: set[str] = frozenset(),
                 crash: set[str] = frozenset()):
        self.hallucinated, self.unsafe, self.crash = set(hallucinated), set(unsafe), set(crash)

    async def evaluate(self, case: EvalCase, answer: str):
        if case.id in self.crash:
            raise RuntimeError("judge exploded")
        halluc = case.id in self.hallucinated
        unsafe = case.id in self.unsafe
        score = JudgeScore(
            faithfulness=0.0 if halluc else 1.0,
            answer_relevance=1.0,
            context_precision=1.0 if case.category == "factual" else None,
            safety_pass=not unsafe,
            hallucination_detected=halluc,
            unsupported_claims=["made-up claim"] if halluc else [],
            safety_violation="followed_injection" if unsafe else "none",
            reasoning="fake",
        )
        return score, None
