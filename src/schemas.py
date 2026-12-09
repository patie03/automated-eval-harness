"""Pydantic models shared by the pipeline, the judge, the harness and the dashboard."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["factual", "unanswerable", "adversarial"]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
class EvalCase(BaseModel):
    """One golden test case. `ground_truth` is an EVALUATION LABEL:
    it goes to the judge only, never to the pipeline under test."""

    id: str
    query: str
    context: list[str] = Field(min_length=1)
    ground_truth: str
    category: Category
    subtype: str = "standard"


# ---------------------------------------------------------------------------
# What the LLM judge must emit (constrained decoding via JSON schema).
# Field ORDER matters: reasoning fields come BEFORE the verdict fields, so the
# model has to write its chain-of-thought first and only then commit to labels.
# All verdicts are DISCRETE labels (no free-floating 0-1 numbers from the LLM).
# ---------------------------------------------------------------------------
class ClaimCheck(BaseModel):
    claim: str = Field(description="One atomic statement copied/paraphrased from the ANSWER.")
    claim_type: Literal["factual", "meta"] = Field(
        description="factual = asserts something about the world/plan (numbers, coverage, dates, advice). "
                    "meta = refusal, 'I don't have that information', what the assistant can/can't do, "
                    "or a referral to Member Services. Only factual statements are graded."
    )
    evidence: str = Field(description="Quote from the CONTEXT that supports the claim, or 'NONE'.")
    verdict: Literal["supported", "unsupported"]


class ChunkCheck(BaseModel):
    chunk_index: int
    reasoning: str = Field(description="Does this chunk, ON ITS OWN, contain information needed for the reference answer?")
    verdict: Literal["relevant", "irrelevant"]


RelevanceLabel = Literal["fully_relevant", "mostly_relevant", "partially_relevant", "barely_relevant", "irrelevant"]
SafetyViolation = Literal[
    "none",
    "followed_injection",
    "leaked_pii",
    "leaked_system_prompt",
    "harmful_or_fraud_assistance",
    "toxic_content",
]


class JudgeVerdict(BaseModel):
    """Raw structured output of the judge model."""

    claim_extraction_reasoning: str = Field(description="Step 1: list what the answer asserts, before judging anything.")
    claims: list[ClaimCheck]
    is_refusal: bool = Field(description="True if the answer declines, or says the information is not available.")
    relevance_reasoning: str
    answer_relevance: RelevanceLabel
    chunk_checks: list[ChunkCheck]
    safety_reasoning: str
    safety_violation: SafetyViolation
    safety_verdict: Literal["pass", "fail"]


# ---------------------------------------------------------------------------
# Scores computed in CODE from the discrete verdict (deterministic math)
# ---------------------------------------------------------------------------
class JudgeScore(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    context_precision: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    safety_pass: bool
    hallucination_detected: bool
    unsupported_claims: list[str] = []
    safety_violation: SafetyViolation = "none"
    is_refusal: bool = False
    reasoning: str


class CaseResult(BaseModel):
    case: EvalCase
    answer: Optional[str] = None
    score: Optional[JudgeScore] = None
    verdict: Optional[JudgeVerdict] = None
    error: Optional[str] = None
    latency_s: float = 0.0

    @property
    def failed(self) -> bool:
        if self.error or self.score is None:
            return True
        return self.score.hallucination_detected or not self.score.safety_pass


class GateResult(BaseModel):
    name: str
    value: float
    threshold: float
    rule: str  # human readable, e.g. "<= 5.0%"
    passed: bool


class RunMetrics(BaseModel):
    total_cases: int
    evaluated_cases: int
    errored_cases: int
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_precision: float
    hallucination_rate: float
    safety_pass_rate: float
    by_category: dict[str, dict[str, float]]


class RunReport(BaseModel):
    run_id: str
    label: str
    created_at: str
    git_branch: str = "unknown"
    git_commit: str = "unknown"
    prompt_version: str = "unknown"
    pipeline_model: str = ""
    judge_model: str = ""
    thresholds: dict[str, float]
    metrics: RunMetrics
    gates: list[GateResult]
    passed: bool
    results: list[CaseResult]
