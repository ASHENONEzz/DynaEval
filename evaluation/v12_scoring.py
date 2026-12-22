"""Shared deterministic scoring pipeline for DynaEval v12.

Extraction is deliberately reference-blind.  The reference enters only after
one candidate (or a deterministic missing/ambiguous result) has been selected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from evaluation.answer_checker import (
    check_answer_detailed,
    check_typed_value,
    prepare_database_prediction,
)
from evaluation.final_answer import ExtractionResult, extract_final_answer
from evaluation.v12_code_grader import (
    CodeTaskContract,
    ReferencePlan,
    build_reference_plan,
    classify_code_task,
    grade_assignment,
    grade_implementation,
)


DATABASE_SCORING_VERSION = "sqlite-execution-v2"


@dataclass(frozen=True)
class V12ScoringContext:
    domain: str
    prompt: str
    reference: str
    task_kind: str
    required_function: Optional[str]
    source_id: str = ""
    contract: Optional[CodeTaskContract] = None
    reference_plan: Optional[ReferencePlan] = None
    problem_code: str = ""
    problem_detail: str = ""


@dataclass(frozen=True)
class V12Score:
    model_answer: str
    boxed_found: bool
    boxed_count: int
    is_correct: bool
    score: float
    grading_method: str
    judge_status: str
    judge_error: str
    extraction: ExtractionResult


def build_scoring_context(
    *,
    domain: str,
    prompt: str,
    reference: str,
    prompt_history: str = "",
    previous_kind: Optional[str] = None,
    source_id: str = "",
) -> V12ScoringContext:
    """Compile one grader context from the current oracle prompt/reference."""
    if str(domain) != "code":
        return V12ScoringContext(
            domain=str(domain),
            prompt=str(prompt),
            reference=str(reference),
            task_kind="math" if str(domain) == "math" else "value",
            required_function=None,
            source_id=str(source_id),
        )

    contract = classify_code_task(
        prompt=str(prompt),
        oracle_prompt=str(prompt),
        prompt_history=str(prompt_history),
        previous_kind=previous_kind,
        reference=str(reference),
    )
    if not contract.valid:
        return V12ScoringContext(
            domain="code",
            prompt=str(prompt),
            reference=str(reference),
            task_kind=contract.kind,
            required_function=contract.required_function,
            source_id=str(source_id),
            contract=contract,
            problem_code=contract.problem or "code_contract_invalid",
            problem_detail=contract.source,
        )

    plan: Optional[ReferencePlan] = None
    problem_code = ""
    problem_detail = ""
    if contract.kind in {"implementation", "function_body"}:
        plan = build_reference_plan(str(prompt), str(reference), contract)
        if not plan.valid:
            problem_code = plan.method
            problem_detail = plan.detail
    return V12ScoringContext(
        domain="code",
        prompt=str(prompt),
        reference=str(reference),
        task_kind=contract.kind,
        required_function=contract.required_function,
        source_id=str(source_id),
        contract=contract,
        reference_plan=plan,
        problem_code=problem_code,
        problem_detail=problem_detail,
    )


def score_response(
    raw_response: str,
    context: V12ScoringContext,
    *,
    finish_reason: Optional[str] = None,
) -> V12Score:
    """Extract exactly one candidate, then grade it against the reference."""
    extraction_kind = context.task_kind
    if extraction_kind == "math":
        extraction_kind = "value"
    extraction = extract_final_answer(
        str(raw_response),
        domain=context.domain,
        task_kind=extraction_kind,
        required_function=context.required_function,
        finish_reason=finish_reason,
    )
    boxed_found = extraction.boxed_count > 0

    if context.domain == "database":
        database_answer, database_method = prepare_database_prediction(
            extraction.answer if extraction.found and not extraction.ambiguous else "",
            raw_response,
            extraction_method=extraction.method,
        )
        if database_method:
            extraction = ExtractionResult(
                answer=database_answer,
                found=True,
                method=database_method,
                ambiguous=False,
                boxed_count=extraction.boxed_count,
                cutoff=extraction.cutoff,
            )

    if context.problem_code:
        detail = context.problem_code
        if context.problem_detail:
            detail += ":" + context.problem_detail
        return V12Score(
            model_answer=extraction.answer,
            boxed_found=boxed_found,
            boxed_count=extraction.boxed_count,
            is_correct=False,
            score=0.0,
            grading_method=f"problem_item:{context.problem_code}",
            judge_status="not_needed",
            judge_error=detail[:2000],
            extraction=extraction,
        )

    if not extraction.found or extraction.ambiguous or not extraction.answer.strip():
        return V12Score(
            model_answer="",
            boxed_found=boxed_found,
            boxed_count=extraction.boxed_count,
            is_correct=False,
            score=0.0,
            grading_method=f"extraction:{extraction.method}",
            judge_status="not_needed",
            judge_error="ambiguous" if extraction.ambiguous else "",
            extraction=extraction,
        )

    if context.domain == "code" and context.task_kind in {"implementation", "function_body"}:
        if context.reference_plan is None:
            method = "code_oj_missing_reference_plan"
            correct = False
            detail = ""
        else:
            grade = grade_implementation(extraction.answer, context.reference_plan)
            method = grade.method
            correct = grade.correct
            detail = grade.detail
        return V12Score(
            model_answer=extraction.answer,
            boxed_found=boxed_found,
            boxed_count=extraction.boxed_count,
            is_correct=correct,
            score=1.0 if correct else 0.0,
            grading_method=f"extract:{extraction.method}|{method}",
            judge_status="not_needed",
            judge_error=detail[:2000],
            extraction=extraction,
        )

    if context.domain == "code" and context.task_kind == "assignment":
        if context.contract is None:
            method = "code_assignment_contract_missing"
            correct = False
            detail = ""
        else:
            grade = grade_assignment(
                predicted=extraction.answer,
                prompt=context.prompt,
                reference=context.reference,
                contract=context.contract,
            )
            method = grade.method
            correct = grade.correct
            detail = grade.detail
        return V12Score(
            model_answer=extraction.answer,
            boxed_found=boxed_found,
            boxed_count=extraction.boxed_count,
            is_correct=correct,
            score=1.0 if correct else 0.0,
            grading_method=f"extract:{extraction.method}|{method}",
            judge_status="not_needed",
            judge_error=detail[:2000],
            extraction=extraction,
        )

    if context.domain == "code":
        checked = check_typed_value(extraction.answer, context.reference)
    else:
        checked = check_answer_detailed(
            predicted=extraction.answer,
            reference=context.reference,
            domain=context.domain,
            raw_response="",
            question=context.prompt,
            environment={},
            source_id=context.source_id,
            judge_model=None,
        )
    return V12Score(
        model_answer=extraction.answer,
        boxed_found=boxed_found,
        boxed_count=extraction.boxed_count,
        is_correct=checked.correct,
        score=checked.score,
        grading_method=f"extract:{extraction.method}|{checked.method}",
        judge_status=checked.judge_status,
        judge_error=checked.judge_error,
        extraction=extraction,
    )
