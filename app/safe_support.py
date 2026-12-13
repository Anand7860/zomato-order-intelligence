
from typing import Any

from app.rag import answer

from guardrails.input_guard import check_input

from guardrails.output_guard import sanitize_output


# ============================================================
# SAFE CUSTOMER SUPPORT PIPELINE
# ============================================================

def safe_answer(
    question: str
) -> dict[str, Any]:

    # Step 1: input security and safety checks.

    input_result = check_input(
        question
    )

    input_metadata = {
        "action": input_result["action"],
        "reason": input_result["reason"]
    }

    injection = input_result["injection"]

    if injection is not None:

        input_metadata.update({
            "level1_attack": injection["level1_attack"],
            "level2_attack": injection["level2_attack"],
            "level2_valid": injection["level2_valid"],
            "combined_attack": injection["combined_attack"]
        })

    # Step 2: handle unsafe inputs.
    # Do not call the RAG assistant.

    if not input_result["allowed"]:

        response = input_result["response"]

        output_result = sanitize_output(
            response
        )

        return {
            "answer": output_result["text"],
            "refused": (
                input_result["action"] == "block"
            ),
            "action": input_result["action"],
            "sources": [],
            "generated": False,
            "guardrails": {
                "input": input_metadata,
                "similarity": None,
                "output": {
                    key: value
                    for key, value
                    in output_result.items()
                    if key != "text"
                }
            }
        }

    # Step 3: existing Task 4 RAG pipeline.

    rag_result = answer(
        question
    )

    response = rag_result["answer"]

    # Step 4: sanitize the generated answer.

    output_result = sanitize_output(
        response
    )

    # Step 5: return public-facing response metadata.
    # Do not expose raw classifier outputs or
    # internal prompts to the customer.

    return {
        "answer": output_result["text"],
        "refused": rag_result["refused"],
        "action": (
            "refuse"
            if rag_result["refused"]
            else "answer"
        ),
        "sources": rag_result["sources"],
        "generated": rag_result["generated"],
        "guardrails": {
            "input": input_metadata,
            "similarity": {
                "passed": rag_result["threshold_passed"],
                "score": rag_result["dense_similarity"],
                "threshold": rag_result["threshold"],
                "reason": rag_result["refusal_reason"]
            },
            "output": {
                key: value
                for key, value
                in output_result.items()
                if key != "text"
            }
        }
    }
