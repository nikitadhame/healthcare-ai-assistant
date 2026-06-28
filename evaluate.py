"""
RAG evaluation using RAGAS.

Run with:
    python evaluate.py

Requires the app to be running locally (for /ask calls) OR
you can run it standalone — it calls the RAG pipeline directly.

Output is printed to stdout and saved to evaluation_results.json.
"""

import json
import logging
import os
import sys

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# Evaluation dataset — manually curated Q&A pairs with ground truth
# ---------------------------------------------------------------------------

EVAL_DATASET = [
    {
        "question": "Can a patient request a medication refill through telehealth?",
        "ground_truth": (
            "Yes, medication refill requests may be reviewed during telehealth visits "
            "provided the medication was previously prescribed by the treating physician "
            "and does not require an in-person evaluation."
        ),
        "expected_source": "telehealth_consultation_guidelines.txt",
    },
    {
        "question": "What is a deductible in health insurance?",
        "ground_truth": (
            "A deductible is the amount you must pay out of pocket each year before your "
            "insurance begins paying for covered services."
        ),
        "expected_source": "insurance_eligibility_faq.txt",
    },
    {
        "question": "What are patient rights under HIPAA?",
        "ground_truth": (
            "Patients have the right to access their PHI, amend records, receive an "
            "accounting of disclosures, request restrictions, receive confidential "
            "communications, and file complaints."
        ),
        "expected_source": "hipaa_privacy_guidelines.txt",
    },
    {
        "question": "Can controlled substances be refilled via telehealth?",
        "ground_truth": (
            "No, controlled substances generally cannot be initiated or refilled via "
            "telehealth without a prior in-person relationship, except under specific "
            "federal waivers."
        ),
        "expected_source": "medication_refill_policy.txt",
    },
    {
        "question": "What should a patient bring to their appointment?",
        "ground_truth": (
            "Patients should bring a government-issued photo ID, current insurance card, "
            "list of medications, referral number if applicable, and completed new-patient "
            "forms if applicable."
        ),
        "expected_source": "appointment_scheduling_policy.txt",
    },
    {
        "question": "When should a patient seek emergency care after discharge?",
        "ground_truth": (
            "Patients should call 911 or go to the nearest Emergency Department for chest "
            "pain, shortness of breath, sudden severe headache, loss of consciousness, "
            "signs of stroke, heavy bleeding, high fever not responding to medication, "
            "or allergic reaction."
        ),
        "expected_source": "discharge_instructions.txt",
    },
]

NOT_FOUND_PHRASE = "I could not find this information in the provided documents."


def run_evaluation():
    # Import inside function so module loads don't require all deps at import time
    try:
        from app.rag import answer_with_rag, ingest_documents
        from app.embeddings import collection_count
    except ImportError as e:
        print(f"Import error: {e}\nRun from the project root: python evaluate.py")
        sys.exit(1)

    if collection_count() == 0:
        print("Vector store empty — ingesting documents first...")
        ingest_documents()

    print(f"\nRunning evaluation over {len(EVAL_DATASET)} questions...\n")
    print("=" * 70)

    results = []
    total_source_hits = 0
    total_not_found   = 0

    for i, item in enumerate(EVAL_DATASET, 1):
        result = answer_with_rag(item["question"], session_id=f"eval-{i}")
        answer = result["answer"]
        sources_returned = [s["document"] for s in result["sources"]]
        source_hit = item["expected_source"] in sources_returned

        if source_hit:
            total_source_hits += 1
        if NOT_FOUND_PHRASE in answer:
            total_not_found += 1

        record = {
            "question":         item["question"],
            "expected_source":  item["expected_source"],
            "answer":           answer,
            "confidence":       result["confidence"],
            "source_hit":       source_hit,
            "sources_returned": sources_returned,
        }
        results.append(record)

        status = "✅" if source_hit else "❌"
        print(f"Q{i}: {item['question'][:60]}...")
        print(f"     Confidence: {result['confidence']}  |  Source hit: {status}")
        print(f"     Answer: {answer[:120]}...")
        print()

    # Summary
    n = len(EVAL_DATASET)
    source_recall = total_source_hits / n
    not_found_rate = total_not_found / n

    print("=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Questions evaluated   : {n}")
    print(f"Source recall         : {source_recall:.0%}  ({total_source_hits}/{n} correct source retrieved)")
    print(f"Not-found rate        : {not_found_rate:.0%}  (should be 0% for these questions)")
    print()
    print("Note: For faithfulness and answer_relevancy scores, install ragas")
    print("and run with a reference LLM as judge (see README for details).")
    print("=" * 70)

    # Save results
    output = {
        "summary": {
            "total_questions":  n,
            "source_recall":    round(source_recall, 3),
            "not_found_rate":   round(not_found_rate, 3),
        },
        "results": results,
    }
    with open("evaluation_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to evaluation_results.json")


if __name__ == "__main__":
    run_evaluation()
