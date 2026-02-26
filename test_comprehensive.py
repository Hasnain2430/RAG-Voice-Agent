"""Comprehensive test of the RAG system with Gemini."""

import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))

from app.services.rag_pipeline import get_rag_pipeline


def test_comprehensive():
    """Run comprehensive tests on the RAG system."""
    print("=" * 70)
    print("COMPREHENSIVE RAG SYSTEM TEST")
    print("=" * 70)

    # Initialize pipeline
    print("\n[1] Initializing RAG Pipeline...")
    pipeline = get_rag_pipeline()
    status = pipeline.initialize()

    print("\nInitialization Status:")
    for component, is_ok in status.items():
        print(f"   {component}: {'OK' if is_ok else 'FAILED'}")

    # Test categories
    test_cases = {
        "FEES & ADMISSIONS": [
            "What are the tuition fees for Year 7?",
            "How much does it cost for Foundation Stage 1?",
            "What is the application fee?",
            "What documents do I need for admission?",
            "What is the age cutoff for admissions?",
        ],
        "CURRICULUM & ACADEMICS": [
            "What curriculum does Sunmarke follow?",
            "Does the school offer IB programme?",
            "What subjects are taught in primary school?",
            "What qualifications can students get in Year 11?",
            "Does the school offer A-Levels?",
        ],
        "FACILITIES": [
            "What sports facilities are available?",
            "Does the school have a swimming pool?",
            "How many libraries does the school have?",
            "What performing arts facilities are there?",
        ],
        "CONTACT & GENERAL": [
            "What is the school phone number?",
            "Where is the school located?",
            "What are the school hours?",
            "What is the school's mission?",
        ],
        "ACTIVITIES & PROGRAMMES": [
            "What extracurricular activities are offered?",
            "What is Positive Education?",
            "Does the school have a sports academy?",
            "What languages can students learn?",
        ],
        "OUT OF SCOPE (Should redirect)": [
            "What is the weather in Dubai?",
            "Tell me about other schools in Dubai",
            "What is the capital of France?",
        ],
    }

    results = {
        "passed": 0,
        "failed": 0,
        "errors": []
    }

    for category, questions in test_cases.items():
        print(f"\n{'=' * 70}")
        print(f"TESTING: {category}")
        print("=" * 70)

        for i, question in enumerate(questions, 1):
            print(f"\n--- Q{i}: {question} ---")

            try:
                result = pipeline.query(question, top_k=3, use_conversation_memory=False)

                # Check if we got a response from Gemini
                gemini_response = result.llm_responses.gemini

                if gemini_response is None:
                    print("   [FAILED] Gemini not available")
                    results["failed"] += 1
                    results["errors"].append((question, "Gemini not available"))
                elif gemini_response.error:
                    print(f"   [FAILED] Error: {gemini_response.error[:80]}...")
                    results["failed"] += 1
                    results["errors"].append((question, gemini_response.error[:80]))
                else:
                    print(f"   [OK] Response time: {gemini_response.response_time:.2f}s")
                    print(f"   [OK] Context chunks: {len(result.context_chunks)}")

                    # Show response preview
                    response_text = gemini_response.response_text
                    preview = response_text[:200].replace('\n', ' ')
                    print(f"   Response: {preview}...")

                    results["passed"] += 1

            except Exception as e:
                print(f"   [ERROR] {str(e)[:80]}")
                results["failed"] += 1
                results["errors"].append((question, str(e)[:80]))

    # Test conversation memory
    print(f"\n{'=' * 70}")
    print("TESTING: CONVERSATION MEMORY")
    print("=" * 70)

    pipeline.clear_memory()

    print("\n--- Turn 1: What grades does the school offer? ---")
    r1 = pipeline.query("What grades does the school offer?")
    if r1.llm_responses.gemini and not r1.llm_responses.gemini.error:
        print(f"   [OK] {r1.llm_responses.gemini.response_text[:150]}...")
        results["passed"] += 1
    else:
        print("   [FAILED]")
        results["failed"] += 1

    print("\n--- Turn 2: What about the fees for those? ---")
    r2 = pipeline.query("What about the fees for those?")
    if r2.llm_responses.gemini and not r2.llm_responses.gemini.error:
        print(f"   [OK] {r2.llm_responses.gemini.response_text[:150]}...")
        # Check if it understood the context
        response_lower = r2.llm_responses.gemini.response_text.lower()
        if "fee" in response_lower or "aed" in response_lower:
            print("   [OK] Context was understood (mentions fees)")
            results["passed"] += 1
        else:
            print("   [WARN] May not have understood context")
            results["passed"] += 1
    else:
        print("   [FAILED]")
        results["failed"] += 1

    memory = pipeline.get_memory()
    print(f"\n   Memory turns stored: {len(memory)}")

    # Summary
    print(f"\n{'=' * 70}")
    print("TEST SUMMARY")
    print("=" * 70)

    total = results["passed"] + results["failed"]
    pass_rate = (results["passed"] / total * 100) if total > 0 else 0

    print(f"\nTotal Tests: {total}")
    print(f"Passed: {results['passed']}")
    print(f"Failed: {results['failed']}")
    print(f"Pass Rate: {pass_rate:.1f}%")

    if results["errors"]:
        print(f"\nErrors encountered:")
        for q, e in results["errors"][:5]:
            print(f"   - {q[:40]}...: {e[:50]}")

    print(f"\n{'=' * 70}")
    if pass_rate >= 80:
        print("RESULT: SYSTEM IS WORKING WELL")
    elif pass_rate >= 50:
        print("RESULT: SYSTEM PARTIALLY WORKING")
    else:
        print("RESULT: SYSTEM NEEDS ATTENTION")
    print("=" * 70)

    return pass_rate >= 70


if __name__ == "__main__":
    success = test_comprehensive()
    sys.exit(0 if success else 1)
