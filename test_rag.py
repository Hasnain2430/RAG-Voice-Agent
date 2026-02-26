"""Test script to verify the complete RAG pipeline."""

import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.services.rag_pipeline import get_rag_pipeline


def test_rag_pipeline():
    """Test the complete RAG pipeline."""
    print("=" * 70)
    print("TESTING RAG PIPELINE")
    print("=" * 70)

    # Get pipeline
    pipeline = get_rag_pipeline()

    # Initialize
    print("\n1. Initializing pipeline...")
    status = pipeline.initialize()

    print("\nInitialization status:")
    for component, is_ok in status.items():
        status_text = "OK" if is_ok else "FAILED"
        print(f"   {component}: {status_text}")

    # Test queries
    test_queries = [
        "What are the tuition fees for Year 7?",
        "What is the school's phone number?",
        "Does the school offer IB programme?",
        "What sports facilities are available?",
    ]

    print("\n" + "=" * 70)
    print("TESTING QUERIES")
    print("=" * 70)

    for i, query in enumerate(test_queries, 1):
        print(f"\n--- Query {i}: {query} ---\n")

        # Execute query
        def on_response(llm_name, response):
            if response.error:
                print(f"  [{llm_name}] Error: {response.error[:50]}...")
            else:
                print(f"  [{llm_name}] Responded in {response.response_time:.2f}s")

        result = pipeline.query(query, callback=on_response)

        # Print results
        print(f"\n  Retrieval: {len(result.context_chunks)} chunks in {result.retrieval_time:.2f}s")
        print(f"  Total time: {result.total_time:.2f}s")

        # Print best response
        best = result.llm_responses.get_fastest_response()
        if best and not best.error:
            print(f"\n  Best response ({best.model_name}):")
            response_preview = best.response_text[:300].replace('\n', ' ')
            print(f"  {response_preview}...")

    # Test conversation memory
    print("\n" + "=" * 70)
    print("TESTING CONVERSATION MEMORY")
    print("=" * 70)

    # First query
    print("\n--- Query 1: What grades does the school offer? ---")
    result1 = pipeline.query("What grades does the school offer?")
    if result1.llm_responses.gemini and not result1.llm_responses.gemini.error:
        print(f"Response: {result1.llm_responses.gemini.response_text[:200]}...")

    # Follow-up query (should use memory)
    print("\n--- Query 2: What about the sixth form specifically? ---")
    result2 = pipeline.query("What about the sixth form specifically?")
    if result2.llm_responses.gemini and not result2.llm_responses.gemini.error:
        print(f"Response: {result2.llm_responses.gemini.response_text[:200]}...")

    # Check memory
    memory = pipeline.get_memory()
    print(f"\nConversation memory: {len(memory)} turns stored")

    # Summary
    print("\n" + "=" * 70)
    print("RAG PIPELINE TEST COMPLETE")
    print("=" * 70)

    return True


if __name__ == "__main__":
    success = test_rag_pipeline()
    sys.exit(0 if success else 1)
