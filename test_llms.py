"""Test script to verify LLM integrations."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.services.llm_orchestrator import get_orchestrator


def test_llm_integrations():
    """Test all LLM integrations."""
    print("=" * 70)
    print("TESTING LLM INTEGRATIONS")
    print("=" * 70)

    # Get orchestrator
    orchestrator = get_orchestrator()

    # Initialize services
    print("\n1. Initializing LLM services...")
    status = orchestrator.initialize()

    for service, is_ok in status.items():
        status_text = "OK" if is_ok else "FAILED"
        print(f"   {service}: {status_text}")

    # Test query
    test_query = "What are the tuition fees for Year 7?"
    test_context = [
        "Sunmarke School KHDA Approved Tuition Fees for 2025-2026 Academic Year: Year 7: AED 82,676 per year, Year 8: AED 82,755 per year.",
        "Additional Fees: Application & Assessment Fee: AED 525 (one-time, non-refundable)."
    ]

    print(f"\n2. Testing with query: '{test_query}'")
    print("   Running all LLMs in parallel...\n")

    # Query all LLMs
    def on_response(service_name, response):
        if response.error:
            print(f"   [{service_name}] ERROR: {response.error}")
        else:
            print(f"   [{service_name}] Response received in {response.response_time:.2f}s")

    results = orchestrator.query_all_parallel(
        query=test_query,
        context_chunks=test_context,
        callback=on_response
    )

    # Print results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    for name, response in results.to_dict().items():
        print(f"\n--- {name} ---")
        if response is None:
            print("   Not configured")
        elif response.error:
            print(f"   Error: {response.error}")
        else:
            print(f"   Time: {response.response_time:.2f}s")
            print(f"   Response: {response.response_text[:200]}...")

    # Summary
    successful = results.get_successful_responses()
    print(f"\n" + "=" * 70)
    print(f"SUMMARY: {len(successful)}/3 LLMs responded successfully")

    if successful:
        fastest = results.get_fastest_response()
        print(f"Fastest: {fastest.model_name} ({fastest.response_time:.2f}s)")

    print("=" * 70)

    return len(successful) > 0


if __name__ == "__main__":
    success = test_llm_integrations()
    sys.exit(0 if success else 1)
