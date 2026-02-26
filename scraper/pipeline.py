"""Complete data ingestion pipeline: Scrape → Chunk → Embed → Upload."""

import sys
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scraper.scrape import scrape_all_pages, save_scraped_data
from scraper.chunker import create_chunks_from_scraped_data
from scraper.embedder import (
    load_chunks,
    generate_embeddings,
    init_pinecone_index,
    upload_to_pinecone,
    verify_upload,
    test_retrieval
)


def load_existing_data(filepath: str) -> list:
    """Load existing scraped data if available."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if data and len(data) > 0:
                return data
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return []


def run_pipeline():
    """Run the complete data ingestion pipeline."""
    print("=" * 70)
    print("SUNMARKE SCHOOL DATA INGESTION PIPELINE")
    print("=" * 70)

    data_path = "data/scraped_content.json"

    # Step 1: Check for existing data or scrape
    print("\n" + "=" * 70)
    print("STEP 1: LOADING/SCRAPING DATA")
    print("=" * 70)

    # Try to load existing curated data first
    scraped_data = load_existing_data(data_path)

    if scraped_data:
        print(f"Found existing data with {len(scraped_data)} entries. Skipping scrape.")
    else:
        print("No existing data found. Attempting to scrape website...")
        scraped_data = scrape_all_pages()
        save_scraped_data(scraped_data, data_path)

    if not scraped_data:
        print("ERROR: No data available. Exiting.")
        return False

    # Step 2: Chunk
    print("\n" + "=" * 70)
    print("STEP 2: CHUNKING CONTENT")
    print("=" * 70)

    chunks = create_chunks_from_scraped_data(
        input_path="data/scraped_content.json",
        output_path="data/chunks.json",
        chunk_size=500,
        chunk_overlap=50
    )

    if not chunks:
        print("ERROR: No chunks created. Exiting.")
        return False

    # Step 3: Generate Embeddings
    print("\n" + "=" * 70)
    print("STEP 3: GENERATING EMBEDDINGS")
    print("=" * 70)

    chunks_with_embeddings = generate_embeddings(chunks)

    # Step 4: Upload to Pinecone
    print("\n" + "=" * 70)
    print("STEP 4: UPLOADING TO PINECONE")
    print("=" * 70)

    index = init_pinecone_index()
    uploaded = upload_to_pinecone(chunks_with_embeddings, index)

    # Step 5: Verify
    print("\n" + "=" * 70)
    print("STEP 5: VERIFICATION")
    print("=" * 70)

    vector_count = verify_upload(index)

    # Step 6: Test
    print("\n" + "=" * 70)
    print("STEP 6: TESTING RETRIEVAL")
    print("=" * 70)

    test_queries = [
        "What curriculum does Sunmarke School follow?",
        "What are the school fees?",
        "What facilities does the school have?",
    ]

    for query in test_queries:
        test_retrieval(index, query)

    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"Pages scraped: {len(scraped_data)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Vectors uploaded: {uploaded}")
    print(f"Vectors in index: {vector_count}")

    return True


if __name__ == "__main__":
    success = run_pipeline()
    sys.exit(0 if success else 1)
