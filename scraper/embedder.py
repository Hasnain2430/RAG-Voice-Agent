"""Embedding generation and Pinecone upload."""

import json
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "sunmarke-knowledge")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
BATCH_SIZE = 100


def load_chunks(input_path: str = "data/chunks.json") -> list[dict]:
    """Load chunks from JSON file."""
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def generate_embeddings(chunks: list[dict], model_name: str = EMBEDDING_MODEL) -> list[dict]:
    """Generate embeddings for all chunks."""
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Generating embeddings for {len(chunks)} chunks...")
    texts = [chunk['text'] for chunk in chunks]

    # Generate embeddings in batches
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32
    )

    # Add embeddings to chunks
    for i, chunk in enumerate(chunks):
        chunk['embedding'] = embeddings[i].tolist()

    return chunks


def init_pinecone_index():
    """Initialize Pinecone and create index if needed."""
    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY not found in environment variables")

    print(f"Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Check if index exists
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if PINECONE_INDEX_NAME not in existing_indexes:
        print(f"Creating index: {PINECONE_INDEX_NAME}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print("Index created successfully!")
    else:
        print(f"Index {PINECONE_INDEX_NAME} already exists")

    return pc.Index(PINECONE_INDEX_NAME)


def upload_to_pinecone(chunks: list[dict], index) -> int:
    """Upload chunks with embeddings to Pinecone."""
    print(f"Uploading {len(chunks)} vectors to Pinecone...")

    # Prepare vectors for upload
    vectors = []
    for chunk in chunks:
        vector = {
            'id': chunk['id'],
            'values': chunk['embedding'],
            'metadata': {
                'text': chunk['text'][:1000],  # Pinecone metadata limit
                'source_url': chunk['metadata']['source_url'],
                'title': chunk['metadata']['title'],
                'section': chunk['metadata']['section'],
                'chunk_index': chunk['metadata']['chunk_index'],
            }
        }
        vectors.append(vector)

    # Upload in batches
    total_uploaded = 0
    for i in range(0, len(vectors), BATCH_SIZE):
        batch = vectors[i:i + BATCH_SIZE]
        index.upsert(vectors=batch)
        total_uploaded += len(batch)
        print(f"  Uploaded {total_uploaded}/{len(vectors)} vectors")

    return total_uploaded


def verify_upload(index):
    """Verify the upload by checking index stats."""
    stats = index.describe_index_stats()
    print(f"\nIndex Statistics:")
    print(f"  Total vectors: {stats.total_vector_count}")
    print(f"  Dimension: {stats.dimension}")
    return stats.total_vector_count


def test_retrieval(index, query: str = "What curriculum does Sunmarke follow?"):
    """Test retrieval with a sample query."""
    print(f"\nTesting retrieval with query: '{query}'")

    # Generate query embedding
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode(query).tolist()

    # Query Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=3,
        include_metadata=True
    )

    print("\nTop 3 results:")
    for i, match in enumerate(results.matches):
        print(f"\n--- Result {i+1} (score: {match.score:.4f}) ---")
        print(f"Section: {match.metadata.get('section', 'N/A')}")
        print(f"Title: {match.metadata.get('title', 'N/A')}")
        print(f"Text: {match.metadata.get('text', 'N/A')[:200]}...")


def main():
    """Main entry point for embedding and upload."""
    print("=" * 60)
    print("Embedding Generator & Pinecone Uploader")
    print("=" * 60)

    # Load chunks
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks")

    # Generate embeddings
    chunks_with_embeddings = generate_embeddings(chunks)

    # Save embeddings locally (optional, for backup)
    output_path = "data/chunks_with_embeddings.json"
    # Note: Embeddings are large, so we skip saving the full file
    # but save just the count for verification
    print(f"\nGenerated embeddings for {len(chunks_with_embeddings)} chunks")

    # Initialize Pinecone
    index = init_pinecone_index()

    # Upload to Pinecone
    uploaded = upload_to_pinecone(chunks_with_embeddings, index)

    # Verify upload
    verify_upload(index)

    # Test retrieval
    test_retrieval(index)

    print("\n" + "=" * 60)
    print("Embedding and Upload Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
