"""Retrieval service for querying Pinecone vector database."""

from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dataclasses import dataclass

from app.utils.config import Config


@dataclass
class RetrievalResult:
    """Result from a retrieval query."""
    chunks: list[str]
    metadata: list[dict]
    scores: list[float]


class RetrievalService:
    """Service for retrieving relevant context from Pinecone."""

    def __init__(self):
        self.config = Config()
        self.embedding_model = None
        self.pinecone_client = None
        self.index = None
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the retrieval service."""
        try:
            # Load embedding model
            print(f"Loading embedding model: {self.config.EMBEDDING_MODEL}")
            self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)

            # Initialize Pinecone
            print("Connecting to Pinecone...")
            self.pinecone_client = Pinecone(api_key=self.config.PINECONE_API_KEY)
            self.index = self.pinecone_client.Index(self.config.PINECONE_INDEX_NAME)

            # Verify connection
            stats = self.index.describe_index_stats()
            print(f"Connected to index with {stats.total_vector_count} vectors")

            self._initialized = True
            return True

        except Exception as e:
            print(f"Failed to initialize retrieval service: {e}")
            return False

    def embed_query(self, query: str) -> list[float]:
        """Convert a query string to an embedding vector."""
        if not self._initialized:
            self.initialize()

        embedding = self.embedding_model.encode(query)
        return embedding.tolist()

    def retrieve(self, query: str, top_k: int = None) -> RetrievalResult:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: The user's question
            top_k: Number of results to return (default from config)

        Returns:
            RetrievalResult with chunks, metadata, and scores
        """
        if not self._initialized:
            self.initialize()

        if top_k is None:
            top_k = self.config.TOP_K_RESULTS

        # Generate query embedding
        query_embedding = self.embed_query(query)

        # Query Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )

        # Extract results
        chunks = []
        metadata = []
        scores = []

        for match in results.matches:
            chunks.append(match.metadata.get("text", ""))
            metadata.append({
                "title": match.metadata.get("title", ""),
                "section": match.metadata.get("section", ""),
                "url": match.metadata.get("url", ""),
                "chunk_index": match.metadata.get("chunk_index", 0)
            })
            scores.append(match.score)

        return RetrievalResult(
            chunks=chunks,
            metadata=metadata,
            scores=scores
        )

    def retrieve_with_context(self, query: str, top_k: int = None,
                               min_score: float = 0.3) -> tuple[list[str], list[dict]]:
        """
        Retrieve chunks and filter by minimum score.

        Args:
            query: The user's question
            top_k: Number of results to return
            min_score: Minimum similarity score to include

        Returns:
            Tuple of (filtered chunks, filtered metadata)
        """
        result = self.retrieve(query, top_k)

        # Filter by minimum score
        filtered_chunks = []
        filtered_metadata = []

        for chunk, meta, score in zip(result.chunks, result.metadata, result.scores):
            if score >= min_score:
                filtered_chunks.append(chunk)
                filtered_metadata.append(meta)

        return filtered_chunks, filtered_metadata


# Global retrieval service instance
_retrieval_service: RetrievalService | None = None


def get_retrieval_service() -> RetrievalService:
    """Get or create the global retrieval service instance."""
    global _retrieval_service
    if _retrieval_service is None:
        _retrieval_service = RetrievalService()
    return _retrieval_service
