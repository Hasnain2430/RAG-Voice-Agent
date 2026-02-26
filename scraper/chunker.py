"""Text chunking for RAG pipeline."""

import json
import re
from typing import Generator
from pathlib import Path


class TextChunker:
    """Recursive character text splitter for creating chunks."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: list[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using separators."""
        final_chunks = []

        # Get the appropriate separator
        separator = separators[-1]
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        # Split by the separator
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        # Process each split
        good_splits = []
        for split in splits:
            if len(split) < self.chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged = self._merge_splits(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []

                if new_separators:
                    # Recursively split
                    other_chunks = self._split_text(split, new_separators)
                    final_chunks.extend(other_chunks)
                else:
                    final_chunks.append(split)

        if good_splits:
            merged = self._merge_splits(good_splits, separator)
            final_chunks.extend(merged)

        return final_chunks

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """Merge splits into chunks of appropriate size."""
        chunks = []
        current_chunk = []
        current_length = 0

        for split in splits:
            split_length = len(split)

            if current_length + split_length + len(separator) > self.chunk_size:
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                    # Keep overlap
                    overlap_text = separator.join(current_chunk)
                    if len(overlap_text) > self.chunk_overlap:
                        # Keep last portion for overlap
                        current_chunk = [overlap_text[-self.chunk_overlap:]]
                        current_length = len(current_chunk[0])
                    else:
                        current_chunk = []
                        current_length = 0

            current_chunk.append(split)
            current_length += split_length + len(separator)

        if current_chunk:
            chunks.append(separator.join(current_chunk))

        return chunks

    def split_text(self, text: str) -> list[str]:
        """Split text into chunks."""
        return self._split_text(text, self.separators)


def create_chunks_from_scraped_data(
    input_path: str = "data/scraped_content.json",
    output_path: str = "data/chunks.json",
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> list[dict]:
    """Create chunks from scraped content with metadata."""

    # Load scraped data
    with open(input_path, 'r', encoding='utf-8') as f:
        scraped_data = json.load(f)

    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_chunks = []
    chunk_id = 0

    for page in scraped_data:
        # Split the content into chunks
        text_chunks = chunker.split_text(page['content'])

        for i, chunk_text in enumerate(text_chunks):
            # Clean up the chunk
            chunk_text = chunk_text.strip()
            if len(chunk_text) < 50:  # Skip very small chunks
                continue

            chunk = {
                'id': f"chunk_{chunk_id}",
                'text': chunk_text,
                'metadata': {
                    'source_url': page['url'],
                    'title': page['title'],
                    'page_title': page['page_title'],
                    'section': page['section'],
                    'chunk_index': i,
                    'total_chunks': len(text_chunks),
                }
            }
            all_chunks.append(chunk)
            chunk_id += 1

    # Save chunks
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"Created {len(all_chunks)} chunks from {len(scraped_data)} pages")
    print(f"Saved to {output_path}")

    # Print statistics
    avg_length = sum(len(c['text']) for c in all_chunks) / len(all_chunks) if all_chunks else 0
    print(f"Average chunk length: {avg_length:.0f} characters")

    return all_chunks


def main():
    """Main entry point for chunking."""
    print("=" * 60)
    print("Text Chunker")
    print("=" * 60)

    chunks = create_chunks_from_scraped_data(
        chunk_size=500,
        chunk_overlap=50
    )

    # Show sample chunks
    print("\n" + "=" * 60)
    print("Sample Chunks:")
    print("=" * 60)

    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} ---")
        print(f"ID: {chunk['id']}")
        print(f"Section: {chunk['metadata']['section']}")
        print(f"Title: {chunk['metadata']['title']}")
        print(f"Text preview: {chunk['text'][:200]}...")


if __name__ == "__main__":
    main()
