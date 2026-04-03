"""
This module handles splitting extracted text into smaller, overlapping chunks for embedding.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_text_chunks(text: str) -> list[str]:
    """
    Split the input text into manageable chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    # Split the text
    chunks = splitter.split_text(text)
    
    # Filter out any chunks shorter than 30 characters
    return [chunk for chunk in chunks if len(chunk) >= 30]

def get_chunk_stats(chunks: list[str]) -> dict:
    """
    Return basic statistics for the generated text chunks.
    """
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_chunk_length": 0,
            "min_length": 0,
            "max_length": 0
        }
        
    lengths = [len(chunk) for chunk in chunks]
    return {
        "total_chunks": len(chunks),
        "avg_chunk_length": int(sum(lengths) / len(lengths)),
        "min_length": min(lengths),
        "max_length": max(lengths)
    }
