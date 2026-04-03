"""
This module manages the vector search engine (FAISS) for efficient similarity search.
"""

import faiss
import numpy as np
from modules.embedder import embed_chunks, embed_query

def build_faiss_index(chunks: list[str]) -> tuple[faiss.IndexFlatL2, list[str]]:
    """
    Build a FAISS index from a list of text chunks.
    Returns: A tuple of (faiss_index, original_chunks_list)
    """
    if not chunks:
        raise ValueError("No chunks provided to index.")
        
    # Get embeddings and ensure float32
    embeddings = embed_chunks(chunks).astype('float32')
    
    # Initialize FAISS index
    dimension = 384
    index = faiss.IndexFlatL2(dimension)
    
    # Add embeddings to the index
    index.add(embeddings)
    
    return index, chunks

def search_index(query: str, index: faiss.IndexFlatL2, chunks: list[str], top_k: int = 5) -> list[str]:
    """
    Search the FAISS index for relevant text chunks based on the query.
    Returns: A list of relevant chunk strings.
    """
    if index is None:
        raise ValueError("Index has not been built yet.")
        
    # Get query embedding and ensure float32
    query_embedding = embed_query(query).astype('float32')
    
    # Search index for top_k results
    distances, indices = index.search(query_embedding, top_k)
    
    # Retrieve original text chunks, filtering out invalid indices (-1)
    relevant_chunks = []
    for idx in indices[0]:
        if idx != -1 and idx < len(chunks):
            relevant_chunks.append(chunks[idx])
            
    return relevant_chunks
