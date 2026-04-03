"""
This module handles the embedding of text chunks into semantic vectors using HuggingFace models.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
import streamlit as st

@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """
    Load and return the all-MiniLM-L6-v2 sentence transformer model.
    Using @st.cache_resource for singleton model loading.
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Embedding model loaded.")
    return model

def embed_chunks(chunks: list[str]) -> np.ndarray:
    """
    Convert a list of text chunks into a numpy array of embeddings.
    Returns: np.ndarray of shape (len(chunks), 384)
    """
    model = load_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    return embeddings

def embed_query(query: str) -> np.ndarray:
    """
    Convert a single query string into a numpy array embedding.
    Returns: np.ndarray of shape (1, 384)
    """
    model = load_embedding_model()
    embedding = model.encode([query], show_progress_bar=False, convert_to_numpy=True)
    return embedding
