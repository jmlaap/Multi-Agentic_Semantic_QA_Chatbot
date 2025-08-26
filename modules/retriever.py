#modules/retriever.py
import numpy as np

def cosine_similarity(a, b):
    vec1, vec2 = np.array(a), np.array(b)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def find_best_chunks(query_vec, chunk_vectors, chunk_texts, top_n=3):
    similarities = [cosine_similarity(query_vec, vec) for vec in chunk_vectors]
    sorted_indices = np.argsort(similarities)[::-1]
    top_chunks = [chunk_texts[i] for i in sorted_indices[:top_n]]
    return top_chunks
