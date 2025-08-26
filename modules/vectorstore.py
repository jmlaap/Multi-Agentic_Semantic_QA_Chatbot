#modules/vectorstore.py
from typing import List, Optional, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import uuid
import os

class QdrantVectorStore:
    def __init__(self, collection_name: str, vector_size: int, location: str = ":memory:", client: Optional[QdrantClient] = None):
        # location=":memory:" uses embedded (in-memory) Qdrant
        # To persist locally, pass a filesystem path like "./qdrant_data"
        # Ensure directory exists for persistence
        self._owns_client = False
        if client is not None:
            self.client = client
        else:
            if location != ":memory:":
                os.makedirs(location, exist_ok=True)
            # Initialize embedded/local client via path
            self.client = QdrantClient(path=location)
            self._owns_client = True
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._ensure_collection()

    def _ensure_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    def count(self) -> int:
        return self.client.count(self.collection_name, exact=True).count

    def upsert_texts(self, texts: List[str], embeddings: List[List[float]], payloads: Optional[List[Dict[str, Any]]] = None) -> None:
        points = []
        for idx, (text, vector) in enumerate(zip(texts, embeddings)):
            point_id = str(uuid.uuid4())
            payload = {"text": text}
            if payloads and idx < len(payloads) and payloads[idx]:
                payload.update(payloads[idx])
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))
        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)

    def query_by_vector(self, vector: List[float], top_k: int = 3, session_id: Optional[str] = None) -> List[str]:
        query_filter = None
        if session_id:
            query_filter = Filter(must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))])
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=vector,
            query_filter=query_filter,
            limit=top_k,
        )
        return [hit.payload.get("text", "") for hit in search_result]

    def clear(self):
        self.client.delete_collection(self.collection_name)
        self._ensure_collection() 