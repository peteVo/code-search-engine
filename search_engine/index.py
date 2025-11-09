from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

def setup_qdrant(embedding_size):
    client = QdrantClient(":memory:")
    client.recreate_collection(
        collection_name="code_search",
        vectors_config=VectorParams(size=embedding_size, distance=Distance.COSINE)
    )
    return client

def upload_documents(client, embeddings, documents):
    points = [
        PointStruct(id=i, vector=embeddings[i], payload={"code": documents[i]})
        for i in range(len(documents))
    ]
    client.upsert(collection_name="code_search", points=points)
