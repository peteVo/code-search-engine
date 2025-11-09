import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets import load_dataset
from search_engine.embedder import load_model, encode_text
from search_engine.index import setup_qdrant, upload_documents
from evaluation.metrics import recall_at_k, mrr_at_k, ndcg_at_k

dataset = load_dataset("gonglinyuan/CoSQA", split="validation")
model = load_model()
client = setup_qdrant(384)

documents = [item["code"] for item in dataset]
queries = [item["doc"] for item in dataset]
embeddings = encode_text(model, documents)
upload_documents(client, embeddings, documents)

recalls, mrrs, ndcgs = [], [], []

for i, query in enumerate(queries[:100]):
    query_vector = encode_text(model, [query])[0]
    results = client.search("code_search", query_vector=query_vector, limit=10)
    retrieved_ids = [r.id for r in results]
    recalls.append(recall_at_k(i, retrieved_ids))
    mrrs.append(mrr_at_k(i, retrieved_ids))
    ndcgs.append(ndcg_at_k(i, retrieved_ids))

print("Recall@10:", sum(recalls)/len(recalls))
print("MRR@10:", sum(mrrs)/len(mrrs))
print("NDCG@10:", sum(ndcgs)/len(ndcgs))
