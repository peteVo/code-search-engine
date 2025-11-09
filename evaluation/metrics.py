import numpy as np

def recall_at_k(relevant, retrieved, k=10):
    return int(relevant in retrieved[:k])

def mrr_at_k(relevant, retrieved, k=10):
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id == relevant:
            return 1.0 / (i + 1)
    return 0.0

def ndcg_at_k(relevant, retrieved, k=10):
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id == relevant:
            return 1.0 / np.log2(i + 2)
    return 0.0
