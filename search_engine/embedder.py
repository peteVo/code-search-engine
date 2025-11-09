from sentence_transformers import SentenceTransformer

def load_model(model_name="all-MiniLM-L6-v2"):
    return SentenceTransformer(model_name)

def encode_text(model, texts):
    return model.encode(texts, convert_to_numpy=True)
