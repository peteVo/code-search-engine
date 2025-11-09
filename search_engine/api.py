from flask import Flask, request, jsonify
from embedder import load_model, encode_text
from index import setup_qdrant, upload_documents

app = Flask(__name__)
model = load_model()
client = setup_qdrant(384)

# Sample documents
documents = [
    "def add(a, b): return a + b",
    "def sort_list(lst): return sorted(lst)",
    "def multiply(x, y): return x * y"
]
embeddings = encode_text(model, documents)
upload_documents(client, embeddings, documents)

@app.route("/search", methods=["POST"])
def search():
    query = request.json["query"]
    query_vector = encode_text(model, [query])[0]
    results = client.search(collection_name="code_search", query_vector=query_vector, limit=5)
    return jsonify([r.payload["code"] for r in results])

if __name__ == "__main__":
    app.run(debug=True)
