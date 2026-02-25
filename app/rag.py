import faiss
import pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("faiss_index.index")

with open("documents.pkl", "rb") as f:
    documents = pickle.load(f)

def retrieve_context(query):
    embedding = model.encode([query])
    D, I = index.search(embedding, k=3)

    context = ""
    for idx in I[0]:
        context += documents[idx] + "\n"

    return context