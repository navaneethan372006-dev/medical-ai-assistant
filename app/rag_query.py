import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load vector DB + docs
index = faiss.read_index("medical_index.faiss")
with open("medical_docs.pkl", "rb") as f:
    documents = pickle.load(f)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Patient speech (from audio → text)
patient_text = "I am feeling breathless and chest tightness since morning"

# Convert query to embedding
query_embedding = model.encode([patient_text])

# Search
D, I = index.search(query_embedding, k=1)

print("\n🔍 RAG MATCH RESULT:\n")
print(documents[I[0][0]])
