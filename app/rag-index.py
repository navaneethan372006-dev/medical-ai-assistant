import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
import pickle

# Load Excel source
df = pd.read_excel("data/Full_Medical_RAG_Source.xlsx")


# Convert each row into a retrievable text chunk
documents = []
for _, row in df.iterrows():
    doc = f"""
    Disease: {row['Disease']}
    Symptoms: {row['Symptoms']}
    Patient Keywords: {row['Patient_Keywords']}
    Required Questions: {row['Required_Questions']}
    Nurse Followups: {row['Nurse_Followups']}
    Critical Indicators: {row['Critical_Indicators']}
    Doctor Notes: {row['Doctor_Notes']}
    """
    documents.append(doc.strip())

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(documents)

# Create FAISS vector DB
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Save index + documents
faiss.write_index(index, "medical_index.faiss")
with open("medical_docs.pkl", "wb") as f:
    pickle.dump(documents, f)

print("✅ RAG index created successfully")
