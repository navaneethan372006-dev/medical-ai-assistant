import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import subprocess
import json

# ==============================
# 1️⃣ LOAD VECTOR DATABASE
# ==============================

index = faiss.read_index("medical_index.faiss")

with open("medical_docs.pkl", "rb") as f:
    documents = pickle.load(f)

print("FAISS index loaded")
print("Number of documents:", len(documents))
print("Index dimension:", index.d)

# ==============================
# 2️⃣ LOAD EMBEDDING MODEL
# ==============================

embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ==============================
# 3️⃣ PATIENT INPUT
# ==============================

patient_text = "I feel breathless and chest tightness since morning"

# ==============================
# 4️⃣ EMBEDDING + DIMENSION CHECK
# ==============================

query_embedding = embedder.encode([patient_text])
query_embedding = np.array(query_embedding).astype("float32")

print("Embedding dimension:", query_embedding.shape[1])

if query_embedding.shape[1] != index.d:
    raise ValueError("Embedding dimension does NOT match FAISS index dimension!")

# ==============================
# 5️⃣ RETRIEVE TOP K DOCUMENTS
# ==============================

k = 3  # safer than 1
D, I = index.search(query_embedding, k)

retrieved_contexts = []
similarity_threshold = 0.3  # adjust based on testing

for score, idx in zip(D[0], I[0]):
    if idx != -1:
        if score >= similarity_threshold:
            retrieved_contexts.append(documents[idx])

if len(retrieved_contexts) == 0:
    context = "Insufficient medical context retrieved."
else:
    context = "\n\n".join(retrieved_contexts)

# ==============================
# 6️⃣ EMERGENCY KEYWORD DETECTION
# ==============================

emergency_keywords = [
    "chest pain",
    "chest tightness",
    "breathless",
    "shortness of breath",
    "unconscious",
    "severe bleeding"
]

emergency_flag = any(word in patient_text.lower() for word in emergency_keywords)

# ==============================
# 7️⃣ BUILD SAFE PROMPT
# ==============================

prompt = f"""
You are a clinical decision-support AI.

STRICT RULES:
- Use ONLY the provided medical context.
- If information is missing, say "Insufficient medical context".
- Do NOT hallucinate.
- Output strictly in valid JSON format.

Medical Context:
{context}

Patient Complaint:
{patient_text}

Emergency Flag: {emergency_flag}

Tasks:
Return output in this JSON format:

{{
  "likely_condition": "",
  "confidence_level": "Low/Medium/High",
  "follow_up_questions": [],
  "critical_warnings": [],
  "doctor_summary": ""
}}

If Emergency Flag is True, clearly mention immediate medical attention in critical_warnings.
"""

# ==============================
# 8️⃣ CALL LOCAL LLM (OLLAMA)
# ==============================

try:
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True,
        timeout=120
    )

    output = result.stdout.strip()

    print("\n🧠 LOCAL LLM OUTPUT:\n")
    print(output)

    # Optional: Validate JSON
    try:
        parsed = json.loads(output)
        print("\n✅ Valid JSON Output")
    except:
        print("\n⚠️ Output is not valid JSON")

except subprocess.TimeoutExpired:
    print("❌ LLM request timed out.")
except Exception as e:
    print("❌ Error:", str(e))