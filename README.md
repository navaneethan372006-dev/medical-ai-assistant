# 🏥 Medical AI Assistant (Cloud-Based RAG + Voice)

A cloud-based AI-powered medical assistant built using Retrieval-Augmented Generation (RAG), Groq LLaMA3, and voice processing.

⚠️ **Disclaimer:**  
This project is for educational purposes only. It is not a substitute for professional medical advice.

---

## 🚀 Features

- 🔍 Retrieval-Augmented Generation (FAISS)
- ☁️ Cloud LLM (Groq - LLaMA3)
- 🎤 Speech-to-Text (Whisper / Google STT)
- 🔊 Text-to-Speech
- 🛡 Prompt Injection Protection
- ⚡ FastAPI Backend
- 📦 Modular Production-Level Structure

---

## 🏗 Architecture

User Voice  
↓  
Speech-to-Text  
↓  
Text Cleaning  
↓  
RAG (Vector Search - FAISS)  
↓  
Groq LLaMA3 (Cloud LLM)  
↓  
Text-to-Speech  
↓  
Voice Output  

---

## 🛠 Tech Stack

- Python
- FastAPI
- FAISS
- SentenceTransformers
- Groq API (LLaMA3)
- Whisper
- Uvicorn

---

## 📂 Project Structure
medical-ai-assistant/
│
├── app/
│   ├── main.py
│   ├── core/
│   │
│   ├── rag/
│   │
│   ├── llm/
│   │
│   └── voice/
│
├── data/
│
├── tests/
│
├── deployment/
│
├── requirements.txt
│
└── README.md