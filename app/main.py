from stt import speech_to_text
from text_cleaner import clean_text
from system_rules import apply_system_rules
from rewriter import rewrite_query
from rag import retrieve_context
from llm import generate_answer
from tts import text_to_speech

def voice_pipeline(audio_chunk):

    # 1. Speech to Text
    raw_text = speech_to_text(audio_chunk)

    # 2. Clean text
    cleaned_text = clean_text(raw_text)

    # 3. Apply system rules / prompt injection protection
    safe_text = apply_system_rules(cleaned_text)

    # 4. Query rewriting (optional)
    rewritten_query = rewrite_query(safe_text)

    # 5. Vector search (RAG)
    context = retrieve_context(rewritten_query)

    # 6. LLM reasoning
    answer = generate_answer(rewritten_query, context)

    # 7. Convert to speech
    audio_reply = text_to_speech(answer)

    return audio_reply