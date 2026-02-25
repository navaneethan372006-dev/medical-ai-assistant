import whisper

model = whisper.load_model("base")

def speech_to_text(audio_chunk):
    result = model.transcribe(audio_chunk)
    return result["text"]