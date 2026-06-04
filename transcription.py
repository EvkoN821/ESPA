"""
Модуль транскрибации аудио в текст с временными метками
"""
import whisper
from nltk.tokenize import sent_tokenize


def transcribe_audio(audio_path: str, model_size: str = "small") -> dict:
    """
    Транскрибация речи в текст с временными метками.

    Args:
        audio_path: путь к аудиофайлу
        model_size: размер модели Whisper (tiny, base, small, medium, large)

    Returns:
        словарь с текстом и сегментами
    """
    print(f"  Загрузка модели Whisper ({model_size})...")
    model = whisper.load_model(model_size)
    print(f"  Транскрибация: {audio_path}")
    result = model.transcribe(audio_path, word_timestamps=True)

    segments = []
    for seg in result["segments"]:
        segments.append({
            "text": seg["text"].strip(),
            "start": seg["start"],
            "end": seg["end"],
            "words": seg.get("words", [])
        })

    return {
        "text": result["text"],
        "segments": segments,
        "language": result["language"]
    }


def segment_sentences(transcription_result: dict) -> list:
    """
    Разбивка текста на предложения с сохранением временных меток.

    Args:
        transcription_result: результат транскрибации

    Returns:
        список предложений с временными метками
    """
    segments = transcription_result["segments"]
    sentences_with_time = []

    for seg in segments:
        text = seg["text"]
        sentences = sent_tokenize(text)

        if len(sentences) == 1:
            sentences_with_time.append({
                "text": sentences[0],
                "start": seg["start"],
                "end": seg["end"],
                "words": seg.get("words", [])
            })
        else:
            duration = seg["end"] - seg["start"]
            char_len = len(text)
            pos = 0

            for sent in sentences:
                sent_len = len(sent)
                start_time = seg["start"] + (pos / char_len) * duration
                end_time = seg["start"] + ((pos + sent_len) / char_len) * duration

                sent_words = []
                for w in seg.get("words", []):
                    if start_time <= w.get("end", start_time) <= end_time:
                        sent_words.append(w)

                sentences_with_time.append({
                    "text": sent,
                    "start": start_time,
                    "end": end_time,
                    "words": sent_words
                })
                pos += sent_len + 1

    return sentences_with_time