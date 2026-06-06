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
    # Получаем полный текст и разбиваем на предложения
    full_text = transcription_result["text"]
    sentences = sent_tokenize(full_text)
    
    # Собираем все слова из всех сегментов
    all_words = []
    for seg in transcription_result["segments"]:
        all_words.extend(seg.get("words", []))
    
    sentences_with_time = []
    i = -1
    
    for sen in sentences:
        lsen = sen.split()
        if not lsen:
            continue
        
        i += 1
        start_ind = i
        i += len(lsen) - 1
        end_ind = i
        
        if end_ind >= len(all_words):
            end_ind = len(all_words) - 1
        
        if start_ind < len(all_words) and end_ind < len(all_words):
            # Находим слова, попадающие в этот диапазон
            sent_words = []
            start_time = all_words[start_ind]["start"]
            end_time = all_words[end_ind]["end"]
            
            for w in all_words[start_ind:end_ind + 1]:
                sent_words.append(w)
            
            sentences_with_time.append({
                "text": sen,
                "start": start_time,
                "end": end_time,
                "words": sent_words
            })
    
    return sentences_with_time
