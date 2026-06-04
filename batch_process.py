"""
Скрипт для пакетной обработки аудиофайлов.
Обрабатывает список аудиофайлов, выполняет суммаризацию и сохраняет результаты.
"""

import os
import json
import pandas as pd
from datetime import datetime
from summarizer import AudioSummarizer


class BatchProcessor:
    """Класс для пакетной обработки аудиофайлов."""

    def __init__(self, output_dir="batch_results"):
        """
        Args:
            output_dir: директория для сохранения результатов
        """
        self.output_dir = output_dir
        self.summarizer = AudioSummarizer(
            beta=[0.2, 0.25, 0.3, -0.15],
            lambd=0.5,
            delta=0.1,
            theta=0.6,
            alpha=0.7,
            L=2
        )

        # Создание директории для результатов
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "transcripts"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "summaries"), exist_ok=True)

    def process_single_file(self, audio_path, k=5):
        """
        Обработка одного аудиофайла.

        Args:
            audio_path: путь к аудиофайлу
            k: количество предложений в реферате

        Returns:
            словарь с результатами
        """
        print(f"\n{'=' * 60}")
        print(f"Обработка: {os.path.basename(audio_path)}")
        print(f"{'=' * 60}")

        try:
            result = self.summarizer.summarize(audio_path, k=k)

            return {
                'audio_file': os.path.basename(audio_path),
                'full_text': result['full_text'],
                'summary': ' '.join(result['summary']),
                'summary_sentences': result['summary'],
                'num_sentences': len(result['sentences']),
                'num_summary_sentences': len(result['summary']),
                'scores': result['scores'].tolist() if hasattr(result['scores'], 'tolist') else result['scores'],
                'selected_indices': result['selected_indices'],
                'status': 'success'
            }
        except Exception as e:
            print(f"  ОШИБКА: {e}")
            return {
                'audio_file': os.path.basename(audio_path),
                'full_text': '',
                'summary': '',
                'summary_sentences': [],
                'num_sentences': 0,
                'num_summary_sentences': 0,
                'scores': [],
                'selected_indices': [],
                'status': 'error',
                'error_message': str(e)
            }

    def process_batch(self, audio_files, k=5, save_individual=True, save_combined=True):
        """
        Пакетная обработка списка аудиофайлов.

        Args:
            audio_files: список путей к аудиофайлам
            k: количество предложений в реферате
            save_individual: сохранять ли отдельные файлы для каждого аудио
            save_combined: сохранять ли объединённый файл со всеми результатами

        Returns:
            список результатов
        """
        print("=" * 60)
        print("ПАКЕТНАЯ ОБРАБОТКА АУДИОФАЙЛОВ")
        print("=" * 60)
        print(f"\nВсего файлов: {len(audio_files)}")
        print(f"Длина реферата: {k} предложений")
        print(f"Директория результатов: {self.output_dir}")

        results = []

        for i, audio_path in enumerate(audio_files, 1):
            print(f"\n[{i}/{len(audio_files)}]")

            if not os.path.exists(audio_path):
                print(f"  Файл не найден: {audio_path}")
                results.append({
                    'audio_file': os.path.basename(audio_path),
                    'full_text': '',
                    'summary': '',
                    'summary_sentences': [],
                    'num_sentences': 0,
                    'num_summary_sentences': 0,
                    'scores': [],
                    'selected_indices': [],
                    'status': 'file_not_found'
                })
                continue

            result = self.process_single_file(audio_path, k=k)
            results.append(result)

            # Сохранение индивидуальных результатов
            if save_individual and result['status'] == 'success':
                self.save_individual_result(result)

        # Статистика
        self.print_statistics(results)

        # Сохранение объединённых результатов
        if save_combined:
            self.save_combined_results(results)

        return results

    def save_individual_result(self, result):
        """
        Сохранение результата для одного аудиофайла в отдельные файлы.
        """
        base_name = os.path.splitext(result['audio_file'])[0]

        # Сохранение полной транскрибации
        transcript_path = os.path.join(self.output_dir, "transcripts", f"{base_name}_transcript.txt")
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write(result['full_text'])

        # Сохранение реферата
        summary_path = os.path.join(self.output_dir, "summaries", f"{base_name}_summary.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(result['summary'])

        # Сохранение подробного результата в JSON
        json_path = os.path.join(self.output_dir, f"{base_name}_result.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            # Преобразование numpy типов
            result_copy = result.copy()
            if 'scores' in result_copy and result_copy['scores']:
                result_copy['scores'] = [float(x) for x in result_copy['scores']]
            if 'selected_indices' in result_copy:
                result_copy['selected_indices'] = [int(x) for x in result_copy['selected_indices']]
            json.dump(result_copy, f, ensure_ascii=False, indent=2)

        print(f"    Сохранено:")
        print(f"      - {transcript_path}")
        print(f"      - {summary_path}")
        print(f"      - {json_path}")

    def save_combined_results(self, results):
        """
        Сохранение всех результатов в объединённые файлы.
        """
        # Сохранение в JSON
        json_path = os.path.join(self.output_dir, "all_results.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            # Преобразование numpy типов
            results_copy = []
            for r in results:
                r_copy = r.copy()
                if 'scores' in r_copy and r_copy['scores']:
                    r_copy['scores'] = [float(x) for x in r_copy['scores']] if isinstance(r_copy['scores'], list) else \
                    r_copy['scores']
                if 'selected_indices' in r_copy:
                    r_copy['selected_indices'] = [int(x) for x in r_copy['selected_indices']]
                results_copy.append(r_copy)
            json.dump(results_copy, f, ensure_ascii=False, indent=2)

        print(f"\nСохранён объединённый JSON: {json_path}")

        # Сохранение в CSV
        csv_data = []
        for r in results:
            csv_data.append({
                'audio_file': r['audio_file'],
                'status': r.get('status', 'unknown'),
                'num_sentences': r.get('num_sentences', 0),
                'num_summary_sentences': r.get('num_summary_sentences', 0),
                'full_text_length': len(r.get('full_text', '')),
                'summary_length': len(r.get('summary', '')),
                'summary_preview': r.get('summary', '')[:100] + '...' if len(r.get('summary', '')) > 100 else r.get(
                    'summary', '')
            })

        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(self.output_dir, "all_results.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"Сохранён объединённый CSV: {csv_path}")

        # Сохранение в Excel
        try:
            excel_path = os.path.join(self.output_dir, "all_results.xlsx")
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                # Лист с общей информацией
                df.to_excel(writer, sheet_name='Общая информация', index=False)

                # Лист с полными текстами
                full_texts_df = pd.DataFrame([{
                    'audio_file': r['audio_file'],
                    'full_text': r.get('full_text', ''),
                    'summary': r.get('summary', '')
                } for r in results])
                full_texts_df.to_excel(writer, sheet_name='Полные тексты', index=False)

            print(f"Сохранён объединённый Excel: {excel_path}")
        except Exception as e:
            print(f"  Excel не сохранён (требуется openpyxl): {e}")

    def print_statistics(self, results):
        """
        Вывод статистики по обработке.
        """
        print("\n" + "=" * 60)
        print("СТАТИСТИКА ОБРАБОТКИ")
        print("=" * 60)

        successful = [r for r in results if r.get('status') == 'success']
        failed = [r for r in results if r.get('status') != 'success']

        print(f"\nУспешно обработано: {len(successful)}/{len(results)}")
        print(f"Ошибок: {len(failed)}")

        if failed:
            print("\nФайлы с ошибками:")
            for r in failed:
                print(f"  - {r['audio_file']}: {r.get('error_message', r.get('status', 'unknown'))}")

        if successful:
            avg_sentences = sum(r['num_sentences'] for r in successful) / len(successful)
            avg_summary_len = sum(len(r['summary'].split()) for r in successful) / len(successful)

            print(f"\nСреднее количество предложений в аудио: {avg_sentences:.1f}")
            print(f"Средняя длина реферата (слов): {avg_summary_len:.1f}")

    def create_dataset(self, results, output_format='json'):
        """
        Создание датасета для дальнейшего использования.

        Args:
            results: список результатов
            output_format: 'json', 'csv', 'jsonl' (JSON Lines)
        """
        dataset_path = os.path.join(self.output_dir, f"dataset.{output_format}")

        if output_format == 'json':
            with open(dataset_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

        elif output_format == 'csv':
            df = pd.DataFrame([{
                'id': i,
                'audio_file': r['audio_file'],
                'full_text': r.get('full_text', ''),
                'summary': r.get('summary', ''),
                'num_sentences': r.get('num_sentences', 0),
                'num_summary_sentences': r.get('num_summary_sentences', 0)
            } for i, r in enumerate(results)])
            df.to_csv(dataset_path, index=False, encoding='utf-8-sig')

        elif output_format == 'jsonl':
            with open(dataset_path, 'w', encoding='utf-8') as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')

        print(f"\nДатасет сохранён: {dataset_path}")
        return dataset_path


def load_audio_files_from_folder(folder_path, extensions=None):
    """
    Загрузка списка аудиофайлов из папки.

    Args:
        folder_path: путь к папке
        extensions: список расширений (по умолчанию ['.wav', '.mp3', '.m4a', '.flac'])

    Returns:
        список путей к аудиофайлам
    """
    if extensions is None:
        extensions = ['.wav', '.mp3', '.m4a', '.flac']

    audio_files = []
    for file in os.listdir(folder_path):
        if any(file.lower().endswith(ext) for ext in extensions):
            audio_files.append(os.path.join(folder_path, file))

    return sorted(audio_files)


def main():
    """Основная функция."""


    # НАСТРОЙКА: список аудиофайлов для обработки
    # # СПОСОБ 1: Явный список файлов
    # audio_files = [
    #     "segment_001.wav",
    #     "segment_002.wav",
    #     "segment_003.wav",
    #     ...
    # ]

    # СПОСОБ 2: Загрузка всех файлов из папки
    audio_files = load_audio_files_from_folder("./data_evaluate", extensions=['.wav', '.mp3'])



    # ПАРАМЕТРЫ ОБРАБОТКИ
    k = 6  # количество предложений в реферате
    output_dir = "batch_results"  # директория для сохранения результатов


    # ЗАПУСК ОБРАБОТКИ
    if not audio_files:
        print("ОШИБКА: Список аудиофайлов пуст!")
        print("Добавьте файлы в список audio_files или укажите папку с файлами.")
        return

    print("=" * 60)
    print("ПАКЕТНАЯ ОБРАБОТКА АУДИОФАЙЛОВ")
    print("=" * 60)
    print(f"\nФайлы для обработки ({len(audio_files)}):")
    for f in audio_files:
        print(f"  - {f}")

    # Инициализация процессора
    processor = BatchProcessor(output_dir=output_dir)

    # Запуск обработки
    results = processor.process_batch(
        audio_files=audio_files,
        k=k,
        save_individual=True,
        save_combined=True
    )

    # Создание датасета в разных форматах
    print("\n" + "=" * 60)
    print("СОЗДАНИЕ ДАТАСЕТА")
    print("=" * 60)

    processor.create_dataset(results, output_format='json')
    processor.create_dataset(results, output_format='csv')
    processor.create_dataset(results, output_format='jsonl')

    print("\n" + "=" * 60)
    print("=" * 60)
    print(f"\nРезультаты сохранены в папке: {output_dir}")
    print("\nСтруктура папки:")
    print(f"  {output_dir}/")
    print(f"    transcripts/     # папка с полными транскрибациями")
    print(f"    summaries/       # папка с рефератами")
    print(f"    *_result.json    # подробные результаты по каждому файлу")
    print(f"    all_results.json # все результаты в одном файле")
    print(f"    all_results.csv  # таблица с результатами")
    print(f"    all_results.xlsx # Excel с результатами")
    print(f"    dataset.json     # датасет в JSON")
    print(f"    dataset.csv      # датасет в CSV")
    print(f"    dataset.jsonl    # датасет в JSON Lines")


if __name__ == "__main__":
    main()