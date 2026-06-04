"""
Скрипт для настройки весовых коэффициентов паралингвистических признаков
с использованием модифицированного алгоритма Policy Gradient.

Реализована настройка трёх конфигураций:
- стандартная (general)
- для научных выступлений (scientific)
- для неформального общения (casual)

Ограничение: сумма модулей весов (для паралингвистических признаков) = 1
"""

import numpy as np
import random
import json
import os
from typing import List, Dict, Tuple, Optional
from rouge_score import rouge_scorer
from sklearn.preprocessing import MinMaxScaler


class PolicyGradientOptimizer:
    """
    Модифицированный алгоритм Policy Gradient для подбора весов.

    Особенности:
    - упрощённый расчёт градиента (прямая оптимизация по ROUGE-L)
    - исключена базовая линия (абсолютные значения награды стабильны)
    - exploration через гауссовский шум с адаптивным масштабом
    """

    def __init__(self,
                 initial_weights: np.ndarray,
                 learning_rate: float = 0.01,
                 noise_scale: float = 0.1,
                 noise_decay: float = 0.995,
                 rougel_threshold: float = 0.001):
        """
        Args:
            initial_weights: начальные веса паралингвистических признаков
            learning_rate: скорость обучения
            noise_scale: начальный масштаб шума для exploration
            noise_decay: затухание шума с каждой эпохой
            rougel_threshold: порог остановки по ROUGE-L
        """
        self.weights = np.array(initial_weights, dtype=np.float64)
        self.best_weights = self.weights.copy()
        self.best_score = 0.0
        self.learning_rate = learning_rate
        self.noise_scale = noise_scale
        self.initial_noise_scale = noise_scale
        self.noise_decay = noise_decay
        self.rougel_threshold = rougel_threshold
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

    def _apply_constraint(self, weights: np.ndarray) -> np.ndarray:
        """
        Применение ограничения: сумма модулей весов равна 1.
        """
        sum_abs = np.sum(np.abs(weights))
        if sum_abs > 0:
            weights = weights / sum_abs
        return weights

    def _add_noise(self, scale: float) -> np.ndarray:
        """
        Добавление гауссовского шума для exploration.
        """
        noise = np.random.normal(0, scale, size=len(self.weights))
        new_weights = self.weights + noise
        return self._apply_constraint(new_weights)

    def compute_score(self,
                      sentences: List[str],
                      text_scores: np.ndarray,
                      para_features: np.ndarray,
                      references: List[str],
                      weights: np.ndarray,
                      k: int = 5) -> float:
        """
        Вычисление награды (ROUGE-L F1) для заданной конфигурации весов.

        Args:
            sentences: список предложений
            text_scores: предварительно вычисленные текстовые оценки (T_base)
            para_features: матрица паралингвистических признаков
            references: эталонные рефераты
            weights: веса паралингвистических признаков
            k: количество предложений в реферате

        Returns:
            среднее значение ROUGE-L F1
        """
        # Вычисление модулятора
        modulator = np.exp(para_features @ weights)

        # Итоговые оценки (позиционный вес и аномалия здесь опущены для упрощения)
        scores = text_scores * modulator

        # Отбор топ-k предложений
        selected_indices = np.argsort(scores)[-k:][::-1]
        hypothesis = ' '.join([sentences[i] for i in sorted(selected_indices)])

        # Вычисление ROUGE-L
        rouge_scores = []
        for ref in references:
            score = self.rouge_scorer.score(ref, hypothesis)
            rouge_scores.append(score['rougeL'].fmeasure)

        return np.mean(rouge_scores)

    def step(self,
             sentences: List[str],
             text_scores: np.ndarray,
             para_features: np.ndarray,
             references: List[str],
             k: int = 5) -> Tuple[float, float]:
        """
        Один шаг оптимизации.

        Returns:
            (reward, rouge_l_score) для текущего шага
        """
        # Exploration: пробуем вариант с шумом
        candidate_weights = self._add_noise(self.noise_scale)
        candidate_score = self.compute_score(
            sentences, text_scores, para_features, references,
            candidate_weights, k
        )

        # Текущая оценка
        current_score = self.compute_score(
            sentences, text_scores, para_features, references,
            self.weights, k
        )

        # Обновление весов (упрощённый градиентный шаг)
        advantage = candidate_score - current_score
        if advantage > 0:
            # Прямая оптимизация: смещаем веса в сторону лучшего варианта
            update = self.learning_rate * advantage * (candidate_weights - self.weights)
            self.weights = self._apply_constraint(self.weights + update)
            reward = candidate_score
        else:
            reward = current_score

        # Сохранение лучшей конфигурации
        if reward > self.best_score:
            self.best_score = reward
            self.best_weights = self.weights.copy()

        return reward, current_score

    def train(self,
              sentences: List[str],
              text_scores: np.ndarray,
              para_features: np.ndarray,
              references: List[str],
              k: int = 5,
              epochs: int = 100,
              verbose: bool = True) -> Tuple[np.ndarray, List[float]]:
        """
        Полный цикл обучения.

        Returns:
            (best_weights, history) — лучшие веса и история наград
        """
        history = []

        for epoch in range(epochs):
            reward, current_rouge = self.step(
                sentences, text_scores, para_features, references, k
            )
            history.append(reward)

            # Адаптивное уменьшение шума
            self.noise_scale = self.initial_noise_scale * (self.noise_decay ** epoch)

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}: ROUGE-L = {current_rouge:.4f}, "
                      f"Weights = {self.best_weights}")

            # Ранняя остановка при насыщении
            if len(history) > 20 and np.std(history[-20:]) < self.rougel_threshold:
                if verbose:
                    print(f"Ранняя остановка на эпохе {epoch + 1}")
                break

        return self.best_weights, history


class WeightOptimizer:
    """Основной класс для настройки весовых коэффициентов."""

    def __init__(self):
        # Начальные веса для паралингвистических признаков
        # Порядок: [интонация, громкость, пауза, темп]
        self.initial_weights = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

        # Целевые параметры для разных конфигураций
        self.config_targets = {
            'standard': None,  # базовая конфигурация
            'scientific': {  # научные выступления: акцент на паузах и темпе
                'pause_boost': 1.3,
                'tempo_penalty': 1.2
            },
            'casual': {  # неформальное общение: акцент на тоне и громкости
                'pitch_boost': 1.2,
                'volume_boost': 1.3
            }
        }

    def _extract_features_for_validation(self, samples: List[Dict]) -> Tuple[
        List[str], np.ndarray, np.ndarray, List[str]]:
        """
        Извлечение признаков из валидационной выборки.

        Args:
            samples: список словачей с ключами:
                - 'sentences': список предложений
                - 'text_scores': предвычисленные T_base
                - 'para_features': матрица паралингвистических признаков
                - 'reference': эталонный реферат

        Returns:
            (все_предложения, объединённые_текстовые_оценки, объединённые_признаки, эталоны)
        """
        all_sentences = []
        all_text_scores = []
        all_para_features = []
        references = []

        for sample in samples:
            all_sentences.extend(sample['sentences'])
            all_text_scores.extend(sample['text_scores'])
            all_para_features.extend(sample['para_features'])
            references.append(sample['reference'])

        return (all_sentences, np.array(all_text_scores),
                np.array(all_para_features), references)

    def _adjust_weights(self, weights: np.ndarray, config_type: str) -> np.ndarray:
        """
        Корректировка весов под конкретный тип контента.
        """
        adjusted = weights.copy()

        if config_type == 'scientific':
            # Для научных выступлений: увеличиваем важность паузы и темпа
            adjusted[2] *= self.config_targets['scientific']['pause_boost']  # пауза
            adjusted[3] *= self.config_targets['scientific']['tempo_penalty']  # темп (отрицательный)

        elif config_type == 'casual':
            # Для неформального общения: увеличиваем важность тона и громкости
            adjusted[0] *= self.config_targets['casual']['pitch_boost']  # интонация
            adjusted[1] *= self.config_targets['casual']['volume_boost']  # громкость

        # Нормализация (сумма модулей = 1)
        sum_abs = np.sum(np.abs(adjusted))
        if sum_abs > 0:
            adjusted = adjusted / sum_abs

        return adjusted

    def optimize(self,
                 validation_samples: List[Dict],
                 k: int = 5,
                 epochs: int = 100) -> Dict[str, np.ndarray]:
        """
        Основной метод: запуск оптимизации для всех конфигураций.

        Args:
            validation_samples: данные валидационной выборки
            k: количество предложений в реферате
            epochs: количество эпох обучения

        Returns:
            словарь с весами для трёх конфигураций
        """
        # Подготовка данных
        (sentences, text_scores, para_features, references) = \
            self._extract_features_for_validation(validation_samples)

        # 1. Обучение стандартной конфигурации
        print("=" * 60)
        print("Настройка стандартной конфигурации")
        print("=" * 60)

        optimizer = PolicyGradientOptimizer(
            initial_weights=self.initial_weights,
            learning_rate=0.01,
            noise_scale=0.1,
            noise_decay=0.995,
            rougel_threshold=0.001
        )

        standard_weights, history = optimizer.train(
            sentences, text_scores, para_features, references,
            k=k, epochs=epochs, verbose=True
        )

        print(f"\nСтандартная конфигурация: {standard_weights}")

        # 2. Корректировка для научных выступлений
        print("\n" + "=" * 60)
        print("Настройка конфигурации для научных выступлений")
        print("=" * 60)

        scientific_weights = self._adjust_weights(standard_weights, 'scientific')

        # Донастройка через Policy Gradient (если есть данные соответствующего домена)
        scientific_samples = [s for s in validation_samples
                              if s.get('domain') == 'scientific']
        if scientific_samples:
            (sent_sci, txt_sci, para_sci, ref_sci) = \
                self._extract_features_for_validation(scientific_samples)

            optimizer_sci = PolicyGradientOptimizer(
                initial_weights=scientific_weights,
                learning_rate=0.005,
                noise_scale=0.05,
                noise_decay=0.995
            )

            scientific_weights, _ = optimizer_sci.train(
                sent_sci, txt_sci, para_sci, ref_sci,
                k=k, epochs=epochs // 2, verbose=True
            )

        print(f"\nКонфигурация для научных выступлений: {scientific_weights}")

        # 3. Корректировка для неформального общения
        print("\n" + "=" * 60)
        print("Настройка конфигурации для неформального общения")
        print("=" * 60)

        casual_weights = self._adjust_weights(standard_weights, 'casual')

        # Донастройка через Policy Gradient (если есть данные соответствующего домена)
        casual_samples = [s for s in validation_samples
                          if s.get('domain') == 'casual']
        if casual_samples:
            (sent_cas, txt_cas, para_cas, ref_cas) = \
                self._extract_features_for_validation(casual_samples)

            optimizer_cas = PolicyGradientOptimizer(
                initial_weights=casual_weights,
                learning_rate=0.005,
                noise_scale=0.05,
                noise_decay=0.995
            )

            casual_weights, _ = optimizer_cas.train(
                sent_cas, txt_cas, para_cas, ref_cas,
                k=k, epochs=epochs // 2, verbose=True
            )

        print(f"\nКонфигурация для неформального общения: {casual_weights}")

        return {
            'standard': standard_weights,
            'scientific': scientific_weights,
            'casual': casual_weights
        }


def load_validation_data(data_path: str) -> List[Dict]:
    """
    Загрузка валидационных данных из JSON файла.

    Ожидаемая структура JSON:
    [
        {
            "id": "sample_1",
            "domain": "scientific",
            "sentences": ["предложение 1", "предложение 2", ...],
            "text_scores": [0.5, 0.3, ...],
            "para_features": [[0.1, 0.2, 0.3, 0.4], ...],
            "reference": "эталонный реферат"
        },
        ...
    ]
    """
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    validation_samples = []
    for item in data:
        sample = {
            'domain': item.get('domain', 'standard'),
            'sentences': item['sentences'],
            'text_scores': np.array(item['text_scores']),
            'para_features': np.array(item['para_features']),
            'reference': item['reference']
        }
        validation_samples.append(sample)

    return validation_samples


def generate_sample_validation_data(num_samples: int = 10,
                                    sentences_per_sample: int = 20,
                                    output_path: str = 'validation_data.json'):
    """
    Генерация примера валидационных данных для тестирования скрипта.

    Args:
        num_samples: количество примеров
        sentences_per_sample: количество предложений в каждом примере
        output_path: путь для сохранения JSON
    """
    np.random.seed(42)
    samples = []

    domains = ['scientific', 'casual', 'standard']

    for i in range(num_samples):
        domain = random.choice(domains)

        # Генерация текстовых оценок (T_base) в диапазоне [0, 1]
        text_scores = np.random.uniform(0.2, 0.9, sentences_per_sample)

        # Генерация паралингвистических признаков
        # 4 признака: интонация, громкость, пауза, темп
        para_features = np.random.randn(sentences_per_sample, 4) * 0.5

        # Нормализация признаков
        scaler = MinMaxScaler()
        para_features = scaler.fit_transform(para_features)

        # Генерация фиктивных предложений
        sentences = [f"Предложение {j + 1} примера {i + 1}"
                     for j in range(sentences_per_sample)]

        # Генерация эталонного реферата (несколько случайных предложений)
        ref_indices = sorted(random.sample(range(sentences_per_sample), min(3, sentences_per_sample)))
        reference = ' '.join([sentences[idx] for idx in ref_indices])

        sample = {
            'id': f'sample_{i + 1}',
            'domain': domain,
            'sentences': sentences,
            'text_scores': text_scores.tolist(),
            'para_features': para_features.tolist(),
            'reference': reference
        }
        samples.append(sample)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"Сгенерированы примеры валидационных данных: {output_path}")
    print(f"Количество примеров: {num_samples}")


def save_weights_config(weights: Dict[str, np.ndarray], output_path: str = 'weights_config.json'):
    """
    Сохранение весовых коэффициентов в JSON файл.
    """
    output = {
        'standard': weights['standard'].tolist(),
        'scientific': weights['scientific'].tolist(),
        'casual': weights['casual'].tolist()
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nВесовые коэффициенты сохранены в '{output_path}'")


def main():
    """
    Основная функция.
    """
    import argparse

    parser = argparse.ArgumentParser(description='Настройка весовых коэффициентов паралингвистических признаков')
    parser.add_argument('--data_path', type=str, default='validation_data.json',
                        help='Путь к JSON файлу с валидационными данными')
    parser.add_argument('--generate_data', action='store_true',
                        help='Сгенерировать пример валидационных данных')
    parser.add_argument('--k', type=int, default=5,
                        help='Количество предложений в реферате')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Количество эпох обучения')
    parser.add_argument('--output', type=str, default='weights_config.json',
                        help='Путь для сохранения результатов')

    args = parser.parse_args()

    # Генерация примера данных, если запрошено
    if args.generate_data:
        generate_sample_validation_data(num_samples=15, output_path=args.data_path)
        print("\n" + "=" * 60)
        print("Сгенерированы примеры данных. Запустите скрипт ещё раз без флага --generate_data")
        print("=" * 60)
        return

    # Проверка наличия файла с данными
    if not os.path.exists(args.data_path):
        print(f"Ошибка: файл '{args.data_path}' не найден!")
        print("Запустите скрипт с флагом --generate_data для создания примера данных")
        return

    # Загрузка валидационных данных
    print("=" * 60)
    print("ЗАГРУЗКА ВАЛИДАЦИОННЫХ ДАННЫХ")
    print("=" * 60)

    try:
        validation_samples = load_validation_data(args.data_path)
        print(f"Загружено примеров: {len(validation_samples)}")

        # Статистика по доменам
        domains = [s.get('domain', 'standard') for s in validation_samples]
        print(f"  - научные: {domains.count('scientific')}")
        print(f"  - неформальные: {domains.count('casual')}")
        print(f"  - стандартные: {domains.count('standard')}")

    except Exception as e:
        print(f"Ошибка загрузки данных: {e}")
        return

    # Запуск оптимизации
    print("\n")
    optimizer = WeightOptimizer()
    weights = optimizer.optimize(validation_samples, k=args.k, epochs=args.epochs)



    # Сохранение результатов
    save_weights_config(weights, args.output)

    # Итоговые веса в формате для копирования
    print("\n" + "=" * 60)
    print("ИТОГОВЫЕ ВЕСОВЫЕ КОЭФФИЦИЕНТЫ")
    print("=" * 60)
    print("\nСтандартная конфигурация:")
    print(f"  Интонация: {weights['standard'][0]:.2f}")
    print(f"  Громкость: {weights['standard'][1]:.2f}")
    print(f"  Пауза: {weights['standard'][2]:.2f}")
    print(f"  Темп: {weights['standard'][3]:.2f}")
    print(f"  BM25: 0.5, TextRank: 0.5")

    print("\nДля научных выступлений:")
    print(f"  Интонация: {weights['scientific'][0]:.2f}")
    print(f"  Громкость: {weights['scientific'][1]:.2f}")
    print(f"  Пауза: {weights['scientific'][2]:.2f}")
    print(f"  Темп: {weights['scientific'][3]:.2f}")

    print("\nДля неформального общения:")
    print(f"  Интонация: {weights['casual'][0]:.2f}")
    print(f"  Громкость: {weights['casual'][1]:.2f}")
    print(f"  Пауза: {weights['casual'][2]:.2f}")
    print(f"  Темп: {weights['casual'][3]:.2f}")


if __name__ == "__main__":
    main()