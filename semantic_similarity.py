"""
Модуль вычисления семантического сходства между предложениями
"""
import math
import re
import numpy as np
from collections import Counter
from nltk.stem.snowball import RussianStemmer
import pymorphy3


class SemanticSimilarity:
    """Комбинированная мера семантического сходства: IDF + POS-биграммы."""

    def __init__(self, alpha: float = 0.7):
        self.alpha = alpha
        self.morph = pymorphy3.MorphAnalyzer()
        self.stemmer = RussianStemmer()
        self.stop_words = set([
            'и', 'в', 'во', 'на', 'с', 'со', 'к', 'по', 'из', 'за', 'у', 'о',
            'об', 'при', 'без', 'до', 'для', 'через', 'над', 'под', 'про', 'а',
            'но', 'да', 'или', 'же', 'бы', 'это', 'тот', 'та', 'так', 'все',
            'всё', 'всего', 'весь', 'этот', 'то', 'который', 'как', 'что',
            'чтобы', 'быть'
        ])

        self.pos_map = {
            'NOUN': 'NOUN', 'ADJF': 'ADJF', 'ADJS': 'ADJF', 'VERB': 'VERB',
            'INFN': 'VERB', 'PRTF': 'VERB', 'PRTS': 'VERB', 'GRND': 'VERB',
            'NUMR': 'NUMR', 'ADVB': 'ADVB', 'NPRO': 'NOUN', 'PRED': 'ADVB',
            'PREP': 'PREP', 'CONJ': 'CONJ', 'PRCL': 'PRCL', 'INTJ': 'INTJ'
        }

    def _tokenize(self, text: str) -> list:
        """Токенизация и стемминг для IDF компоненты."""
        words = re.findall(r'\b[а-яА-Яa-zA-Z]{3,}\b', text.lower())
        return [self.stemmer.stem(w) for w in words if w not in self.stop_words]

    def _get_pos_bigrams(self, text: str) -> set:
        """Извлечение биграмм частей речи."""
        words = re.findall(r'\b[а-яА-Яa-zA-Z]+\b', text.lower())
        tags = []
        for w in words:
            parsed = self.morph.parse(w)[0]
            tag = self.pos_map.get(parsed.tag.POS, 'UNKN') if parsed.tag.POS else 'UNKN'
            tags.append(tag)

        bigrams = set()
        for i in range(len(tags) - 1):
            bigrams.add(f"{tags[i]}-{tags[i + 1]}")
        return bigrams

    def _compute_idf(self, sentences_tokens: list) -> dict:
        """Вычисление IDF на основе документа."""
        N = len(sentences_tokens)
        doc_freq = Counter()
        for tokens in sentences_tokens:
            for w in set(tokens):
                doc_freq[w] += 1

        idf = {}
        for w, df in doc_freq.items():
            idf[w] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        return idf

    def compute_matrix(self, sentences: list) -> np.ndarray:
        """Вычисление матрицы попарного семантического сходства."""
        N = len(sentences)
        similarity = np.zeros((N, N))

        tokens = [self._tokenize(s) for s in sentences]
        idf = self._compute_idf(tokens)
        pos_bigrams = [self._get_pos_bigrams(s) for s in sentences]

        for i in range(N):
            similarity[i, i] = 1.0
            for j in range(i + 1, N):
                # IDF компонента
                set_i = set(tokens[i])
                set_j = set(tokens[j])
                intersection = set_i & set_j

                if not intersection:
                    sim_idf = 0.0
                else:
                    sum_idf_inter = sum(idf[w] for w in intersection)
                    sum_idf_i = sum(idf[w] for w in set_i)
                    sum_idf_j = sum(idf[w] for w in set_j)
                    denom = min(sum_idf_i, sum_idf_j)
                    sim_idf = sum_idf_inter / denom if denom > 0 else 0.0

                # POS компонента
                inter_pos = len(pos_bigrams[i] & pos_bigrams[j])
                union_pos = len(pos_bigrams[i] | pos_bigrams[j])
                sim_pos = inter_pos / union_pos if union_pos > 0 else 0.0

                sim = self.alpha * sim_idf + (1 - self.alpha) * sim_pos
                similarity[i, j] = similarity[j, i] = sim

        return similarity