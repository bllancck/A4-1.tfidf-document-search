"""토큰 목록들을 NumPy만으로 TF-IDF 행렬로 바꾼다. (Scikit-learn은 사용하지 않는다)

수식 (sklearn TfidfVectorizer 기본 설정 smooth_idf=True, sublinear_tf=False, norm='l2'과 같음)
    TF(t, d)     = 문서 d 안에서 단어 t가 나온 횟수
    IDF(t)       = ln((1 + N) / (1 + df(t))) + 1      N: 전체 문서 수, df(t): 단어 t가 나온 문서 수
    TF-IDF(t, d) = TF(t, d) × IDF(t)  →  문서마다 벡터 길이(L2 norm)가 1이 되도록 나눈다
"""

import numpy as np


class NumpyTfidf:
    """fit으로 어휘와 IDF를 학습하고, transform으로 문서를 TF-IDF 벡터로 바꾼다."""

    def __init__(self):
        self.vocabulary = {}  # 단어 → 열 번호
        self.idf = None  # 단어별 IDF 값, shape: (어휘 크기,)

    def fit(self, docs):
        """토큰 목록들로 어휘(가나다/알파벳 순)와 IDF를 계산해 저장한다."""
        words = sorted({word for tokens in docs for word in tokens})
        self.vocabulary = {word: index for index, word in enumerate(words)}

        tf = self.term_frequency(docs)
        n_docs = tf.shape[0]
        df = np.count_nonzero(tf, axis=0)  # 단어마다 몇 개의 문서에 나왔는지
        # 분자·분모에 1을 더해(smooth) 0으로 나누는 일을 막고, 로그로 값이 너무 커지지 않게 누른다.
        # 끝의 +1은 모든 문서에 나온 단어도 IDF가 0이 되어 완전히 사라지지 않게 한다.
        self.idf = np.log((1 + n_docs) / (1 + df)) + 1
        return self

    def term_frequency(self, docs):
        """TF 행렬: (문서 수, 어휘 크기) 모양으로, 각 칸은 그 문서에서 그 단어가 나온 횟수다.

        어휘에 없는 단어(fit 때 보지 못한 단어)는 세지 않는다.
        """
        rows, cols = [], []
        for doc_index, tokens in enumerate(docs):
            for word in tokens:
                if word in self.vocabulary:
                    rows.append(doc_index)
                    cols.append(self.vocabulary[word])

        tf = np.zeros((len(docs), len(self.vocabulary)))
        np.add.at(tf, (rows, cols), 1)  # 같은 (문서, 단어) 위치가 여러 번 나오면 그만큼 더한다
        return tf

    def transform(self, docs):
        """저장된 어휘와 IDF로 문서들을 L2 정규화된 TF-IDF 행렬로 바꾼다."""
        tfidf = self.term_frequency(docs) * self.idf

        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms[norms == 0] = 1  # 토큰이 하나도 없는 문서는 0 벡터로 남긴다 (0으로 나누기 방지)
        return tfidf / norms
