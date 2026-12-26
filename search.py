"""검색어를 TF-IDF 벡터로 바꾸고, 코사인 유사도가 높은 문서를 (점수, 문서 ID, 스니펫)으로 돌려준다."""

import numpy as np

from preprocess import preprocess
from tfidf import NumpyTfidf

SNIPPET_LENGTH = 50


def cosine_similarity(matrix, vector):
    """행렬의 각 행과 벡터 사이의 코사인 유사도를 한 번의 행렬 곱으로 계산한다.

    cos(q, d) = (q · d) / (||q|| × ||d||)
    길이가 0인 벡터(토큰이 없는 문서·검색어)는 유사도를 0으로 둔다. (0으로 나누기 방지)
    """
    dot = matrix @ vector
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    return np.divide(dot, norms, out=np.zeros_like(dot), where=norms != 0)


class SearchEngine:
    """문서들의 TF-IDF 행렬을 미리 만들어 두고, 검색어마다 유사도 상위 문서를 찾는다."""

    def __init__(self, texts):
        self.texts = texts
        docs = [preprocess(text) for text in texts]
        self.tfidf = NumpyTfidf().fit(docs)
        self.doc_vectors = self.tfidf.transform(docs)

    def search(self, query, top_k=5):
        """search(query: str) -> List[(score, doc_id, text_snippet)]

        문서와 같은 전처리·같은 어휘/IDF로 검색어를 벡터로 바꾼 뒤, 유사도가 높은 순서로 최대 top_k개를 반환한다.
        검색어 단어가 하나도 들어 있지 않은 문서(유사도 0)는 결과에 넣지 않는다.
        """
        query_vector = self.tfidf.transform([preprocess(query)])[0]
        scores = cosine_similarity(self.doc_vectors, query_vector)

        top_ids = np.argsort(-scores, kind="stable")[:top_k]
        return [(float(scores[i]), int(i), self.snippet(i)) for i in top_ids if scores[i] > 0]

    def snippet(self, doc_id):
        """문서 앞부분 SNIPPET_LENGTH 글자를 잘라 보여준다."""
        text = self.texts[doc_id].strip()
        return text if len(text) <= SNIPPET_LENGTH else text[:SNIPPET_LENGTH] + "..."
