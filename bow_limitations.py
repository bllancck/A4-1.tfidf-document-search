"""BoW(TF-IDF) 방식의 한계를 예시 문장으로 보여준다.

실행: python bow_limitations.py
예시 문장들을 직접 구현한 전처리·TF-IDF로 벡터화하고, 각 그룹의 첫 문장(기준)과 나머지 문장의 코사인 유사도를 출력한다.
"""

import numpy as np

from preprocess import preprocess
from search import cosine_similarity
from tfidf import NumpyTfidf

EXAMPLES = {
    "어순 무시: 누가 누구를 잡았는지 구별하지 못함": ["고양이가 쥐를 잡았다", "쥐가 고양이를 잡았다"],
    "동음이의어: 서로 다른 뜻의 '배'가 같은 단어로 처리됨": ["배가 고프다", "배를 타다", "배 과수원"],
    "부정 표현: '안'이 '좋다'를 부정한다는 관계를 모름": ["연기가 좋다", "연기가 안 좋다"],
}


def main():
    sentences = [sentence for group in EXAMPLES.values() for sentence in group]
    tokens = {sentence: preprocess(sentence) for sentence in sentences}
    tfidf = NumpyTfidf().fit(list(tokens.values()))

    print("=== BoW 한계 분석 ===")
    for title, group in EXAMPLES.items():
        vectors = tfidf.transform([tokens[sentence] for sentence in group])
        similarities = cosine_similarity(vectors, vectors[0])

        print(f"\n[{title}]")
        print(f'  기준: "{group[0]}" → 토큰 {tokens[group[0]]}')
        for sentence, similarity in zip(group[1:], similarities[1:]):
            print(f'  비교: "{sentence}" → 토큰 {tokens[sentence]} | 기준 문장과 코사인 유사도 {similarity:.3f}')
        if all(np.array_equal(vectors[0], vector) for vector in vectors[1:]):
            print("  → 모든 문장의 TF-IDF 벡터가 완전히 같음")


if __name__ == "__main__":
    main()
