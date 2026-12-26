"""직접 구현한 TF-IDF(NumpyTfidf)를 Scikit-learn TfidfVectorizer와 비교해 검증하고 로그로 남긴다.

실행: python verify_tfidf.py  →  결과를 화면에 출력하고 outputs/tfidf_verification.log에 저장
"""

from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from data import load_documents
from preprocess import preprocess
from tfidf import NumpyTfidf

TOLERANCE = 1e-6
LOG_PATH = Path(__file__).parent / "outputs" / "tfidf_verification.log"

# 직접 구현과 같은 공식이 되도록 맞춘 sklearn 설정
# analyzer에 함수를 넘기면 sklearn이 다시 토큰화·소문자 변환을 하지 않고, 이미 만든 토큰 목록을 그대로 쓴다.
SKLEARN_SETTINGS = {
    "analyzer": lambda tokens: tokens,
    "lowercase": False,
    "use_idf": True,
    "smooth_idf": True,
    "sublinear_tf": False,
    "norm": "l2",
}


def main():
    texts, _, _ = load_documents()
    docs = [preprocess(text) for text in texts]

    model = NumpyTfidf().fit(docs)
    ours = model.transform(docs)

    vectorizer = TfidfVectorizer(**SKLEARN_SETTINGS)
    theirs = vectorizer.fit_transform(docs).toarray()

    same_vocabulary = list(model.vocabulary) == list(vectorizer.get_feature_names_out())
    idf_error = np.abs(model.idf - vectorizer.idf_).max()
    errors = np.abs(ours - theirs)
    passed = same_vocabulary and ours.shape == theirs.shape and errors.max() <= TOLERANCE

    settings = ", ".join(f"{key}={value!r}" for key, value in SKLEARN_SETTINGS.items() if key != "analyzer")
    lines = [
        "=== TF-IDF 구현 검증 결과 ===",
        f"문서 수: {len(docs)}",
        f"TF-IDF 행렬 shape: 직접 구현 {ours.shape} / sklearn {theirs.shape}",
        "[검증] 직접 구현 vs Scikit-learn",
        f" - sklearn 설정: {settings}, analyzer=전처리된 토큰 목록을 그대로 사용",
        f" - 어휘(단어 순서) 일치: {same_vocabulary}",
        f" - IDF 최대 오차: {idf_error:.2e}",
        f" - TF-IDF 최대 오차: {errors.max():.2e}",
        f" - TF-IDF 평균 오차: {errors.mean():.2e}",
        f" - 결과: {'PASS' if passed else 'FAIL'} (허용 오차 {TOLERANCE:.0e} 이내)",
    ]

    log = "\n".join(lines)
    print(log)
    LOG_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.write_text(log + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
