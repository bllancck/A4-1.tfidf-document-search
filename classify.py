"""TF-IDF 벡터로 리뷰의 긍정/부정을 분류하는 모델을 학습하고 정확도·F1-Score·혼동 행렬로 평가한다.

실행: python classify.py  →  지표를 화면에 출력하고 혼동 행렬을 outputs/confusion_matrix.png로,
                           오분류된 리뷰 목록을 outputs/misclassified.txt로 저장
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from data import load_documents
from preprocess import preprocess
from tfidf import NumpyTfidf

RANDOM_STATE = 42
TEST_SIZE = 0.2
FIGURE_PATH = Path(__file__).parent / "outputs" / "confusion_matrix.png"
MISCLASSIFIED_PATH = Path(__file__).parent / "outputs" / "misclassified.txt"
TOP_WORDS = 3  # 오분류 리뷰마다 보여줄 "예측에 크게 기여한 단어" 수

# 혼동 행렬의 한글 레이블이 깨지지 않도록 macOS / Windows / 나눔 글꼴 중 설치된 것 하나를 사용한다.
# (없는 글꼴까지 목록으로 넘기면 글자를 그릴 때마다 경고가 출력되므로 있는 글꼴만 고른다)
KOREAN_FONTS = ["AppleGothic", "Malgun Gothic", "NanumGothic"]
installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((font for font in KOREAN_FONTS if font in installed_fonts), "sans-serif")


def main():
    texts, labels, label_names = load_documents()
    docs = [preprocess(text) for text in texts]

    # 문서 ID를 나눠 두면 나중에 틀린 문서의 원문을 찾을 수 있다. stratify로 긍정/부정 비율을 양쪽에 똑같이 유지한다.
    train_ids, test_ids = train_test_split(
        list(range(len(docs))), test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    y_train = [labels[i] for i in train_ids]
    y_test = [labels[i] for i in test_ids]

    # TF-IDF는 Train 문서로만 fit한다. Test 문서의 단어·IDF 정보가 학습에 섞이면 성능이 부풀려지기 때문이다.
    tfidf = NumpyTfidf().fit([docs[i] for i in train_ids])
    X_train = tfidf.transform([docs[i] for i in train_ids])
    X_test = tfidf.transform([docs[i] for i in test_ids])

    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("=== 분류 성능 평가 ===")
    print("모델: Logistic Regression")
    print(f"데이터: Train {len(train_ids)} / Test {len(test_ids)} (random_state={RANDOM_STATE})")
    print(f"특성: 직접 구현한 TF-IDF (Train으로 fit한 어휘 크기 {len(tfidf.vocabulary)})")
    print(f"정확도: {accuracy_score(y_test, y_pred):.3f}")
    print(f"F1-Score (macro): {f1_score(y_test, y_pred, average='macro'):.3f}")
    print(f"혼동 행렬 (행: 실제 {label_names}, 열: 예측 {label_names}):")
    print(confusion_matrix(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=label_names, cmap="Blues")
    plt.title("혼동 행렬 (Test)")
    plt.xlabel("예측")
    plt.ylabel("실제")
    FIGURE_PATH.parent.mkdir(exist_ok=True)
    plt.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight")
    print(f"혼동 행렬 이미지 저장: {FIGURE_PATH.relative_to(FIGURE_PATH.parent.parent)}")

    count = save_misclassified(model, tfidf, X_test, test_ids, y_test, y_pred, texts, docs, label_names)
    print(f"오분류 리뷰 {count}개 저장: {MISCLASSIFIED_PATH.relative_to(MISCLASSIFIED_PATH.parent.parent)}")


def save_misclassified(model, tfidf, X_test, test_ids, y_test, y_pred, texts, docs, label_names):
    """틀린 리뷰마다 실제/예측, 원문, 토큰, 예측 쪽으로 크게 기여한 단어를 파일로 저장하고 개수를 반환한다.

    Logistic Regression은 (TF-IDF 값 × 학습된 단어 가중치)의 합으로 판단하므로,
    이 곱(기여도)이 양수면 긍정 쪽, 음수면 부정 쪽으로 예측을 끌어당긴 단어다.
    가장 확신하고 틀린 리뷰(긍정 확률이 0이나 1에 가까운 리뷰)부터 적는다.
    """
    words = list(tfidf.vocabulary)  # 어휘는 열 번호 순서로 저장되어 있다
    positive_proba = model.predict_proba(X_test)[:, 1]
    contributions = X_test * model.coef_[0]

    wrong = [k for k in range(len(test_ids)) if y_pred[k] != y_test[k]]
    wrong.sort(key=lambda k: abs(positive_proba[k] - 0.5), reverse=True)

    lines = []
    for k in wrong:
        doc_id = test_ids[k]
        direction = 1 if y_pred[k] == 1 else -1  # 예측한 쪽의 부호
        top = np.argsort(-direction * contributions[k])[:TOP_WORDS]
        pushed = [f"{words[j]}({contributions[k, j]:+.2f})" for j in top if direction * contributions[k, j] > 0]
        lines += [
            f"[doc {doc_id}] 실제: {label_names[y_test[k]]} / 예측: {label_names[y_pred[k]]} (긍정 확률 {positive_proba[k]:.2f})",
            f"  원문: {texts[doc_id].strip()}",
            f"  토큰: {docs[doc_id]}",
            f"  예측 쪽으로 크게 기여한 단어: {', '.join(pushed) or '없음 (Train 어휘에 있는 단어가 없음)'}",
            "",
        ]

    MISCLASSIFIED_PATH.write_text("\n".join(lines), encoding="utf-8")
    return len(wrong)


if __name__ == "__main__":
    main()
