"""NSMC(네이버 영화 리뷰) 데이터셋을 불러와 (문서 목록, 레이블 목록, 카테고리 이름)으로 돌려준다."""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings.txt"
DATA_PATH = Path(__file__).parent / "data" / "ratings.txt"

LABEL_NAMES = ["부정", "긍정"]  # NSMC 레이블: 0 = 부정, 1 = 긍정
SAMPLES_PER_LABEL = 1500  # 20만 건 전체는 NumPy 밀집 행렬로 다루기에 너무 커서 일부만 사용
RANDOM_STATE = 42

# 영화 내용이 아니라 연락 목적인 리뷰(이메일, 전화번호, URL 포함)는 개인정보 보호를 위해 통째로 제외한다.
CONTACT_PATTERN = r"@|https?://|www\.|\d{2,3}[-. ]\d{3,4}[-. ]\d{4}|01\d\d{7,8}"


def load_documents():
    """리뷰 텍스트, 정수 레이블, 카테고리 이름 목록을 반환한다.

    - 처음 실행할 때 원본 파일을 data/ 폴더에 내려받는다.
    - 빈 리뷰(결측치), 중복 리뷰, 연락처가 들어간 리뷰를 제외한다.
    - 긍정/부정을 같은 수만큼 고정된 시드로 뽑는다. (누가 실행해도 같은 문서)
    - 문서 ID는 반환된 목록에서의 위치(0부터)로 사용한다.
    """
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        urlretrieve(DATA_URL, DATA_PATH)

    df = pd.read_csv(DATA_PATH, sep="\t")
    df = df.dropna(subset=["document"])
    df = df[df["document"].str.strip() != ""]
    df = df.drop_duplicates(subset="document")
    df = df[~df["document"].str.contains(CONTACT_PATTERN, regex=True)]

    sample = df.groupby("label").sample(n=SAMPLES_PER_LABEL, random_state=RANDOM_STATE)

    return sample["document"].tolist(), sample["label"].tolist(), LABEL_NAMES
