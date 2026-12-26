"""리뷰 텍스트를 정제 → 형태소 토큰화 → 불용어 제거해 토큰 목록으로 만든다."""

import re

from konlpy.tag import Okt

# 한글(완성형 + ㅋ, ㅠ 같은 자음/모음), 영문, 숫자, 공백만 남긴다.
# - 자음/모음: "ㅋㅋ", "ㅠㅠ", "ㅡㅡ"는 리뷰의 감정을 드러내는 단서라서 남긴다.
# - 숫자: "1점도 아깝다", "10점 만점" 처럼 평점을 나타내는 경우가 많아서 남긴다.
NOT_ALLOWED_PATTERN = re.compile(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-z0-9\s]")

# 문법 역할만 하는 품사는 품사 기준으로 지운다. (조사 "이/가/의", 어미, 접미사 "들/적", 구두점)
STOPWORD_TAGS = {"Josa", "Eomi", "PreEomi", "Suffix", "Punctuation"}

# 품사로 걸러지지 않지만 긍정/부정 어느 쪽에도 기울지 않고 자주 나오는 단어
# - "영화": 모든 리뷰가 영화 이야기라 문서를 구별하지 못함
# - "보다/하다/이다/되다/있다": 거의 모든 문장에 붙는 동사·형용사
# - "이/그/저/내/것/수/등/다": 지시어나 의존명사처럼 내용이 없는 단어
# "없다/않다/아니다/안/못" 같은 부정 표현은 감성을 뒤집는 단서라서 일부러 넣지 않았다.
STOPWORDS = {"영화", "보다", "하다", "이다", "되다", "있다", "이", "그", "저", "내", "것", "수", "등", "다"}

okt = Okt()


def clean(text):
    """영문을 소문자로 바꾸고 허용하지 않는 문자(특수문자, 이모지 등)를 공백으로 바꾼다."""
    return NOT_ALLOWED_PATTERN.sub(" ", text.lower())


def tokenize(text):
    """형태소 분석으로 (토큰, 품사) 목록을 만든다.

    norm=True: "ㅋㅋㅋㅋㅋ", "재밌닼ㅋ" 같은 구어체 표기를 정규화한다.
    stem=True: "좋았어요", "좋은" 같은 활용형을 기본형 "좋다"로 묶는다.
    """
    return okt.pos(text, norm=True, stem=True)


def remove_stopwords(tagged_tokens):
    """품사 기준과 불용어 목록 기준으로 토큰을 지우고 토큰 문자열만 남긴다."""
    return [word for word, tag in tagged_tokens if tag not in STOPWORD_TAGS and word not in STOPWORDS]


def preprocess(text):
    """정제 → 토큰화 → 불용어 제거를 차례로 적용한 토큰 목록을 반환한다."""
    return remove_stopwords(tokenize(clean(text)))
