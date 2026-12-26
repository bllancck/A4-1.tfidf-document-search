"""검색 CLI 진입점: 리뷰 데이터로 검색 엔진을 만들고 --query 결과를 출력한다.

실행 예: python main.py --query "배우 연기" --topk 5
"""

import argparse

from data import load_documents
from search import SearchEngine


def main():
    parser = argparse.ArgumentParser(description="TF-IDF와 코사인 유사도로 영화 리뷰를 검색합니다.")
    parser.add_argument("--query", required=True, help="검색어")
    parser.add_argument("--topk", type=int, default=5, help="보여줄 결과 수 (기본 5)")
    args = parser.parse_args()
    if args.topk < 1:
        parser.error("--topk는 1 이상이어야 합니다.")

    texts, _, _ = load_documents()
    engine = SearchEngine(texts)
    results = engine.search(args.query, top_k=args.topk)

    print("=== 검색 결과 ===")
    print(f'Query: "{args.query}"')
    if not results:
        print("검색어와 일치하는 리뷰가 없습니다.")
        return
    print(f"Top {len(results)} 결과:")
    for rank, (score, doc_id, snippet) in enumerate(results, start=1):
        print(f'{rank}. [{score:.3f}] (doc {doc_id}) "{snippet}"')


if __name__ == "__main__":
    main()
