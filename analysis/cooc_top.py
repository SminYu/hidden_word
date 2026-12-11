"""단어의 공기(함께 쓰이는 말) 상위 N개 — 정규화 전 점수와 함께 나온 문장 수.

  python analysis/cooc_top.py 간파 라면 --top 20
  python analysis/cooc_top.py 간파 --sources krdict                         # 기초사전 용례만
  python analysis/cooc_top.py 간파 --compare fineweb=/path/old/fineweb      # 다른 FineWeb 표본과 나란히

공기 = max(NPMI, 0) · c/(c+3),  NPMI = log(p(a,b)/(p(a)p(b))) / −log p(a,b)
정답 쪽은 어근 묶음(간파 + 간파하다)의 문장을 합쳐 센다. c < --min-count 인 쌍은 뺀다.
"""
import argparse

import numpy as np

from _lib import Space, load_cooc, raw_assoc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="+")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--sources", default="krdict,fineweb")
    ap.add_argument("--compare", help="이름=경로앞부분 (예: fineweb=/tmp/old/fineweb): 이 표본으로도 계산해 나란히 출력")
    a = ap.parse_args()

    sp = Space()
    src = tuple(a.sources.split(","))
    sets = {"현재": load_cooc(src)}
    if a.compare:
        name, path = a.compare.split("=", 1)
        sets["비교"] = load_cooc(src, override={name: path})
    for k, c in sets.items():
        print(f"[{k}] 문장 " + " + ".join(f"{n} {v:,}" for n, v in c[3].items()) + f" = {c[2]:,}")

    for w in a.words:
        grp = sp.group(w)
        res = {}
        for k, c in sets.items():
            score, cnt, da = raw_assoc(c, grp)
            score[grp] = -1
            top = [t for t in np.argsort(-score) if cnt[t] >= a.min_count][: a.top]
            res[k] = (score, cnt, da, top)
        print(f"\n=== {w} (어근 묶음 {'+'.join(sp.surfaces[i] for i in grp)}) ===")
        print("순위\t" + "\t".join(f"{k} (등장 {r[2]:.0f}문장)" for k, r in res.items()))
        for i in range(a.top):
            cells = []
            for score, cnt, _, top in res.values():
                cells.append(f"{sp.surfaces[top[i]]} {score[top[i]]:.3f} ({int(cnt[top[i]])}회)" if i < len(top) else "")
            print(f"{i + 1}\t" + "\t".join(cells))


if __name__ == "__main__":
    main()
