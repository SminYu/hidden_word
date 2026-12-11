"""정답 단어 하나에 대해 현행 알고리즘의 유사도 상위 N개를 출력 (의미·공기 분해 포함).

  python analysis/similar.py 참기름 --top 50
  python analysis/similar.py 간파 라면 --top 30
  python analysis/similar.py 사과 --pos 명사 --cooc-weight 0      # 의미적 유사도만

유사도 = 의미 + λ·공기′·(1 − 의미)   (build_puzzles.py 와 같은 함수로 계산)
  의미  : 정답 normalize(0.4·단어 + 0.4·뜻풀이 + 0.2·가린 예문) · 추측어 normalize(0.5·단어 + 0.5·뜻풀이)
  공기′ : min(공기 / norm, 1), 공기 = max(NPMI, 0)·c/(c+3)   (cache/cooc/ — make_cooc.py)
열: 유사도 · 의미 · 공기′ · 의미만으로 매긴 순위
"""
import argparse

import numpy as np

from _lib import Space, bp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="+")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--pos", help="품사를 지정 (같은 표기가 여러 품사일 때)")
    ap.add_argument("--answer-weights", default="0.4,0.4,0.2")
    ap.add_argument("--cooc-weight", type=float, default=0.5)
    ap.add_argument("--cooc-norm", type=float, default=0.48)
    a = ap.parse_args()

    sp = Space(tuple(map(float, a.answer_weights.split(","))))
    cooc = bp.cooc_space(sp.surfaces, sp.fam, a.cooc_norm) if a.cooc_weight > 0 else None
    for w in a.words:
        rid = sp.row(w, a.pos)
        r = sp.rows[rid]
        sem = sp.semantic(rid)
        A = cooc(w).astype(np.float64) if cooc else np.zeros_like(sem)
        S = sem + a.cooc_weight * A * (1 - sem)
        grp = sp.group(w)
        S[grp] = sem[grp] = -9
        srank = np.empty(len(sem), int)
        srank[np.argsort(-sem)] = np.arange(1, len(sem) + 1)
        print(f"\n{w} [{r['pos']}, {r['grade']}등급] {r['meaning']}")
        if len(grp) > 1:
            print("어근 묶음(정답 처리):", ", ".join(sp.surfaces[i] for i in grp[1:]))
        print("순위\t단어\t유사도\t의미\t공기′\t의미만 순위")
        for i, t in enumerate(np.argsort(-S)[: a.top], 1):
            print(f"{i}\t{sp.surfaces[t]}\t{S[t] * 100:.2f}\t{sem[t] * 100:.1f}\t{A[t]:.2f}\t{srank[t]}")
        s = np.sort(S)[::-1]
        print(f"1위 {s[0] * 100:.2f} / 10위 {s[9] * 100:.2f} / 1000위 {s[999] * 100:.2f}")


if __name__ == "__main__":
    main()
