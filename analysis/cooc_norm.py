"""공기 정규화 기준(build_puzzles.py --cooc-norm) 구하기.

  python analysis/cooc_norm.py
  python analysis/cooc_norm.py --compare fineweb=/path/old/fineweb

정답 후보에서 무작위로 고른 단어(기본 500개)마다 공기 상위 30개 값을 모아 95% 지점을 잰다.
표본이 커지면 c/(c+3) 할인이 줄어 값이 올라가므로, 기존 기준과 같은 수준을 유지하려면
  새 기준 = 기존 기준 × (새 95% 지점 / 기존 95% 지점)
으로 맞춘다. (FineWeb 0.2% → 2%: 약 10~11% 올라 기준 0.43 → 0.48)
"""
import argparse
import random

import numpy as np

from _lib import Space, load_cooc, raw_assoc
from common import target_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--k", type=int, default=30, help="단어별로 모을 상위 개수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", help="이름=경로앞부분: 이 표본으로도 계산")
    a = ap.parse_args()

    sp = Space()
    cand = sorted({sp.rows[r]["word"] for pos in ("명사", "동사", "형용사", "부사") for r in target_pool(sp.rows, 4, pos)})
    random.Random(a.seed).shuffle(cand)
    sets = {"현재": load_cooc()}
    if a.compare:
        name, path = a.compare.split("=", 1)
        sets["비교"] = load_cooc(override={name: path})
    for k, c in sets.items():
        vals = np.concatenate([np.sort(raw_assoc(c, sp.group(w))[0])[-a.k:] for w in cand[: a.n]])
        print(f"{k} (문장 {c[2]:,}): 95% {np.percentile(vals, 95):.3f} · 90% {np.percentile(vals, 90):.3f} · "
              f"99% {np.percentile(vals, 99):.3f}")


if __name__ == "__main__":
    main()
