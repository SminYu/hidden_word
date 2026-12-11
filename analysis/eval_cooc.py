"""공기 결합식 평가: 함께 쓰이는 말은 올라가고, 유의어·점수 분포는 유지되는가.

  python analysis/eval_cooc.py
  python analysis/eval_cooc.py --krdict 1_*.xls 2_*.xls 3_*.xls   # 유의어 쌍을 기초사전 관련어에서

지표
  공기쌍 : analysis/cooc_gold.txt 의 손으로 고른 '뜻은 달라도 함께 쓰이는' 쌍(라면–끓이다 등) — 정답 쪽 기준 순위
           med = 순위 중앙값(낮을수록 좋음), @10 / @100 = 10위·100위 안에 든 비율
  유의어 : 기초사전 관련어 '유의어'(--krdict) 또는 뜻풀이 상호참조(준말·높임말 등) 쌍 — 내려가면 안 됨
  글자겹침: 정답 상위 20개 중 정답과 글자가 겹치는 단어 비율 (철자 쏠림 확인)
  표시 1위/10위/1000위: 화면에 보이는 점수 수준 (add 식은 크게 내려감)

결과 예 (기초사전 + FineWeb 0.2%, 기준 0.43)
  base          공기쌍 med 170 @100 .39 | 유의어 @10 .89 | 표시 80.4 / 59.8 / 19.9
  add  λ=0.8    공기쌍 med  22 @100 .83 | 유의어 @10 .86 | 표시 49.9 / 35.8 / 11.5
  gap  λ=0.5    공기쌍 med  20 @100 .84 | 유의어 @10 .88 | 표시 82.8 / 63.0 / 21.0   ← 채택
"""
import argparse
import random
import re

import numpy as np

from _lib import ROOT, Space, combine, load_cooc, raw_assoc, read_krdict
from common import ref_pairs, target_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--krdict", nargs="*", help="기초사전 xls (유의어 쌍)")
    ap.add_argument("--norm", type=float, default=0.48)
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--grid", default="base:0,add:0.4,add:0.8,addn:0.2,addn:0.3,addn:0.4,gap:0.3,gap:0.5,gap:0.7")
    a = ap.parse_args()

    sp = Space()
    cooc = load_cooc()
    gold = [l.split() for l in (ROOT / "analysis" / "cooc_gold.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    gold = [(x, y) for x, y in gold if x in sp.s_idx and y in sp.s_idx]
    cand = sorted({sp.rows[r]["word"] for pos in ("명사", "동사", "형용사", "부사") for r in target_pool(sp.rows, 4, pos)})
    rnd = random.Random(5)
    if a.krdict:
        rel = re.compile(r"^유의어\s+([가-힣]+)")
        cset = set(cand)
        syn = {(r["표제어"], m.group(1)) for r in read_krdict(a.krdict) if r["구분"] == "단어" and r["표제어"] in cset
               for line in r["관련어"].split("\n") for m in [rel.match(line.strip())] if m}
    else:
        syn = {(sp.rows[rid]["word"], w2) for rid, w2 in ref_pairs(sp.rows)[0] if sp.rows[rid]["word"] in set(cand)}
    syn = [(x, y) for x, y in sorted(syn) if y in sp.s_idx and x != y and y not in sp.fam.get(x, ())]
    syn = rnd.sample(syn, min(len(syn), 2000))
    qw = rnd.sample(cand, a.queries)
    print(f"공기쌍 {len(gold)} · 유의어 쌍 {len(syn)} · 분포 확인 단어 {len(qw)}")

    cache = {}

    def base(w):
        if w not in cache:
            cache[w] = (sp.semantic(sp.row(w)), raw_assoc(cooc, sp.group(w))[0])
        return cache[w]

    def scores(w, mode, lam):
        sem, A = base(w)
        S = combine(sem, A, mode, lam, a.norm)
        S[sp.group(w)] = -9
        return S

    for item in a.grid.split(","):
        mode, lam = item.split(":")
        lam = float(lam)
        out = {}
        for name, pairs in (("gold", gold), ("syn", syn)):
            r = np.array([int((S > S[sp.s_idx[y]]).sum()) + 1 for x, y in pairs for S in [scores(x, mode, lam)]])
            out[name] = (np.median(r), (r <= 10).mean(), (r <= 100).mean())
        ortho, s1, s10, s1000 = [], [], [], []
        for w in qw:
            S = scores(w, mode, lam)
            top = np.argsort(-S)[:1000]
            ortho.append(np.mean([bool(set(sp.surfaces[t]) & set(w)) for t in top[:20]]))
            s1.append(S[top[0]]); s10.append(S[top[9]]); s1000.append(S[top[999]])
        g, s = out["gold"], out["syn"]
        print(f"{mode:5s} λ={lam:<4} 공기쌍 med {g[0]:>4.0f} @10 {g[1]:.2f} @100 {g[2]:.2f} | "
              f"유의어 med {s[0]:.0f} @10 {s[1]:.2f} | 글자겹침 {np.mean(ortho):.3f} | "
              f"표시 1위 {np.mean(s1) * 100:.1f} 10위 {np.mean(s10) * 100:.1f} 1000위 {np.mean(s1000) * 100:.1f}",
              flush=True)


if __name__ == "__main__":
    main()
