"""정답 쪽 예문(용례) 임베딩 가중치 평가 — build_puzzles.py --answer-weights 를 정할 때 쓴 것.

  python analysis/eval_examples.py --krdict 1_*.xls 2_*.xls 3_*.xls
  python analysis/eval_examples.py --variants example,example_raw     # cache/<model>/<이름>.npy 여러 개 비교

정답 벡터 A = normalize(wW·W + wD·D + wE·E)   W 단어 · D 뜻풀이 · E 예문 (각각 평균 빼기·정규화)
추측어 벡터 = normalize(0.5·W + 0.5·D)  (그대로),  점수 = 추측 표기의 뜻들 중 max(A·G)
쿼리 = 예문이 있는 정답 후보(vocab_examples.tsv) 중 무작위 3,000개

지표 (h10 = 10위 안 비율, med = 순위 중앙값)
  syn / opp / ref : 기초사전 관련어 유의어 / 반대말 / 참고어 등 (--krdict 필요, 같은 표제어·품사의 관련어)
  dref            : 뜻풀이 상호참조(준말·높임말 등)
  cat10           : 상위 10개 중 같은 기초사전 의미 범주 비율 (--krdict 필요)
  ortho20         : 상위 20개 중 정답과 글자가 겹치는 비율 (낮을수록 철자 쏠림이 적음)
  s1 / s10 / s1000: 1·10·1000위 점수

결과 (3,000 쿼리)
  예문 없음 0.5/0.5      syn_h10 .901 ref_h10 .731 cat10 .399 ortho20 .632 s10 .589
  가린 예문 .4/.4/.2     syn_h10 .895 ref_h10 .728 cat10 .408 ortho20 .619 s10 .589   ← 채택
  (가리지 않은 예문은 정답 글자가 예문에 그대로 있어 ortho20 이 나빠짐)
"""
import argparse
import collections
import random
import re

import numpy as np

from _lib import CACHE, Space, bp, build_units, read_krdict
from common import ref_pairs

REL = re.compile(r"^(유의어|반대말|참고어|큰말|작은말|센말|여린말|준말|본말|높임말|낮춤말)\s+([가-힣]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--krdict", nargs="*")
    ap.add_argument("--variants", default="example")
    ap.add_argument("--queries", type=int, default=3000)
    ap.add_argument("--grid", default="0.5,0.5,0;0.4,0.4,0.2;0.4,0.3,0.3;0.3,0.4,0.3;0.5,0.3,0.2;0.3,0.3,0.4")
    a = ap.parse_args()

    sp = Space()
    G, order, starts = sp.U, sp.order, sp.starts
    W = bp.center(np.load(CACHE / bp.MODEL / "word.npy"))
    D = bp.center(np.load(CACHE / bp.MODEL / "defall.npy"))
    _, units = build_units(sp.rows, "example")
    for u in units:
        u["word"] = sp.rows[u["row_id"]]["word"]
    E = {}
    for v in a.variants.split(","):
        E[v] = bp.center(np.load(CACHE / bp.MODEL / f"{v}.npy"))
        assert len(E[v]) == len(units), f"{v}.npy 와 vocab_examples.tsv 행 수가 다름"

    Q = random.Random(11).sample(range(len(units)), min(a.queries, len(units)))
    qwords = {units[q]["word"] for q in Q}
    cat_of = collections.defaultdict(set)
    rels = collections.defaultdict(lambda: collections.defaultdict(set))   # (표제어, 품사) → 종류 → 상대어
    for r in read_krdict(a.krdict or []):
        if r["구분"] != "단어":
            continue
        if r["의미 범주"]:
            cat_of[r["표제어"]].add(r["의미 범주"])
        if r["표제어"] in qwords:
            for line in r["관련어"].split("\n"):
                m = REL.match(line.strip())
                if m:
                    kind = {"유의어": "syn", "반대말": "opp"}.get(m.group(1), "ref")
                    rels[(r["표제어"], r["품사"].replace(" ", ""))][kind].add(m.group(2))
    rid2q = {units[q]["row_id"]: q for q in Q}
    dref = collections.defaultdict(set)
    for rid, w2 in sum(ref_pairs(sp.rows), []):
        if rid in rid2q:
            dref[rid2q[rid]].add(w2)

    def targets(q):
        u = units[q]
        w, pos = u["word"], sp.rows[u["row_id"]]["pos"]
        ok = lambda x: x != w and x in sp.s_idx and x not in sp.fam.get(w, ())
        out = {k: {x for x in v if ok(x)} for k, v in rels.get((w, pos), {}).items()}
        out["dref"] = {x for x in dref.get(q, ()) if ok(x)}
        return out

    qrow = np.array([units[q]["row_id"] for q in Q])
    qsurf = np.array([sp.s_idx[units[q]["word"]] for q in Q])
    syll = [set(s) for s in sp.surfaces]

    def evaluate(wW, wD, wE, ev):
        st = collections.defaultdict(list)
        for c0 in range(0, len(Q), 500):
            sl = slice(c0, c0 + 500)
            A = wW * W[qsurf[sl]] + wD * D[qrow[sl]]
            if wE:
                A = A + wE * E[ev][np.array(Q[sl])]
            S = np.maximum.reduceat((bp.l2n(A) @ G.T)[:, order], starts, axis=1)
            for j, q in enumerate(Q[sl]):
                c = S[j]
                w = units[q]["word"]
                c[[sp.s_idx[x] for x in [w, *sp.fam.get(w, ())]]] = -9
                top = np.argpartition(-c, 1000)[:1000]
                top = top[np.argsort(-c[top])]
                st["s1"].append(c[top[0]]); st["s10"].append(c[top[9]]); st["s1000"].append(c[top[999]])
                st["ortho20"].append(np.mean([bool(syll[i] & set(w)) for i in top[:20]]))
                qc = cat_of.get(w)
                cs = [bool(cat_of[sp.surfaces[i]] & qc) for i in top[:10] if qc and cat_of.get(sp.surfaces[i])]
                if cs:
                    st["cat10"].append(np.mean(cs))
                for kind, ws in targets(q).items():
                    st[kind] += [int((c > c[sp.s_idx[x]]).sum()) + 1 for x in ws]
        res = {}
        for k in ("syn", "opp", "ref", "dref"):
            r = np.array(st[k]) if st[k] else np.array([np.nan])
            res[k + "_h10"], res[k + "_med"] = np.mean(r <= 10), np.median(r)
        for k in ("cat10", "ortho20", "s1", "s10", "s1000"):
            res[k] = float(np.mean(st[k])) if st[k] else float("nan")
        return res

    cols = ["syn_h10", "syn_med", "opp_h10", "ref_h10", "ref_med", "dref_h10", "dref_med",
            "cat10", "ortho20", "s1", "s10", "s1000"]
    print("E\twW\twD\twE\t" + "\t".join(cols))
    for g in a.grid.split(";"):
        wW, wD, wE = map(float, g.split(","))
        for ev in (E if wE else [None]):
            r = evaluate(wW, wD, wE, ev)
            print(f"{ev or '-'}\t{wW}\t{wD}\t{wE}\t" + "\t".join(
                f"{r[c]:.0f}" if c.endswith("_med") else f"{r[c]:.3f}" for c in cols), flush=True)


if __name__ == "__main__":
    main()
