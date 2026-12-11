"""합성어 제외 규칙(build_puzzles.py --compound-sim) 확인: 제외되는 정답 후보 목록.

  python analysis/compounds.py                    # 기준 0.40 → excluded_compounds.txt
  python analysis/compounds.py --sim 0.45 --out -  # 다른 기준, 화면에 출력

규칙: 단어 = 앞 + 뒤(둘 다 기초 어휘 표기, 뒤는 2글자 이상)로 나뉘고,
      어간(동사·형용사는 ~하다 등을 뗀 것)이 앞·뒤 모두와 의미 유사도 ≥ 기준이면
      "뜻이 앞+뒤로 풀리는 합성어"(공놀이하다 = 공+놀이, 국어사전 = 국어+사전)로 보고 정답에서 뺀다.
      분해가 여러 가지면 min(앞, 뒤) 유사도가 가장 큰 것을 쓴다.
"""
import argparse
import collections
import sys

from _lib import ROOT, Space
from common import compound_splits, target_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=float, default=0.40)
    ap.add_argument("--out", default=str(ROOT / "excluded_compounds.txt"))
    a = ap.parse_args()

    sp = Space()
    U = sp.U
    basic = {r["word"] for r in sp.rows if r["src"] == "basic"}
    sim = lambda x, y: float((U[sp.by_word[x]] @ U[sp.by_word[y]].T).max())

    excl, kept = collections.defaultdict(list), collections.Counter()
    for pos in ("명사", "동사", "형용사", "부사"):
        best = {}
        for rid in target_pool(sp.rows, 4, pos):
            w = sp.rows[rid]["word"]
            if w not in best or sp.rows[rid]["grade"] < sp.rows[best[w]]["grade"]:
                best[w] = rid
        for w, rid in best.items():
            splits = [(min(sim(s, p), sim(s, q)), p, q) for s, p, q in compound_splits(w, pos, basic) if sp.by_word[s]]
            m = max(splits) if splits else None
            if m and m[0] >= a.sim:
                excl[pos].append((w, m[1], m[2], m[0], sp.rows[rid]["grade"]))
            else:
                kept[pos] += 1

    f = sys.stdout if a.out == "-" else open(a.out, "w", encoding="utf-8")
    for pos, L in excl.items():
        f.write(f"## {pos} 제외 {len(L)}개 (남은 후보 {kept[pos]}개)\n")
        for g in range(1, 5):
            f.write(f"[{g}등급] " + " ".join(f"{w}({p}+{q} {m:.2f})" for w, p, q, m, gr in sorted(L) if gr == g) + "\n")
        f.write("\n")
    if f is not sys.stdout:
        f.close()
        print(f"→ {a.out}")
    print({p: len(v) for p, v in excl.items()}, "제외 /", dict(kept), "남음", file=sys.stderr)


if __name__ == "__main__":
    main()
