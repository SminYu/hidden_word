"""임베딩 후처리 + 자동 평가 + 이웃 단어 비교표.

사용 예:
  python postprocess.py --model gemini-embedding-2                 # 기본 조합표 전체
  python postprocess.py --model gemini-embedding-2 \
      --configs word/raw word/center/abtt5 blend0.5/center/abtt5/hub0.5

조합 문법:  <입력>/<처리>/<처리>...
  입력  : word | def | defonly | defall | blend<α> | blendo<α> | blenda<α>
          (blend: α·word + (1-α)·def, blendo: …+defonly, blenda: …+defall, 행 단위)
  처리  : raw(아무것도 안 함) | center(평균 빼기) | abtt<D>(상위 주성분 D개 제거)
          | whiten<k>(화이트닝, k차원) | hub<λ>(허브 보정: 순위 점수 = cos − λ·r_k)

출력: report/{model}/metrics.tsv, report/{model}/neighbors.md
"""
import argparse
import collections
import json
import random
import re
import sys
import time

import numpy as np

from common import CACHE, ROOT, build_units, families, field_labels, load_rows, ref_pairs, target_pool


def l2n(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ 변환

class Fitted:
    """한 (모델, 입력) 조합의 평균·고유분해를 캐시해 여러 처리 조합에 재사용."""

    def __init__(self, X):
        self.X = l2n(X.astype(np.float32))
        self.mu = self.X.mean(0)
        Xc = self.X - self.mu
        cov = (Xc.T @ Xc) / len(Xc)
        w, V = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(w)[::-1]
        self.w, self.V = w[order], V[:, order].astype(np.float32)
        self.explained = self.w / self.w.sum()

    def transform(self, steps):
        X = self.X
        if "center" in steps or any(k in steps for k in ("abtt", "whiten")):
            X = X - self.mu
        if steps.get("whiten"):
            k = steps["whiten"]
            X = X @ (self.V[:, :k] / np.sqrt(self.w[:k] + 1e-8).astype(np.float32))
        elif steps.get("abtt"):
            D = self.V[:, : steps["abtt"]]
            X = X - (X @ D) @ D.T
        return l2n(X)


def hub_radius(U, k=10, block=2048):
    """r_k(y): 각 단위가 가장 가까운 k개 이웃과 갖는 평균 유사도 (CSLS의 r 항)."""
    r = np.empty(len(U), dtype=np.float32)
    for s in range(0, len(U), block):
        S = U[s:s + block] @ U.T
        idx = np.arange(s, min(s + block, len(U)))
        S[idx - s, idx] = -np.inf
        top = np.partition(S, -k, axis=1)[:, -k:]
        r[s:s + block] = top.mean(1)
    return r


# ------------------------------------------------------------------ 검색 공간

class Space:
    """단위(표면형 또는 의미) 벡터 → 표면형 점수. 한 표면형의 의미가 여럿이면 최댓값."""

    def __init__(self, U, unit_surface, n_surfaces, penalty=None):
        self.U = U
        self.order = np.argsort(unit_surface, kind="stable")
        sorted_s = unit_surface[self.order]
        self.starts = np.flatnonzero(np.r_[True, sorted_s[1:] != sorted_s[:-1]])
        assert len(self.starts) == n_surfaces
        self.penalty = penalty

    def scores(self, Q):
        """returns (cos 최댓값, 순위용 점수) — 둘 다 (B, n_surfaces)"""
        S = Q @ self.U.T
        cos = np.maximum.reduceat(S[:, self.order], self.starts, axis=1)
        if self.penalty is None:
            return cos, cos
        R = S - self.penalty[None, :]
        return cos, np.maximum.reduceat(R[:, self.order], self.starts, axis=1)


def parse_config(cfg):
    parts = cfg.split("/")
    src, steps = parts[0], {}
    for p in parts[1:]:
        m = re.fullmatch(r"(raw|center|abtt|whiten|hub)([\d.]*)", p)
        if not m:
            raise ValueError(f"알 수 없는 처리: {p}")
        name, val = m.groups()
        steps[name] = (float(val) if name == "hub" else int(val)) if val else True
    return src, steps


# ------------------------------------------------------------------ 평가

def rank_of(score_row, target, exclude):
    s = score_row[target]
    mask = np.ones_like(score_row, dtype=bool)
    mask[list(exclude)] = False
    return int((score_row[mask] > s).sum()) + 1


def evaluate(space, query_vec, rows, surfaces, s_idx, ev, batch=512):
    res = {}

    def run(qrows):
        out = []
        for i in range(0, len(qrows), batch):
            ids = qrows[i:i + batch]
            cos, rk = space.scores(query_vec(ids))
            out.extend(zip(ids, cos, rk))
        return out

    # 1) 동의어/참조 쌍: 짝 단어의 순위 (낮을수록 좋음)
    for name, pairs in (("syn", ev["syn"]), ("rel", ev["rel"])):
        qrows = sorted({p[0] for p in pairs})
        partners = collections.defaultdict(list)
        for rid, w2 in pairs:
            partners[rid].append(s_idx[w2])
        ranks = []
        for rid, _, rk in run(qrows):
            own = s_idx[rows[rid]["word"]]
            for t in partners[rid]:
                ranks.append(rank_of(rk, t, {own}))
        ranks = np.array(ranks)
        res[f"{name}_med"] = float(np.median(ranks))
        res[f"{name}_h10"] = float((ranks <= 10).mean())
        res[f"{name}_h100"] = float((ranks <= 100).mean())

    # 2) 분야 순도@10: 같은 전문 분야 단어가 이웃 10개 중 몇 %
    pur = []
    for rid, _, rk in run(ev["field_q"]):
        own = s_idx[rows[rid]["word"]]
        rk[own] = -np.inf
        top = np.argpartition(rk, -10)[-10:]
        lab = ev["field"][rid]
        pur.append(np.mean([lab in ev["surface_fields"][t] for t in top]))
    res["field_p10"] = float(np.mean(pur))

    # 3) 정답 후보 표본: 글자 누수@20, 점수 분포(1·10·1000위), 허브
    ortho, s1, s10, s1000, med = [], [], [], [], []
    hub = collections.Counter()
    for rid, cos, rk in run(ev["target_q"]):
        w = rows[rid]["word"]
        own = s_idx[w]
        excl = [own] + [s_idx[f] for f in ev["fam"].get(w, ())]
        rk = rk.copy()
        rk[excl] = -np.inf
        order = np.argsort(-rk)[:1000]
        c = cos[order]
        s1.append(c[0]); s10.append(c[9]); s1000.append(c[999]); med.append(np.median(cos))
        top20 = order[:20]
        ortho.append(np.mean([bool(set(w) & set(surfaces[t])) for t in top20]))
        hub.update(order[:10].tolist())
    res["ortho20"] = float(np.mean(ortho))
    res["s1"], res["s10"], res["s1000"] = map(lambda a: float(np.mean(a)), (s1, s10, s1000))
    res["median"] = float(np.mean(med))
    res["gap"] = res["s10"] - res["s1000"]
    counts = np.array(list(hub.values()))
    res["hub_max"] = int(counts.max())
    res["hubs"] = " ".join(f"{surfaces[t]}({n})" for t, n in hub.most_common(5))
    return res


def neighbors(space, query_vec, rows, surfaces, s_idx, fam, rids, k=20):
    out = {}
    cos, rk = space.scores(query_vec(rids))
    for i, rid in enumerate(rids):
        w = rows[rid]["word"]
        r = rk[i].copy()
        r[[s_idx[w]] + [s_idx[f] for f in fam.get(w, ())]] = -np.inf
        top = np.argsort(-r)[:k]
        out[rid] = [(surfaces[t], float(cos[i, t])) for t in top]
    return out


# ------------------------------------------------------------------ main

DEFAULT = [
    "word/raw", "word/center", "word/center/abtt2", "word/center/abtt5", "word/center/abtt10",
    "word/center/abtt20", "word/center/whiten768", "word/center/abtt5/hub0.5",
    "def/center/abtt5", "defonly/center/abtt5",
    "blend0.3/center/abtt5", "blend0.5/center/abtt5", "blend0.7/center/abtt5",
    "blend0.5/center/abtt5/hub0.5",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-embedding-2")
    ap.add_argument("--configs", nargs="*", default=DEFAULT)
    ap.add_argument("--n-target", type=int, default=400, help="정답 후보 표본 수")
    ap.add_argument("--n-field", type=int, default=2000)
    ap.add_argument("--n-show", type=int, default=30, help="이웃 비교표에 넣을 정답 수")
    ap.add_argument("--hub-k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    rows = load_rows()
    surfaces, _ = build_units(rows, "word")
    s_idx = {w: i for i, w in enumerate(surfaces)}
    fam = families(surfaces)
    syn, rel = ref_pairs(rows)
    flab = field_labels(rows)
    sf = [set() for _ in surfaces]
    for rid, lab in flab.items():
        sf[s_idx[rows[rid]["word"]]].add(lab)
    rnd = random.Random(a.seed)
    pool = target_pool(rows)
    tq = rnd.sample(pool, min(a.n_target, len(pool)))
    ev = dict(syn=syn, rel=rel, field=flab, surface_fields=sf, fam=fam, target_q=tq,
              field_q=rnd.sample(sorted(flab), min(a.n_field, len(flab))))
    show = tq[: a.n_show]
    print(f"평가셋: 동의어쌍 {len(syn)}, 참조쌍 {len(rel)}, 분야 {len(set(flab.values()))}개/"
          f"{len(flab)}단어, 정답후보 {len(pool)}(표본 {len(tq)})", file=sys.stderr)

    mdir = CACHE / a.model
    fitted = {}

    def get_fit(src):
        if src not in fitted:
            p = mdir / f"{src}.npy"
            if not p.exists():
                return None
            t = time.time()
            fitted[src] = Fitted(np.load(p))
            ex = fitted[src].explained
            print(f"  [{src}] 고유분해 {time.time() - t:.1f}s, 상위 주성분 분산비 "
                  f"{' '.join(f'{x:.3f}' for x in ex[:5])}", file=sys.stderr)
        return fitted[src]

    results, nbrs = [], {}
    for cfg in a.configs:
        src, steps = parse_config(cfg)
        t = time.time()
        if src.startswith("blend"):
            # blend<α>: word+def,  blendo<α>: word+defonly,  blenda<α>: word+defall
            kind = src[5] if src[5].isalpha() else ""
            dsrc = {"": "def", "o": "defonly", "a": "defall"}[kind]
            alpha = float(src[5 + len(kind):])
            fw, fd = get_fit("word"), get_fit(dsrc)
            if fw is None or fd is None:
                print(f"건너뜀 {cfg}: word/def 임베딩 없음", file=sys.stderr)
                continue
            W, D = fw.transform(steps), fd.transform(steps)
            unit_surface = np.array([s_idx[r["word"]] for r in rows])
            U = l2n(alpha * W[unit_surface] + (1 - alpha) * D)
        else:
            f = get_fit(src)
            if f is None:
                print(f"건너뜀 {cfg}: {mdir / (src + '.npy')} 없음", file=sys.stderr)
                continue
            U = f.transform(steps)
            if src == "word":
                unit_surface = np.arange(len(surfaces))
            else:
                unit_surface = np.array([s_idx[r["word"]] for r in rows])

        word_unit = src == "word"

        def query_vec(rids, U=U, word_unit=word_unit):
            idx = [s_idx[rows[r]["word"]] for r in rids] if word_unit else list(rids)
            return U[idx]

        pen = None
        if steps.get("hub"):
            pen = steps["hub"] * hub_radius(U, a.hub_k)
        space = Space(U, unit_surface, len(surfaces), pen)
        m = evaluate(space, query_vec, rows, surfaces, s_idx, ev)
        m["config"] = cfg
        m["sec"] = round(time.time() - t, 1)
        results.append(m)
        nbrs[cfg] = neighbors(space, query_vec, rows, surfaces, s_idx, fam, show)
        print(f"{cfg:32s} syn_med={m['syn_med']:.0f} field_p10={m['field_p10']:.3f} "
              f"ortho20={m['ortho20']:.3f} s1/s10/s1000={m['s1']:.3f}/{m['s10']:.3f}/{m['s1000']:.3f} "
              f"({m['sec']}s)", file=sys.stderr)

    out = ROOT / "report" / a.model
    out.mkdir(parents=True, exist_ok=True)
    cols = ["config", "syn_med", "syn_h10", "syn_h100", "rel_med", "rel_h10", "field_p10", "ortho20",
            "s1", "s10", "s1000", "gap", "median", "hub_max", "hubs", "sec"]
    with open(out / "metrics.tsv", "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for m in results:
            fh.write("\t".join(f"{m[c]:.4f}" if isinstance(m[c], float) else str(m[c]) for c in cols) + "\n")
    with open(out / "neighbors.md", "w", encoding="utf-8") as fh:
        fh.write(f"# 이웃 단어 비교 ({a.model})\n\n정답의 파생형은 제외. 괄호 안은 후처리 후 cos×100.\n\n")
        for rid in show:
            r = rows[rid]
            fh.write(f"## {r['word']} ({r['origin'] or r['wtype']}) — {r['meaning'].splitlines()[0][:60]}\n\n")
            for cfg, nb in nbrs.items():
                fh.write(f"- **{cfg}**: " + ", ".join(f"{w}({c * 100:.0f})" for w, c in nb[rid]) + "\n")
            fh.write("\n")
    print(f"\n→ {out / 'metrics.tsv'}\n→ {out / 'neighbors.md'}", file=sys.stderr)
    print(json.dumps([{k: m[k] for k in cols} for m in results], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
