"""날짜별 퍼즐 생성기 (blenda0.5/center).

  python build_puzzles.py --count 365 --start 2026-12-10

벡터 구성 (postprocess.py 평가에서 고른 조합):
  W = center(word 임베딩)       — 표면형 단위
  D = center(defall 임베딩)     — 의미(행) 단위, 그 행의 모든 뜻풀이를 이어 붙인 텍스트
  U[행] = normalize(α·W[표면형(행)] + (1-α)·D[행]),  α = 0.5
  입력 단어 점수 = 그 표면형이 가진 의미들 중 최댓값
  공기: 점수 = 의미 + 0.5·공기′·(1 − 의미)  (공기′ = 정규화한 NPMI, make_cooc.py: 기초사전 용례 + FineWeb-2 표본)
       함께 쓰이는 말(라면 ↔ 끓이다·스프)만 올라가고, 공기가 0인 단어는 의미 점수 그대로
  정답 쪽만: A[행] = normalize(0.4·W + 0.4·D + 0.2·E),  E = center(example 임베딩)
             E 는 그 단어의 한국어기초사전 용례(정답 단어를 ○로 가림, vocab_examples.tsv)
             용례가 없는 정답은 0.4·W + 0.4·D.  점수 = 추측어 표면형의 뜻들 중 max(A·U)

정답 선택:
  품사 비율 명사 70 · 동사 15 · 형용사 10 · 부사 5 (%) — 20일 묶음마다 14·3·2·1개를 섞어 배치
  등급 비율 1~3등급 85 · 4등급 15 (%) — 20일 묶음마다 17·3개를 섞어 품사 순서와 짝지음
  후보 = 1~4등급 · 일반어 · 2글자 이상 (common.target_pool), 10위 유사도 하위 20%(명사 기준선) 제외
  합성어 제외: 두 기초 어휘로 쪼개지고 의미가 두 부분 모두와 가까운 단어 (국어사전, 공놀이하다; 유사도 ≥ 0.40)
  같은 어근 묶음(공부 ↔ 공부하다)은 1년 안에 한 번만 정답으로 나온다

출력 (site/data/ — GitHub Pages로 그대로 배포):
  inf/NNNN.bin    무한 모드 퍼즐 (매일 문제와 겹치지 않는 정답, 키스트림 번호 = n + 1,000,000)
  words.json      입력 가능한 표면형 37,720개 (점수 배열의 순서)
  config.json     1번 퍼즐 날짜(KST)·퍼즐 수
  p/NNNN.bin      퍼즐 하나: 메타(정답·뜻풀이·파생형) + int16 점수(cos×100×100) × 단어 수,
                  XOR 난독화. 정답 = 10000, 파생형 = -32768. 순위는 브라우저가 계산한다.
"""
import argparse
import collections
import math
import datetime as dt
import json
import random
import sys
from pathlib import Path

import numpy as np

from common import CACHE, ROOT, build_units, compound_splits, families, load_rows, target_pool

MODEL = "gemini-embedding-2"
ANSWER = 10000      # 정답 표시값 (cos×100×100 의 최댓값)
FAMILY = -32768     # 정답의 파생형 표시값 (실제 점수는 meta.fam)
MAGIC = b"GKP1"


def keystream(n, length):
    """xorshift32 키스트림 — web/app.js 의 unmask()와 반드시 같아야 한다."""
    x = ((n * 0x9E3779B1) ^ 0x5EED1234) & 0xFFFFFFFF or 1
    out = bytearray(length + 3)
    for i in range(0, length, 4):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out[i:i + 4] = x.to_bytes(4, "little")
    return np.frombuffer(bytes(out[:length]), dtype=np.uint8)


def encode(n, meta, score):
    """[MAGIC][uint32 메타 길이][메타 JSON][int16 점수 × 단어 수] 를 키스트림으로 XOR.
    정답이 파일에 평문으로 보이지 않게 하는 난독화일 뿐, 암호화가 아니다."""
    mj = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(mj) % 2:
        mj += b" "
    raw = MAGIC + len(mj).to_bytes(4, "little") + mj + score.astype("<i2").tobytes()
    return (np.frombuffer(raw, dtype=np.uint8) ^ keystream(n, len(raw))).tobytes()


INF_KEY = 1_000_000   # 무한 모드 파일의 키스트림 번호 = 문제 번호 + INF_KEY (app.js 와 같아야 함)


def decode(n, raw):
    b = (np.frombuffer(raw, dtype=np.uint8) ^ keystream(n, len(raw))).tobytes()
    assert b[:4] == MAGIC, f"퍼즐 {n} 형식 오류"
    L = int.from_bytes(b[4:8], "little")
    return json.loads(b[8:8 + L])


def read_answers(out, rows, sub="p", key_offset=0, count=None):
    """기존 퍼즐 파일에서 정답 행 id 를 되찾는다 (표기·품사·뜻풀이가 같은 행)."""
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    key = {(r["word"], r["pos"], r["meaning"]): r["id"] for r in rows if r["src"] == "basic"}
    rids = []
    for n in range(1, (count or cfg["count"]) + 1):
        m = decode(n + key_offset, (out / sub / f"{n:04d}.bin").read_bytes())
        rids.append(key[(m["word"], m["pos"], m["meaning"])])
    return rids, cfg


def l2n(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def center(X):
    X = l2n(X.astype(np.float32))
    return l2n(X - X.mean(0))


def build_space(rows, surfaces, alpha, defs="defall"):
    s_idx = {w: i for i, w in enumerate(surfaces)}
    W = center(np.load(CACHE / MODEL / "word.npy"))
    O = center(np.load(CACHE / MODEL / f"{defs}.npy"))
    us = np.array([s_idx[r["word"]] for r in rows])
    U = l2n(alpha * W[us] + (1 - alpha) * O)
    order = np.argsort(us, kind="stable")
    sorted_s = us[order]
    starts = np.flatnonzero(np.r_[True, sorted_s[1:] != sorted_s[:-1]])
    assert len(starts) == len(surfaces)
    return U, order, starts


def surface_cos(U, order, starts, rids, A=None):
    """정답 행(rids)과 모든 표면형의 유사도 = 표면형의 뜻들 중 최댓값. A: 정답 쪽 벡터(없으면 U[rids])."""
    S = (U[rids] if A is None else A) @ U.T
    return np.maximum.reduceat(S[:, order], starts, axis=1)


def answer_space(rows, surfaces, wW, wD, wE):
    """정답 쪽 벡터: normalize(wW·W + wD·D + wE·E). E = 용례 임베딩 (정답 후보 행만, cache/…/example.npy).

    추측어 쪽은 build_space 의 U 그대로 — 예문은 정답의 '쓰임' 정보를 더해 순위를 매기는 데만 쓴다.
    용례가 없는 행은 wE 를 빼고 wW·W + wD·D. 반환: {행 id: 벡터}.
    """
    s_idx = {w: i for i, w in enumerate(surfaces)}
    W = center(np.load(CACHE / MODEL / "word.npy"))
    D = center(np.load(CACHE / MODEL / "defall.npy"))
    ex = {}
    if wE > 0:
        _, units = build_units(rows, "example")
        E = center(np.load(CACHE / MODEL / "example.npy"))
        assert len(E) == len(units), "용례 임베딩이 vocab_examples.tsv 와 맞지 않음 → make_embeddings.py --variants example"
        ex = {u["row_id"]: e for u, e in zip(units, E)}

    def vec(rid):
        v = wW * W[s_idx[rows[rid]["word"]]] + wD * D[rid]
        return v + wE * ex[rid] if rid in ex else v
    return vec


def cooc_space(surfaces, fam, norm=0.48, k=3.0, sources=("krdict", "fineweb")):
    """공기 점수 함수: 단어 → 모든 표면형에 대한 공기′ ∈ [0, 1] (make_cooc.py 결과를 합쳐서).

    공기 = max(NPMI, 0) · c/(c+k)     NPMI = log(p(a,b)/(p(a)p(b))) / −log p(a,b),  c = 함께 나온 문장 수
    공기′ = min(공기 / norm, 1)        norm 0.48 = 단어별 공기 상위 30개 값의 95% 지점 (FineWeb 2% 표본 기준)
    정답 쪽은 어근 묶음(간파 + 간파하다)의 문장을 합쳐 센다.
    """
    import scipy.sparse as sp
    cdir = CACHE / "cooc"
    C = df = None
    N = 0
    for name in sources:
        if not (cdir / f"{name}.npz").exists():
            print(f"공기 통계 없음: {cdir / name}.npz (make_cooc.py {name}) — 건너뜀", file=sys.stderr)
            continue
        M = sp.load_npz(cdir / f"{name}.npz").tocsr()
        d = np.load(cdir / f"{name}_df.npy").astype(np.float64)
        n = json.loads((cdir / f"{name}.json").read_text(encoding="utf-8"))["sentences"]
        assert M.shape[0] == len(surfaces), f"{name}: 단어 수가 다름 → make_cooc.py 다시 실행"
        C, df, N = (M, d, n) if C is None else (C + M, df + d, N + n)
        print(f"공기 통계 {name}: 문장 {n:,}", file=sys.stderr)
    assert C is not None, "공기 통계가 없음 (--cooc-weight 0 으로 끄기)"
    C = C.tocsr()
    s_idx = {w: i for i, w in enumerate(surfaces)}

    def assoc(word):
        ids = [s_idx[x] for x in [word, *sorted(fam.get(word, ()))]]
        row = sum(C.getrow(i) for i in ids).tocsr()
        da = sum(df[i] for i in ids)
        j, c = row.indices, row.data.astype(np.float64)
        out = np.zeros(len(surfaces), np.float32)
        if da == 0 or len(j) == 0:
            return out
        pab = c / N
        npmi = np.log(pab / ((da / N) * (df[j] / N))) / -np.log(pab)
        out[j] = np.minimum(np.maximum(npmi, 0) * c / (c + k) / norm, 1)
        return out
    return assoc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=365)
    ap.add_argument("--start", default=dt.date.today().isoformat(), help="1번 퍼즐 날짜 (KST)")
    ap.add_argument("--alpha", type=float, default=0.5, help="단어 임베딩 가중치 (나머지는 뜻풀이)")
    ap.add_argument("--defs", default="defall", choices=["defall", "defonly"],
                    help="뜻풀이 임베딩: defall=모든 뜻, defonly=첫 번째 뜻만")
    ap.add_argument("--answer-weights", default="0.4,0.4,0.2",
                    help="정답 쪽 벡터 가중치 단어,뜻풀이,예문 (추측어 쪽은 --alpha 그대로). 예문 0이면 끔")
    ap.add_argument("--cooc-weight", type=float, default=0.5,
                    help="공기 비중 λ: 점수 = 의미 + λ·공기′·(1 − 의미). 공기가 0인 단어는 의미 점수 그대로. 0이면 끔")
    ap.add_argument("--cooc-norm", type=float, default=0.48, help="공기 정규화 기준 (이 값 이상 = 1)")
    ap.add_argument("--seed", type=int, default=68140520, help="정답 순서 셔플 시드 (= config.json version)")
    ap.add_argument("--mix", default="명사:70,동사:15,형용사:10,부사:5",
                    help="품사 비율(%). 이 비율의 최소 묶음(기본 20일) 안에서 순서를 섞는다")
    ap.add_argument("--max-grade", type=int, default=4, help="정답 후보 최대 등급 (국어 기초 어휘 1~5)")
    ap.add_argument("--hard-pct", type=int, default=15,
                    help="정답 중 4등급 이상(어려운 단어) 비율(%%). 20일 묶음마다 3개를 섞어 배치")
    ap.add_argument("--min-s10-pct", type=float, default=20,
                    help="10위 유사도가 명사 후보 하위 이 퍼센트보다 낮은 정답(이웃이 빈약한 단어)은 제외")
    ap.add_argument("--compound-sim", type=float, default=0.40,
                    help="합성어 제외: 두 기초 어휘로 분해되고 단어와 두 부분의 유사도가 모두 이 값 이상이면 "
                         "정답에서 제외 (국어사전=국어+사전, 공놀이하다=공+놀이). 0 이하면 끄기")
    ap.add_argument("--out", default=str(ROOT / "site" / "data"))
    ap.add_argument("--inf-seed", type=int, default=314189437, help="무한 모드 셔플 시드 (= config.json inf.version)")
    ap.add_argument("--keep-first", type=int, default=0,
                    help="이미 공개된 앞쪽 매일 문제 K개의 정답은 유지하고 나머지만 새로 뽑는다 (version 유지)")
    ap.add_argument("--inf-count", type=int, default=1000,
                    help="무한 모드 문제 수 (매일 문제와 겹치지 않는 별도 정답, data/inf/)")
    ap.add_argument("--keep-answers", action="store_true",
                    help="이미 만든 퍼즐(site/data)의 정답·시작일·version 을 그대로 두고 점수만 다시 계산 "
                         "(단어를 추가했을 때). --count 가 더 크면 뒤에 새 정답을 이어 붙인다")
    a = ap.parse_args()

    rows = load_rows()
    surfaces, _ = build_units(rows, "word")
    s_idx = {w: i for i, w in enumerate(surfaces)}
    fam = families(surfaces)
    U, order, starts = build_space(rows, surfaces, a.alpha, a.defs)
    mix = {k: int(v) for k, v in (x.split(":") for x in a.mix.split(","))}
    wW, wD, wE = map(float, a.answer_weights.split(","))
    avec = answer_space(rows, surfaces, wW, wD, wE)
    A_of = lambda ids: l2n(np.stack([avec(r) for r in ids]))

    def s10_of(cands):
        out = np.empty(len(cands), dtype=np.float32)
        for i in range(0, len(cands), 512):
            ids = cands[i:i + 512]
            C = surface_cos(U, order, starts, ids, A_of(ids))
            for j, rid in enumerate(ids):
                C[j, s_idx[rows[rid]["word"]]] = -9
                for f in fam.get(rows[rid]["word"], ()):
                    C[j, s_idx[f]] = -9
            out[i:i + len(ids)] = -np.partition(-C, 9, axis=1)[:, 9]
        return out

    # 합성어: 두 기초 어휘의 단순 결합(국어사전, 김치찌개, 공놀이하다)은 정답에서 뺀다.
    # 의미가 두 부분 모두와 가까울 때만 합성어로 본다 → 주사위(주+사위)·운동장(운+동장) 같은 우연한 분해는 남는다.
    basic = {r["word"] for r in rows if r.get("src", "basic") == "basic"}
    rows_of = collections.defaultdict(list)
    for r in rows:
        rows_of[r["word"]].append(r["id"])

    def word_sim(x, y):
        return float((U[rows_of[x]] @ U[rows_of[y]].T).max())

    def is_compound(w, pos):
        return any(rows_of[stem] and min(word_sim(stem, p), word_sim(stem, q)) >= a.compound_sim
                   for stem, p, q in compound_splits(w, pos, basic))

    # 품사별 정답 후보: 표면형당 하나 (등급이 가장 낮은 = 가장 기본적인 의미)
    pools, s10s = {}, {}
    for pos in mix:
        best = {}
        for rid in target_pool(rows, max_grade=a.max_grade, pos=pos):
            w = rows[rid]["word"]
            if w not in best or rows[rid]["grade"] < rows[best[w]]["grade"]:
                best[w] = rid
        pools[pos] = sorted(best.values())
        if a.compound_sim > 0:
            before = len(pools[pos])
            pools[pos] = [rid for rid in pools[pos] if not is_compound(rows[rid]["word"], pos)]
            print(f"{pos}: 합성어 제외 {before} → {len(pools[pos])}", file=sys.stderr)
        s10s[pos] = s10_of(pools[pos])
    # 품질 필터: 기준선은 명사 후보의 하위 백분위 (모든 품사에 같은 기준)
    cut = np.percentile(s10s["명사"], a.min_s10_pct)
    rnd = random.Random(a.seed)
    for pos in mix:
        before = len(pools[pos])
        pools[pos] = [rid for rid, v in zip(pools[pos], s10s[pos]) if v >= cut]
        rnd.shuffle(pools[pos])
        print(f"{pos}: 후보 {before} → 품질 필터 후 {len(pools[pos])} (10위 유사도 ≥ {cut:.3f})", file=sys.stderr)
    # 등급 층: hard = 4등급 이상, base = 1~3등급. 후보 목록을 (품사, 층)별로 나눈다
    tier = lambda rid: "hard" if rows[rid]["grade"] >= 4 else "base"
    pools = {(pos, t): [rid for rid in pools[pos] if tier(rid) == t] for pos in mix for t in ("base", "hard")}

    # 날짜별 품사: 비율의 최소 묶음(70/15/10/5 → 20일: 14/3/2/1)마다 순서를 섞는다.
    # 묶음 단위로 고정되므로 --count 를 늘려도 앞쪽 문제는 바뀌지 않는다.
    # 등급 층도 같은 방식: hard 15% → 20일 묶음마다 hard 3 · base 17 (품사 묶음과 따로 섞어 짝지음)
    def blocks(ratio):
        g = math.gcd(*[v for v in ratio.values() if v])
        return [k for k, v in ratio.items() for _ in range(v // g)]
    block = blocks(mix)
    tblock = blocks({"base": 100 - a.hard_pct, "hard": a.hard_pct})

    def make_slots(rng, n):
        def seq(b0):
            out = []
            while len(out) < n:
                b = b0[:]
                rng.shuffle(b)
                out += b
            return out[:n]
        return list(zip(seq(block), seq(tblock)))

    def pick(slots, pools, used, chosen):
        """(품사, 등급 층)별로 섞인 후보를 차례로 꺼내되, 이미 나온 정답과 같은 단어·같은 어근 묶음이면 건너뛴다."""
        ptr = dict.fromkeys(pools, 0)
        for slot in slots[len(chosen):]:
            while True:
                if ptr[slot] >= len(pools[slot]):
                    sys.exit(f"{slot} 후보 부족 (--count/--inf-count 줄이기)")
                rid = pools[slot][ptr[slot]]
                ptr[slot] += 1
                w = rows[rid]["word"]
                if w not in used:
                    break
            chosen.append(rid)
            used |= {w} | fam.get(w, set())
        return chosen

    out = Path(a.out)
    used, chosen = set(), []
    slots = make_slots(rnd, a.count)
    inf_pools = {k: v[:] for k, v in pools.items()}  # 무한 모드는 같은 후보를 다른 순서로
    if a.keep_answers or a.keep_first:
        kept, old_cfg = read_answers(out, rows, count=a.keep_first or None)
        a.start, a.seed = old_cfg["start"], old_cfg["version"]
        for rid in kept:
            chosen.append(rid)
            used |= {rows[rid]["word"]} | fam.get(rows[rid]["word"], set())
        print(f"기존 정답 {len(kept)}개 유지 (시작 {a.start}, version {a.seed})", file=sys.stderr)
    chosen = pick(slots, pools, used, chosen)[: a.count]
    dist = lambda ids: (dict(collections.Counter(rows[r]["pos"] for r in ids)),
                        dict(sorted(collections.Counter(rows[r]["grade"] for r in ids).items())))
    print("매일 문제 품사·등급 분포:", *dist(chosen), file=sys.stderr)

    # 무한 모드: 매일 문제 정답·어근 묶음과 겹치지 않는 정답 (별도 시드)
    inf_seed = a.inf_seed
    inf_chosen = []
    old_inf = None
    if a.keep_answers and (out / "inf").exists():
        old_inf = json.loads((out / "config.json").read_text(encoding="utf-8")).get("inf")
    if old_inf:
        inf_seed = old_inf["version"]
        kept, _ = read_answers(out, rows, "inf", INF_KEY, old_inf["count"])
        inf_chosen = kept[: a.inf_count]
        for rid in inf_chosen:
            used |= {rows[rid]["word"]} | fam.get(rows[rid]["word"], set())
        print(f"기존 무한 모드 정답 {len(inf_chosen)}개 유지", file=sys.stderr)
    inf_rnd = random.Random(inf_seed)
    for k in inf_pools:
        inf_rnd.shuffle(inf_pools[k])
    inf_chosen = pick(make_slots(inf_rnd, a.inf_count), inf_pools, used, inf_chosen)
    print("무한 모드 품사·등급 분포:", *dist(inf_chosen), file=sys.stderr)

    (out / "words.json").write_text(json.dumps(surfaces, ensure_ascii=False, separators=(",", ":")),
                                    encoding="utf-8")
    (out / "config.json").write_text(json.dumps(dict(
        start=a.start, count=a.count, n_words=len(surfaces), model=MODEL,
        config=f"word{a.alpha:g}+{a.defs}/center" + (f" answer={a.answer_weights}" if wE else "")
               + (f" cooc={a.cooc_weight:g}/{a.cooc_norm:g}" if a.cooc_weight > 0 else ""),
        mix=a.mix, version=a.seed,
        inf=dict(count=len(inf_chosen), version=inf_seed)), ensure_ascii=False, indent=1), encoding="utf-8")

    cooc = cooc_space(surfaces, fam, a.cooc_norm) if a.cooc_weight > 0 else None

    def write_set(sub, ids_all, key_offset):
        pdir = out / sub
        pdir.mkdir(parents=True, exist_ok=True)
        for old in pdir.glob("*.bin"):
            old.unlink()
        for n0 in range(0, len(ids_all), 256):
            ids = ids_all[n0:n0 + 256]
            C = surface_cos(U, order, starts, ids, A_of(ids))
            for j, rid in enumerate(ids):
                n = n0 + j + 1
                r = rows[rid]
                if a.cooc_weight > 0:      # 함께 쓰이는 말은 의미 점수와 100 사이의 남은 거리 일부를 채운다
                    C[j] += a.cooc_weight * cooc(r["word"]) * (1 - C[j])
                t = s_idx[r["word"]]
                fam_idx = [s_idx[f] for f in fam.get(r["word"], ())]
                score = np.round(C[j] * 10000).astype(np.int16)
                meta = dict(n=n, word=r["word"], origin=r["origin"], pos=r["pos"], wtype=r["wtype"],
                            grade=r["grade"], meaning=r["meaning"],
                            fam=[[int(i), int(score[i])] for i in fam_idx])
                score[t] = ANSWER
                score[fam_idx] = FAMILY
                (pdir / f"{n:04d}.bin").write_bytes(encode(n + key_offset, meta, score))
            print(f"  [{sub}] {min(n0 + 256, len(ids_all))}/{len(ids_all)}", file=sys.stderr)
        size = sum(p.stat().st_size for p in pdir.glob("*.bin")) / 1e6
        print(f"완료: {pdir} (퍼즐 {len(ids_all)}개, {size:.1f}MB)", file=sys.stderr)

    write_set("p", chosen, 0)
    write_set("inf", inf_chosen, INF_KEY)

if __name__ == "__main__":
    main()
