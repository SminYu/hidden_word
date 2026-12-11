"""공기(共起) 통계: 두 단어가 같은 문장(가까운 위치)에 함께 나온 횟수 → cache/cooc/.

  pip install kiwipiepy scipy pyarrow huggingface_hub xlrd
  python make_cooc.py krdict 1_*.xls 2_*.xls 3_*.xls     # 한국어기초사전 용례 (약 63만 문장, 1분)
  python make_cooc.py fineweb --row-groups 1400          # FineWeb-2 한국어 무작위 표본 (row group 1개 ≈ 문서 1,000개)

말뭉치
  krdict   한국어기초사전 용례(<구>·<문장>·<대화>), 문장 하나를 단위로 함께 나온 내용어 쌍
  fineweb  HuggingFaceFW/fineweb-2 data/kor_Hang (웹 문서). 문장 안에서 내용어 10개 거리 이내의 쌍.
           25개 parquet 파일에서 row group 을 무작위로 골라 받는다 (전체 106GB 중 200개 ≈ 0.2%)

내용어 = Kiwi 형태소 분석으로 명사·동사·형용사·부사·어근을 기본형으로 (끓였다 → 끓이다,
공부했다 → 공부하다, 중요성 → 중요성) 바꾼 뒤 입력 가능한 표제어(words.json 과 같은 51,380개)에 있는 것만.

결과 (cache/cooc/{krdict,fineweb}.npz · _df.npy · .json): 대칭 희소 행렬 C[a,b] = 함께 나온 문장 수,
df[a] = 그 단어가 나온 문장 수, json 의 sentences = 문장 수. build_puzzles.py 가 둘을 더해 NPMI 를 계산한다.
"""
import argparse
import gzip
import json
import random
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cache" / "cooc"
CONTENT = {"NNG", "NNP", "VV", "VA", "MAG", "XR", "VV-R", "VA-R", "VV-I", "VA-I"}
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
WIN = 10
FW_REPO = "datasets/HuggingFaceFW/fineweb-2/data/kor_Hang/train/"
FW_FILES = [f"{a:03d}_{b:05d}.parquet" for a in range(5) for b in range(5)]

_kiwi = _s_idx = None


def _init():
    global _kiwi, _s_idx
    from kiwipiepy import Kiwi
    sys.path.insert(0, str(ROOT))
    from common import build_units, load_rows
    surfaces, _ = build_units(load_rows(), "word")
    _s_idx = {w: i for i, w in enumerate(surfaces)}
    _kiwi = Kiwi()


def lemmas(toks):
    """Kiwi 토큰 → 표제어 목록 (접두·접미사, ~하다/~되다 를 붙여 표제어가 되면 붙인다)."""
    vocab = _s_idx
    lem, prev, pfx = [], None, None
    for t in toks:
        tag = t.tag
        if tag in ("XSV", "XSA") and prev is not None:          # 공부 + 하 → 공부하다
            cand = lem[-1] + t.form + "다"
            if cand in vocab:
                lem[-1] = cand
            prev = None
            continue
        if tag == "XSN" and lem and prev is not None and lem[-1] + t.form in vocab:   # 중요 + 성
            lem[-1] = prev = lem[-1] + t.form
            continue
        if tag == "XPN":                                          # 생 + 고기
            pfx = t.form
            continue
        if tag in ("NNG", "NNP") and pfx and pfx + t.form in vocab:
            w = pfx + t.form
            pfx = None
            lem.append(w)
            prev = w
            continue
        pfx = None
        if tag in CONTENT:
            w = t.form + "다" if tag.startswith(("VV", "VA")) else t.form
            if w in vocab:
                lem.append(w)
                prev = w
                continue
        prev = None
    return lem


def count(sents, window):
    """문장 목록 → (쌍 행렬(위삼각), df, 문장 수)."""
    import scipy.sparse as sp
    V = len(_s_idx)
    A, B = [], []
    df = np.zeros(V, np.int32)
    ns = 0
    for s in sents:
        L = [_s_idx[w] for w in lemmas(_kiwi.tokenize(s, normalize_coda=True))]
        if not L:
            continue
        ns += 1
        df[list(set(L))] += 1
        seen = set()
        for i in range(len(L)):
            for j in range(i + 1, min(len(L), i + 1 + window) if window else len(L)):
                a, b = L[i], L[j]
                if a != b:
                    k = (a, b) if a < b else (b, a)
                    if k not in seen:
                        seen.add(k)
                        A.append(k[0])
                        B.append(k[1])
    M = sp.coo_matrix((np.ones(len(A), np.float32), (A, B)), shape=(V, V)).tocsr()
    return M, df, ns


def _count_chunk(args):
    return count(*args)


def _count_file(path):
    with gzip.open(path, "rt", encoding="utf-8") as g:
        docs = g.read().split("\n\x00\n")
    sents = [s.strip() for d in docs for s in SPLIT.split(d)
             if 8 <= len(s.strip()) <= 400 and re.search("[가-힣]", s)]
    return count(sents, WIN)


def run_pool(func, jobs, name, meta):
    import scipy.sparse as sp
    C = DF = None
    ns = 0
    t0 = time.time()
    with Pool(4, initializer=_init) as pool:
        for i, (M, df, n) in enumerate(pool.imap_unordered(func, jobs), 1):
            C = M if C is None else C + M
            DF = df.astype(np.int64) if DF is None else DF + df
            ns += n
            if i % 10 == 0 or i == len(jobs):
                print(f"  [{name}] {i}/{len(jobs)} 문장 {ns:,} ({time.time() - t0:.0f}초)", file=sys.stderr, flush=True)
    C = (C + C.T).tocsr()
    OUT.mkdir(parents=True, exist_ok=True)
    sp.save_npz(OUT / f"{name}.npz", C)
    np.save(OUT / f"{name}_df.npy", DF)
    (OUT / f"{name}.json").write_text(json.dumps(dict(meta, sentences=ns, pairs=int(C.nnz)), ensure_ascii=False, indent=1))
    print(f"→ {OUT / name}.npz: 문장 {ns:,}, 단어 쌍 {C.nnz:,}", file=sys.stderr)


def krdict(paths):
    import xlrd
    tag = re.compile(r"^<(구|문장|대화)>\s*(.*)$")
    sents, seen = [], set()
    for p in sorted(paths, key=lambda p: Path(p).name):
        sh = xlrd.open_workbook(p, on_demand=True).sheet_by_index(0)
        col = sh.row_values(0).index("용례")
        for i in range(1, sh.nrows):
            for line in str(sh.cell_value(i, col)).split("\n"):
                m = tag.match(line.strip())
                if m:
                    t = re.sub(r"^[가-힣]: ", "", m.group(2).strip())   # 대화의 '가: ' 떼기
                    if t and t not in seen:
                        seen.add(t)
                        sents.append(t)
    print(f"용례 {len(sents):,}문장", file=sys.stderr)
    chunks = [(sents[i:i + 20000], 0) for i in range(0, len(sents), 20000)]   # 0 = 문장 전체가 창
    run_pool(_count_chunk, chunks, "krdict", dict(source="한국어기초사전 용례", window="sentence"))


def fineweb(n_groups, seed):
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    work = OUT / "fineweb.work"
    work.mkdir(parents=True, exist_ok=True)
    n_rg = {}
    for fn in FW_FILES:
        with fs.open(FW_REPO + fn, "rb", block_size=1 << 20) as f:
            n_rg[fn] = pq.ParquetFile(f).metadata.num_row_groups
    pool_ = [(fn, rg) for fn in FW_FILES for rg in range(n_rg[fn])]
    jobs = random.Random(seed).sample(pool_, n_groups)
    print(f"FineWeb-2 kor_Hang row group {len(pool_):,}개 중 {n_groups}개", file=sys.stderr)

    def get(job):
        fn, rg = job
        dst = work / f"{fn[:-8]}_{rg:04d}.txt.gz"
        if dst.exists():
            return dst
        for k in range(5):
            try:
                with fs.open(FW_REPO + fn, "rb", block_size=8 << 20) as f:
                    texts = pq.ParquetFile(f).read_row_group(rg, columns=["text"]).column("text").to_pylist()
                tmp = dst.with_suffix(".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8") as g:
                    for x in texts:
                        g.write(x.replace("\x00", " ") + "\n\x00\n")
                tmp.replace(dst)
                return dst
            except Exception as e:          # 네트워크 끊김 → 잠시 후 다시
                print(f"  재시도 {job}: {e}", file=sys.stderr)
                time.sleep(2 ** k)
        raise RuntimeError(f"받기 실패: {job}")

    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        files = []
        for i, p in enumerate(ex.map(get, jobs), 1):
            files.append(p)
            if i % 50 == 0 or i == len(jobs):
                print(f"  받기 {i}/{len(jobs)} ({time.time() - t0:.0f}초)", file=sys.stderr, flush=True)
    run_pool(_count_file, files, "fineweb",
             dict(source="HuggingFaceFW/fineweb-2 kor_Hang", row_groups=n_groups, seed=seed, window=WIN))
    print(f"원문 {work} 는 지워도 됩니다.", file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["krdict", "fineweb"])
    ap.add_argument("xls", nargs="*", help="krdict: 한국어기초사전 엑셀 파일")
    ap.add_argument("--row-groups", type=int, default=1400, help="fineweb: 받을 row group 수 (≈ 문서 1,000개씩)")
    ap.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()
    krdict(a.xls) if a.source == "krdict" else fineweb(a.row_groups, a.seed)
