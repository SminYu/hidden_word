"""공기 계산에 쓴 말뭉치 크기: 문서 · 문장 · 어절 · 글자 · 용량.

  python analysis/corpus_size.py fineweb            # cache/cooc/fineweb.work (make_cooc.py 가 받은 원문, 지우기 전)
  python analysis/corpus_size.py krdict 1_*.xls 2_*.xls 3_*.xls

결과 (2026-12)
  FineWeb-2 2% (row group 1,400): 문서 140만 · 문장 5,310만(공기 계산 4,309만) · 어절 5.09억 ·
                                  글자 22.97억(공백 제외 17.89억, 한글 14.66억) · UTF-8 5.26GB · gzip 1.99GB
  기초사전 용례: 63만 4,955개(구 34.8만 · 문장 16.2만 · 대화 12.4만) · 어절 299만 · 글자 1,163만 · UTF-8 29MB
"""
import glob
import gzip
import re
import sys
from multiprocessing import Pool

from _lib import CACHE, read_krdict

SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")    # make_cooc.py 와 같은 문장 나누기
HANG = re.compile(r"[가-힣]")
TAG = re.compile(r"^<(구|문장|대화)>\s*(.*)$")


def stat(texts):
    t = "\n".join(texts)
    return dict(eojeol=sum(len(x.split()) for x in texts), chars=sum(map(len, texts)),
                nonspace=sum(1 for c in t if not c.isspace()), hangul=len(HANG.findall(t)), bytes=len(t.encode("utf-8")))


def fw_file(fn):
    docs = [d for d in gzip.open(fn, "rt", encoding="utf-8").read().split("\n\x00\n") if d.strip()]
    s = stat(docs)
    s.update(docs=len(docs), sents=sum(1 for d in docs for x in SPLIT.split(d) if x.strip()))
    return s


def main():
    if sys.argv[1] == "fineweb":
        fs = sorted(glob.glob(str(CACHE / "cooc" / "fineweb.work" / "*.txt.gz")))
        if not fs:
            sys.exit("원문 없음: make_cooc.py fineweb 이 받은 cache/cooc/fineweb.work 가 필요")
        with Pool(4) as p:
            rs = p.map(fw_file, fs, chunksize=10)
        tot = {k: sum(r[k] for r in rs) for k in rs[0]}
        import os
        tot["gzip"] = sum(os.path.getsize(f) for f in fs)
    else:
        seen, kinds, n = [], {}, 0
        sset = set()
        for r in read_krdict(sys.argv[2:], cols=("용례",)):
            for line in r["용례"].split("\n"):
                m = TAG.match(line.strip())
                if m:
                    n += 1
                    t = re.sub(r"^[가-힣]: ", "", m.group(2).strip())
                    if t and t not in sset:
                        sset.add(t); seen.append(t); kinds[m.group(1)] = kinds.get(m.group(1), 0) + 1
        tot = dict(raw=n, sents=len(seen), kinds=kinds, **stat(seen))
    for k, v in tot.items():
        print(f"{k}\t{v:,}" if isinstance(v, int) else f"{k}\t{v}")


if __name__ == "__main__":
    main()
