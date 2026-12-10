"""정답 후보 단어의 용례(예문)를 한국어기초사전에서 뽑아 vocab_examples.tsv 로 저장한다.

  pip install xlrd
  python make_examples.py 1_30000_*.xls 2_30000_*.xls 3_16833_*.xls
  python make_embeddings.py --variants example      # → cache/gemini-embedding-2/example.npy

용례 임베딩은 정답 쪽 벡터에만 쓰이므로(build_puzzles.py --answer-weights) 정답 후보 행만 뽑는다.
  - 후보: common.target_pool 1~4등급 · 명사/동사/형용사/부사, 표기·품사당 등급이 가장 낮은 행
  - krdict 항목 연결: 같은 표제어·품사 → 원어가 겹치는 것 → 뜻풀이 글자 2-gram 이 가장 비슷한 것
  - 텍스트: 뜻마다 <문장> 2개 + <구> 3개까지, 뜻을 번갈아 담아 420자 이내
  - 예문 속 정답 단어는 ○로 가린다 (명사·부사는 표기 그대로, 동사·형용사는 어간+활용 어미까지:
    '맛있게 먹었다' → '맛있게 ○'). 가리지 않으면 글자가 같은 단어가 위로 올라온다
  - 용례가 없는 후보는 빠진다 (그 정답은 단어·뜻풀이만으로 벡터를 만든다)
"""
import collections
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "vocab_examples.tsv"
TAG = re.compile(r"^<(구|문장|대화)>\s*(.*)$")


def read_xls(paths):
    import xlrd
    cols = ("표제어", "동형어 번호", "구분", "품사", "원어", "뜻풀이", "용례")
    for p in sorted(paths, key=lambda p: Path(p).name):
        sh = xlrd.open_workbook(p, on_demand=True).sheet_by_index(0)
        hdr = sh.row_values(0)
        ix = {c: hdr.index(c) for c in cols}
        for i in range(1, sh.nrows):
            r = sh.row_values(i)
            yield {c: str(r[j]).strip() for c, j in ix.items()}
        print(f"{Path(p).name}: {sh.nrows - 1:,}행", file=sys.stderr)


def bigrams(s):
    s = re.sub(r"[^가-힣]", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def ex_text(examples, max_sent=2, max_phr=3, cap=420):
    parts = []
    for blob in examples:
        sents, phr = [], []
        for line in blob.split("\n"):
            m = TAG.match(line.strip())
            if not m:
                continue
            t, x = m.groups()
            if t == "문장":
                sents.append(x.strip())
            elif t == "구":
                phr.append(x.strip())
        parts.append(sents[:max_sent] + phr[:max_phr])
    out, n = [], 0
    for i in range(max(map(len, parts)) if parts else 0):     # 뜻별로 번갈아 담는다
        for p in parts:
            if i < len(p) and n + len(p[i]) <= cap:
                out.append(p[i])
                n += len(p[i]) + 1
    return " ".join(out)


def mask(text, word, pos):
    if pos in ("명사", "부사"):
        return text.replace(word, "○")
    stem = word[:-1]
    return re.sub(re.escape(stem) + r"[가-힣]*", "○", text) if stem else text


def main(paths):
    sys.path.insert(0, str(ROOT))
    from common import load_rows, target_pool
    rows = load_rows()

    ent = collections.OrderedDict()             # (표제어, 동형어 번호) → 원어·뜻풀이·용례
    for r in read_xls(paths):
        if r["구분"] != "단어":
            continue
        e = ent.setdefault((r["표제어"], r["동형어 번호"]), dict(
            pos=r["품사"].replace(" ", ""), origin=r["원어"], defs=[], ex=[]))
        e["defs"].append(r["뜻풀이"])
        e["ex"].append(r["용례"])
    by = collections.defaultdict(list)
    for (w, _), e in ent.items():
        by[(w, e["pos"])].append(e)

    cand = {}
    for pos in ("명사", "동사", "형용사", "부사"):
        for rid in target_pool(rows, max_grade=4, pos=pos):
            w = rows[rid]["word"]
            if (w, pos) not in cand or rows[rid]["grade"] < rows[cand[(w, pos)]]["grade"]:
                cand[(w, pos)] = rid

    def match(r):
        es = by.get((r["word"], r["pos"]), [])
        if len(es) <= 1:
            return es[0] if es else None
        o = [e for e in es if r["origin"] and e["origin"]
             and (e["origin"] in r["origin"] or r["origin"] in e["origin"])]
        if len(o) == 1:
            return o[0]
        b = bigrams(r["meaning"])
        return max(o or es, key=lambda e: len(b & bigrams(" ".join(e["defs"])))
                   / (len(b | bigrams(" ".join(e["defs"]))) + 1))

    n = miss = 0
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wr.writerow(["row_id", "word", "example"])
        for rid in sorted(cand.values()):
            e = match(rows[rid])
            t = mask(ex_text(e["ex"]), rows[rid]["word"], rows[rid]["pos"]) if e else ""
            if not t:
                miss += 1
                continue
            wr.writerow([rid, rows[rid]["word"], t.replace("\t", " ").replace("\n", " ")])
            n += 1
    print(f"→ {OUT.name}: 후보 {len(cand):,} 중 용례 {n:,} (없음 {miss:,})", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
