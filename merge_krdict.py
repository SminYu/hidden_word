"""한국어기초사전(krdict) 내려받기 파일에서 기존 어휘에 없는 단어를 뽑아 vocab_krdict.tsv 로 저장한다.

  pip install xlrd
  python merge_krdict.py 1_30000_*.xls 2_30000_*.xls 3_16833_*.xls

한국어기초사전 → 사전 내려받기 → 엑셀(xls). 파일 하나가 뜻 하나(행)이다.

규칙
  - 구분이 '단어'인 행만 (부표제어=속담·관용구, 구=띄어 쓴 말, 문법‧표현 제외)
  - 표제어가 한글로만 된 것 (가깝-, -가 같은 어간·접사 표기 제외)
  - 품사 조사·어미·접사 제외
  - 기존 국어 기초 어휘(vocab.xlsx)에 이미 있는 표기는 기존 것을 따른다 → 그 표기의 krdict 항목은 모두 버림
  - 같은 표제어·동형어 번호의 뜻들은 「1」「2」… 로 이어 한 행으로 (vocab.xlsx 의 '의미' 열과 같은 형식)

결과 vocab_krdict.tsv 는 common.load_rows() 가 vocab.xlsx 뒤에 이어 읽는다.
이 단어들은 추측어로만 쓰이고 정답 후보(1~3등급)에는 들어가지 않는다.
"""
import collections
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "vocab_krdict.tsv"
COLS = ["word", "hom", "pos", "wtype", "origin", "level", "category", "meaning"]


def read_xls(paths):
    import xlrd
    for p in paths:
        sh = xlrd.open_workbook(p, on_demand=True).sheet_by_index(0)
        hdr = sh.row_values(0)
        ix = {c: hdr.index(c) for c in ("표제어", "동형어 번호", "구분", "품사", "고유어 여부", "원어",
                                        "어휘 등급", "의미 범주", "뜻풀이")}
        for i in range(1, sh.nrows):
            r = sh.row_values(i)
            yield {c: str(r[j]).strip() for c, j in ix.items()}
        print(f"{Path(p).name}: {sh.nrows - 1:,}행", file=sys.stderr)


def main(paths):
    sys.path.insert(0, str(ROOT))
    from common import XLSX, load_rows
    old = {r["word"] for r in load_rows(XLSX, with_krdict=False)}

    entries = collections.OrderedDict()   # (표제어, 동형어 번호) → 정보 + 뜻 목록
    skip = collections.Counter()
    for r in read_xls(paths):
        w = r["표제어"]
        if r["구분"] != "단어":
            skip[f"구분={r['구분']}"] += 1
        elif not re.fullmatch(r"[가-힣]+", w):
            skip["한글 외 문자"] += 1
        elif r["품사"] in ("조사", "어미", "접사"):
            skip[f"품사={r['품사']}"] += 1
        elif w in old:
            skip["기존 어휘와 중복"] += 1
        elif not r["뜻풀이"]:
            skip["뜻풀이 없음"] += 1
        else:
            k = (w, r["동형어 번호"])
            e = entries.setdefault(k, dict(
                word=w, hom=r["동형어 번호"], pos=r["품사"].replace(" ", ""), wtype=r["고유어 여부"],
                origin=r["원어"], level=r["어휘 등급"], category=r["의미 범주"], senses=[]))
            if r["뜻풀이"] not in e["senses"]:
                e["senses"].append(r["뜻풀이"])

    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wr.writerow(COLS)
        for e in entries.values():
            s = e.pop("senses")
            e["meaning"] = s[0] if len(s) == 1 else "\n".join(f"「{i}」{d}" for i, d in enumerate(s, 1))
            wr.writerow([e[c].replace("\t", " ") for c in COLS])

    n_sense = sum(1 for _ in entries)
    print(f"제외: {dict(skip)}", file=sys.stderr)
    print(f"→ {OUT.name}: 표제어 {n_sense:,}개 (표기 {len({k[0] for k in entries}):,}개)", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
