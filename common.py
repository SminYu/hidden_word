"""어휘 로딩, 임베딩 입력 텍스트 생성, 평가셋 추출 (공용 모듈)."""
import collections
import csv
import json
import re
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent
XLSX = ROOT / "vocab.xlsx"
CACHE = ROOT / "cache"

# gemini-embedding-2 대칭(symmetric) 유사도용 접두어 — 공식 문서 'Semantic similarity'
G2_PREFIX = "task: sentence similarity | query: "

VARIANTS = ("word", "def", "defonly", "defall", "example")
# word    : 표제어만            → 단위 = 표면형(중복 제거, 37,720)
# def     : 표제어(원어): 뜻풀이 → 단위 = 행(의미, 40,000)
# defonly : 첫 번째 뜻풀이만(표제어 없음) → 단위 = 행. 글자 모양 누수 0, 순수 의미
# defall  : 모든 뜻풀이를 이어 붙임(표제어 없음) → 단위 = 행. 다의어의 여러 뜻을 함께 반영


KRDICT = ROOT / "vocab_krdict.tsv"   # merge_krdict.py 결과 (한국어기초사전에서 추가한 단어)
EXAMPLES = ROOT / "vocab_examples.tsv"   # make_examples.py 결과 (정답 후보의 용례)
KRDICT_GRADE = 9                     # 기초 어휘 등급(1~5) 밖 → 정답 후보가 되지 않는다


def load_rows(path=XLSX, with_krdict=True):
    """vocab.xlsx(국어 기초 어휘 4만 개) 행 + vocab_krdict.tsv(한국어기초사전 추가분) 행.

    추가분은 vocab.xlsx 뒤에 붙으므로 기존 단어의 순서(words.json 인덱스)는 바뀌지 않는다.
    """
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb.worksheets[-1]  # '전체(1~5등급)' 시트
    rows = []
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0 or not r[1]:
            continue
        grade, word, hom, pos, wtype, origin, meaning, field = r[:8]
        rows.append(dict(
            id=len(rows), grade=int(str(grade).strip()[0]), word=str(word).strip(),
            hom=hom, pos=(pos or "").replace(" ", ""), wtype=wtype or "",
            origin=origin or "", meaning=meaning or "", field=field or "", src="basic",
        ))
    if with_krdict and KRDICT.exists():
        import csv
        with open(KRDICT, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                rows.append(dict(
                    id=len(rows), grade=KRDICT_GRADE, word=r["word"], hom=r["hom"], pos=r["pos"],
                    wtype=r["wtype"], origin=r["origin"], meaning=r["meaning"], field="",
                    src="krdict", level=r["level"],
                ))
    return rows


_MARK = re.compile(r"^(\[[^\]]*\]|「[^」]*」)+")
_HOMNUM = re.compile(r"(?<=[가-힣])\d{2}")
_INNER = re.compile(r"(\[[^\]]*\]|「[^」]*」)")


def first_def(meaning):
    line = meaning.split("\n")[0].strip()
    line = _MARK.sub("", line)
    line = _HOMNUM.sub("", line)          # ‘남편01’ → ‘남편’
    line = _INNER.sub("", line)           # ‘가라앉다[1]「1」’ → ‘가라앉다’
    return line.strip()


def _clean(line):
    line = _MARK.sub("", line.strip())
    line = _HOMNUM.sub("", line)
    line = _INNER.sub("", line)
    return line.strip()


def all_defs(meaning):
    """모든 뜻풀이(「1」「2」… [Ⅰ][Ⅱ]…)를 표시 기호 없이 한 줄로 잇는다. 같은 문장은 한 번만."""
    seen = []
    for line in meaning.split("\n"):
        d = _clean(line)
        if d and d not in seen:
            seen.append(d)
    return " ".join(d if d.endswith((".", "?", "!")) else d + "." for d in seen)


def build_units(rows, variant):
    """임베딩 단위 목록과 단위→표면형 매핑을 만든다.

    returns: surfaces(list[str]), units(list[dict(text, surface_idx, row_id)])
    """
    surfaces = list(dict.fromkeys(r["word"] for r in rows))
    s_idx = {w: i for i, w in enumerate(surfaces)}
    units = []
    if variant == "word":
        for w in surfaces:
            units.append(dict(text=w, surface_idx=s_idx[w], row_id=None))
    elif variant == "example":   # 정답 후보 행의 용례만 (make_examples.py → vocab_examples.tsv)
        with open(EXAMPLES, encoding="utf-8", newline="") as fh:
            for rid, word, text in list(csv.reader(fh, delimiter="\t"))[1:]:
                assert rows[int(rid)]["word"] == word, (rid, word)
                units.append(dict(text=text, surface_idx=s_idx[word], row_id=int(rid)))
    else:
        for r in rows:
            d = all_defs(r["meaning"]) if variant == "defall" else first_def(r["meaning"])
            if variant == "def":
                head = r["word"]
                if r["origin"] and r["origin"] != head:
                    head = f"{head}({r['origin']})"
                text = f"{head}: {d}"
            elif variant in ("defonly", "defall"):
                text = d
            else:
                raise ValueError(variant)
            units.append(dict(text=text, surface_idx=s_idx[r["word"]], row_id=r["id"]))
    return surfaces, units


def model_text(model, text):
    return G2_PREFIX + text if model.startswith("gemini-embedding-2") else text


# ---------------------------------------------------------------- 평가셋

_REF = re.compile(
    r"‘([가-힣]+)(?:\d{2})?(?:\[[^\]]*\])?(?:「[^」]*」)?’\s*(?:을|를|과|와|의|이|가)?\s*"
    r"(달리 이르는 말|준말|본말|높임말|낮춤말|같은 말|센말|여린말|큰말|작은말|사동사|피동사)?"
)
SYN_KINDS = {"달리 이르는 말", "준말", "본말", "높임말", "낮춤말", "같은 말", "센말", "여린말", "큰말", "작은말"}


def ref_pairs(rows):
    """뜻풀이 상호참조에서 (row_id, 상대 표면형, 종류) 추출.
    syn: 동의어 성격(준말·높임말 등)  rel: 그 밖의 참조(‘가위바위보’→‘가위’ 등)
    사동사/피동사는 형태적 관계라 제외."""
    words = {r["word"] for r in rows}
    syn, rel = set(), set()
    for r in rows:
        for m in _REF.finditer(r["meaning"]):
            w2, kind = m.group(1), m.group(2)
            if w2 == r["word"] or w2 not in words or kind in ("사동사", "피동사"):
                continue
            (syn if kind in SYN_KINDS else rel).add((r["id"], w2))
    return sorted(syn), sorted(rel)


def field_labels(rows, min_count=50):
    """행 단위 전문 분야 꼬리표(분야가 하나뿐인 행만). 50개 미만 분야는 제외."""
    lab = {}
    for r in rows:
        fs = {x for x in r["field"].split("/") if x.startswith("전문어")}
        if len(fs) == 1:
            lab[r["id"]] = fs.pop()
    cnt = collections.Counter(lab.values())
    return {k: v for k, v in lab.items() if cnt[v] >= min_count}


DERIV_SUFFIX = ("하다", "되다", "시키다", "당하다", "스럽다", "롭다", "히", "적")


def families(surfaces):
    """어근 ↔ 파생형 묶음. 정답의 파생형은 순위에서 제외/특수 처리한다."""
    sset = set(surfaces)
    fam = collections.defaultdict(set)
    for w in surfaces:
        for suf in DERIV_SUFFIX:
            if w.endswith(suf) and len(w) > len(suf) and w[: -len(suf)] in sset:
                base = w[: -len(suf)]
                fam[base].add(w)
                fam[w].add(base)
    # 같은 어근의 파생형끼리도 묶기 (가공하다 ↔ 가공되다)
    for base in list(fam):
        for a in list(fam[base]):
            fam[a] |= fam[base] - {a}
            fam[a].add(base)
            fam[a].discard(a)
    return fam


_REF_ONLY = re.compile(r"^‘[^’]+’(?:의|와|과|을|를)? ?(?:준말|본말|같은 말|센말|여린말|큰말|작은말|잘못|높임말|낮춤말)")
_ONOMATO = re.compile(r"(소리|모양)(을 나타내는 말)?\.?$|소리\. 또는 그 모양")


def ref_only(meaning):
    """뜻풀이가 전부 ‘다른 말’의 준말·본말·같은 말 같은 참조뿐인가 (요즘 → ‘요즈음’의 준말)."""
    return all(_REF_ONLY.match(_clean(line)) for line in meaning.split("\n") if _clean(line))


def onomatopoeia(word, meaning):
    """의성어·의태어 부사 (철썩, 반짝반짝, 떼굴떼굴). 이웃이 글자 모양 비슷한 흉내말로 채워진다."""
    h = len(word) // 2
    return bool(_ONOMATO.search(first_def(meaning))) or (len(word) % 2 == 0 and word[:h] == word[h:])


def target_pool(rows, max_grade=4, pos="명사"):
    """정답 후보 행 id: 1~4등급, 일반어, 해당 품사, 2글자 이상, 뜻풀이가 참조(준말 등)뿐이 아님.

    명사: 파생형(~하다/되다/시키다/당하다/스럽다/롭다로 끝남) 제외.
    동사·형용사: ~하다 형태는 허용(어근 명사는 🔥 파생형으로 처리됨).
                 어근 명사가 어휘에 있는 ~되다/시키다/당하다(공부되다 등 피동·사동)는 제외.
    동사·형용사·부사: 다른 품사로도 쓰이는 표면형(요리=부사/명사, 멀다=형용사/동사) 제외.
    부사: 의성어·의태어 제외.
    """
    surfaces = set(r["word"] for r in rows)
    pos_of = collections.defaultdict(set)
    for r in rows:
        pos_of[r["word"]].add(r["pos"])
    out = []
    for r in rows:
        w = r["word"]
        if not (r["grade"] <= max_grade and r["pos"] == pos and r["field"].startswith("일반어")
                and len(w) >= 2) or ref_only(r["meaning"]):
            continue
        if pos == "명사":
            if w.endswith(DERIV_SUFFIX[:6]):
                continue
        elif len(pos_of[w]) > 1:
            continue
        if pos in ("동사", "형용사") and any(
                w.endswith(x) and w[: -len(x)] in surfaces for x in ("되다", "시키다", "당하다")):
            continue
        if pos == "부사" and onomatopoeia(w, r["meaning"]):
            continue
        out.append(r["id"])
    return out


def compound_splits(word, pos, basic):
    """합성어 분해 후보: (어간, 앞, 뒤) 목록. 앞·뒤 모두 기초 어휘(basic)에 있는 표면형.

    명사: 3글자 이상 단어 = 앞(1글자+) + 뒤(2글자+)   — 국어사전 = 국어+사전
    동사·형용사: ~하다/되다/시키다/당하다/스럽다/롭다를 뗀 어근(3글자+)을 같은 방식으로 — 공놀이하다 = 공+놀이
    부사: 명사와 같은 방식 (이리저리 = 이리+저리)
    주사위(주+사위)처럼 우연히 쪼개지는 경우가 많으므로, 실제 판정은 build_puzzles 가
    단어와 두 부분의 의미 유사도로 한다.
    """
    stem = word
    if pos in ("동사", "형용사"):
        stem = next((word[: -len(s)] for s in DERIV_SUFFIX[:6] if word.endswith(s) and len(word) > len(s)), None)
        if stem is None:
            return []
    if len(stem) < 3:
        return []
    return [(stem, stem[:i], stem[i:]) for i in range(1, len(stem) - 1)
            if stem[:i] in basic and stem[i:] in basic]


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
