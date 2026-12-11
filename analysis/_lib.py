"""analysis/ 스크립트 공용: 저장소 경로, 의미 공간, 공기 통계, 기초사전 xls 읽기.

게임 점수는 build_puzzles.py 와 같은 함수(build_space · answer_space · cooc_space)로 계산한다.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import CACHE, build_units, families, load_rows  # noqa: E402
import build_puzzles as bp  # noqa: E402


class Space:
    """단어 공간: 표면형 목록, 어근 묶음, 추측어 벡터 U, 정답 쪽 벡터.

    answer_weights: 정답 쪽 (단어, 뜻풀이, 가린 예문) 가중치 — 게임 기본값 0.4, 0.4, 0.2
    alpha: 추측어 쪽 단어 가중치 (나머지는 뜻풀이) — 게임 기본값 0.5
    """

    def __init__(self, answer_weights=(0.4, 0.4, 0.2), alpha=0.5):
        self.rows = load_rows()
        self.surfaces, _ = build_units(self.rows, "word")
        self.s_idx = {w: i for i, w in enumerate(self.surfaces)}
        self.fam = families(self.surfaces)
        self.U, self.order, self.starts = bp.build_space(self.rows, self.surfaces, alpha, "defall")
        self.avec = bp.answer_space(self.rows, self.surfaces, *answer_weights)
        self.by_word = collections.defaultdict(list)
        for r in self.rows:
            self.by_word[r["word"]].append(r["id"])

    def row(self, word, pos=None):
        """정답으로 쓸 행: (품사가 맞는 것 중) 등급이 가장 낮은 행 — build_puzzles 의 후보 선택과 같다."""
        rids = [i for i in self.by_word.get(word, []) if pos is None or self.rows[i]["pos"] == pos]
        if not rids:
            sys.exit(f"어휘에 없음: {word}" + (f" ({pos})" if pos else ""))
        return min(rids, key=lambda i: (self.rows[i]["grade"] or 99, i))

    def group(self, word):
        """정답 + 어근 묶음(간파 → 간파하다) 표면형 번호."""
        return [self.s_idx[x] for x in [word, *sorted(self.fam.get(word, ()))]]

    def semantic(self, rid):
        """의미적 유사도: 정답 행 rid 와 모든 표면형 (표면형의 뜻들 중 최댓값)."""
        A = bp.l2n(np.stack([self.avec(rid)]))
        return bp.surface_cos(self.U, self.order, self.starts, [rid], A)[0].astype(np.float64)


def load_cooc(sources=("krdict", "fineweb"), cdir=None, override=None):
    """make_cooc.py 결과를 합친다 → (C 희소 행렬, df 단어별 문장 수, N 총 문장 수, {이름: 문장 수}).

    override: {이름: 파일 경로 앞부분} — 예: {"fineweb": "/tmp/old/fineweb"} 로 다른 표본과 비교.
    """
    import scipy.sparse as sp
    cdir = Path(cdir or CACHE / "cooc")
    C = df = None
    N, info = 0, {}
    for name in sources:
        base = Path((override or {}).get(name, cdir / name))
        M = sp.load_npz(f"{base}.npz")
        d = np.load(f"{base}_df.npy").astype(np.float64)
        n = json.loads(Path(f"{base}.json").read_text(encoding="utf-8"))["sentences"]
        C, df, N = (M, d, n) if C is None else (C + M, df + d, N + n)
        info[name] = n
    return C.tocsr(), df, N, info


def raw_assoc(cooc, ids, k=3.0):
    """정규화 전 공기 점수 = max(NPMI, 0) · c/(c+k). ids 의 문장을 합쳐 센다(어근 묶음).

    반환: (점수, 함께 나온 문장 수 c, 정답 쪽 등장 문장 수)
    """
    C, df, N, _ = cooc
    V = C.shape[0]
    row = sum(C.getrow(i) for i in ids).tocsr()
    da = float(sum(df[i] for i in ids))
    score, cnt = np.zeros(V), np.zeros(V)
    j, c = row.indices, row.data.astype(np.float64)
    if da and len(j):
        pab = c / N
        npmi = np.log(pab / ((da / N) * (df[j] / N))) / -np.log(pab)
        score[j] = np.maximum(npmi, 0) * c / (c + k)
        cnt[j] = c
    return score, cnt, da


def combine(sem, A, mode="gap", lam=0.5, norm=0.48):
    """의미 점수와 공기 점수 결합식 (평가용으로 여러 방식).

    gap  : 의미 + λ·공기′·(1 − 의미)   ← 게임에서 쓰는 식 (공기′ = min(공기/norm, 1))
    addn : 의미 + λ·공기′
    add  : (의미 + λ·공기) / (1 + λ)    ← 정규화 없는 가중 평균 (점수가 크게 내려감)
    """
    if mode == "base" or lam == 0:
        return sem.copy()
    if mode == "add":
        return (sem + lam * A) / (1 + lam)
    An = np.minimum(A / norm, 1.0)
    if mode == "addn":
        return sem + lam * An
    if mode == "gap":
        return sem + lam * An * (1 - sem)
    raise ValueError(mode)


def read_krdict(paths, cols=("표제어", "동형어 번호", "구분", "품사", "원어", "뜻풀이", "용례", "관련어", "의미 범주")):
    """한국어기초사전 xls(전체 내려받기) 행 → dict. pip install xlrd"""
    import xlrd
    for p in sorted(paths, key=lambda p: Path(p).name):
        sh = xlrd.open_workbook(p, on_demand=True).sheet_by_index(0)
        hdr = sh.row_values(0)
        ix = {c: hdr.index(c) for c in cols}
        for i in range(1, sh.nrows):
            r = sh.row_values(i)
            yield {c: str(r[j]).strip() for c, j in ix.items()}
