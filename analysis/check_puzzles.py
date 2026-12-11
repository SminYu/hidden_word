"""만든 퍼즐 파일 확인: 정답 상위 단어 보기, 다시 만든 뒤 정답이 그대로인지 비교.

  python analysis/check_puzzles.py --show 1 2 3            # site/data 의 매일 문제 1~3번 상위 15개
  python analysis/check_puzzles.py --show 5 --inf --top 30 # 무한 모드 5번
  python analysis/check_puzzles.py --compare /path/old_data # 예전 site/data 사본과 정답·점수 비교

파일 형식은 build_puzzles.encode 참고 (MAGIC + 메타 JSON + int16 점수, 키스트림 XOR).
점수: 정답 = 10000, 어근 묶음 = −32768, 나머지 = 유사도 × 10000.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from _lib import ROOT, bp


def read(d, sub, n):
    key = n + (bp.INF_KEY if sub == "inf" else 0)
    raw = (Path(d) / sub / f"{n:04d}.bin").read_bytes()
    b = (np.frombuffer(raw, np.uint8) ^ bp.keystream(key, len(raw))).tobytes()
    assert b[:4] == bp.MAGIC
    L = int.from_bytes(b[4:8], "little")
    return json.loads(b[8:8 + L]), np.frombuffer(b[8 + L:], "<i2").astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "site" / "data"))
    ap.add_argument("--show", type=int, nargs="*")
    ap.add_argument("--inf", action="store_true")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--compare")
    a = ap.parse_args()
    d = Path(a.data)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    words = json.loads((d / "words.json").read_text(encoding="utf-8"))
    print(f"설정: {cfg['config']} · 시작 {cfg['start']} · 매일 {cfg['count']} · 무한 {cfg['inf']['count']}")

    for n in a.show or []:
        m, s = read(d, "inf" if a.inf else "p", n)
        s = s.copy()
        s[s >= 10000] = s[s == -32768] = -99999
        top = np.argsort(-s)[: a.top]
        fam = ", ".join(words[i] for i, _ in m["fam"])
        print(f"\n#{n} {m['word']} ({m['pos']}, {m['grade']}등급){' · 묶음 ' + fam if fam else ''}")
        print(" ".join(f"{i + 1}.{words[t]} {s[t] / 100:.2f}" for i, t in enumerate(top)))

    if a.compare:
        o = Path(a.compare)
        diff, changed = [], []
        for sub, cnt in (("p", cfg["count"]), ("inf", cfg["inf"]["count"])):
            for n in range(1, cnt + 1):
                m1, s1 = read(o, sub, n)
                m2, s2 = read(d, sub, n)
                if (m1["word"], m1["pos"], m1["meaning"]) != (m2["word"], m2["pos"], m2["meaning"]):
                    diff.append(f"{sub}{n}: {m1['word']} → {m2['word']}")
                changed.append(np.mean(s1 != s2))
        print(f"\n정답이 바뀐 퍼즐 {len(diff)}개{': ' + ', '.join(diff[:20]) if diff else ''}")
        print(f"점수가 바뀐 단어 비율 평균 {np.mean(changed):.3f}")


if __name__ == "__main__":
    main()
