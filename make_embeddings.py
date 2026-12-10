"""Gemini 임베딩 생성 — 로컬 실행용 단일 스크립트.

준비
  pip install -r requirements.txt
  # macOS/Linux:   export GEMINI_API_KEY=발급받은키
  # Windows(PowerShell):  $env:GEMINI_API_KEY="발급받은키"

사용
  python make_embeddings.py --test          # 키·모델 확인 (단어 6개, 비용 ≈ 0)
  python make_embeddings.py                 # 게임에 필요한 임베딩 생성 (word + defall)
  python make_embeddings.py --variants word def defonly defall   # 평가용 전체
  python make_embeddings.py --model gemini-embedding-001 --variants word
  python make_embeddings.py --mode sync     # Batch 대신 즉시 호출 (기본 요금, 빠름)

결과
  cache/{model}/{variant}.npy         float32 (단위 수 × 3072)
  cache/{model}/{variant}.units.json  각 행의 입력 텍스트·표면형 (행 순서 = .npy 순서)

동작
  - gemini-embedding-2: task 접두어 "task: sentence similarity | query: " 를 붙인다.
    입력을 하나씩 Content/요청으로 분리해야 한다 (리스트를 통째로 넘기면 임베딩 1개로 합쳐짐).
  - Batch 모드: 요금 50%. Tier 1의 '모델당 동시 처리 토큰 50만' 한도에 맞게
    작업을 조각으로 나눠 순서대로 제출 → 완료 대기 → 수집한다.
  - 중간에 끊겨도 같은 명령을 다시 실행하면 끝난 조각은 건너뛰고 이어서 진행한다.
  - 이미 만든 임베딩이 있으면 입력 텍스트가 같은 것은 재사용하고 새 텍스트만 호출한다
    (예: merge_krdict.py 로 단어를 추가한 뒤 다시 실행하면 추가분만 임베딩).
  - 비용(word + defall, Batch): 약 400만 토큰 ≈ $0.3 미만. 소요: 보통 40~60분.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import CACHE, VARIANTS, build_units, load_rows, model_text, save_json

DONE_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def est_tokens(text):
    # 한국어 1음절 ≈ 1토큰 이하 + 접두어 약 8토큰 (실측보다 넉넉하게 잡은 값)
    return len(text) + 8


def plan_parts(texts, max_tokens):
    parts, start, acc = [], 0, 0
    for i, t in enumerate(texts):
        k = est_tokens(t)
        if acc + k > max_tokens and i > start:
            parts.append((start, i))
            start, acc = i, 0
        acc += k
    parts.append((start, len(texts)))
    return parts


def state_name(job):
    return getattr(job.state, "name", None) or str(job.state)


# ------------------------------------------------------------------ 즉시 호출

def embed_sync(client, types, model, texts, dim):
    if model.startswith("gemini-embedding-2"):
        contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]
        cfg = types.EmbedContentConfig(output_dimensionality=dim) if dim else None
    else:
        contents = list(texts)
        cfg = types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY", output_dimensionality=dim)
    r = client.models.embed_content(model=model, contents=contents, config=cfg)
    if len(r.embeddings) != len(texts):
        raise RuntimeError(f"임베딩 개수 불일치 {len(r.embeddings)} != {len(texts)}")
    return np.asarray([e.values for e in r.embeddings], dtype=np.float32)


def run_sync(client, types, a, texts, work):
    chunk = 100
    n = (len(texts) + chunk - 1) // chunk
    for ci in range(n):
        shard = work / f"sync_{ci:05d}.npy"
        if shard.exists():
            continue
        part = texts[ci * chunk:(ci + 1) * chunk]
        for attempt in range(10):
            try:
                np.save(shard, embed_sync(client, types, a.model, part, a.dim))
                break
            except Exception as e:  # 429/5xx → 지수 백오프
                wait = min(2 ** attempt * 2, 120)
                log(f"  [{ci + 1}/{n}] {type(e).__name__}: {str(e)[:120]} → {wait}s 후 재시도")
                time.sleep(wait)
        else:
            sys.exit("재시도 한도 초과. 다시 실행하면 이어서 진행합니다.")
        if (ci + 1) % 20 == 0 or ci + 1 == n:
            log(f"  {ci + 1}/{n} 요청 완료")
    return np.concatenate([np.load(work / f"sync_{ci:05d}.npy") for ci in range(n)])


# ------------------------------------------------------------------ Batch

def write_jsonl(path, model, texts, start, end, dim):
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(start, end):
            req = {"content": {"parts": [{"text": texts[i]}]}}
            if model == "gemini-embedding-001":
                req["task_type"] = "SEMANTIC_SIMILARITY"
            if dim:
                req["output_dimensionality"] = dim
            fh.write(json.dumps({"key": str(i), "request": req}, ensure_ascii=False) + "\n")


def read_results(raw, start, n, err_path):
    vecs, errors = [None] * n, []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        i = int(obj["key"]) - start
        resp = obj.get("response") or {}
        emb = resp.get("embedding") or (resp.get("embeddings") or [None])[0]
        if not emb or "values" not in emb:
            errors.append(obj)
            continue
        vecs[i] = emb["values"]
    missing = [i + start for i, v in enumerate(vecs) if v is None]
    if missing:
        err_path.write_text(json.dumps(errors[:50], ensure_ascii=False, indent=1), encoding="utf-8")
        raise RuntimeError(f"{len(missing)}건 누락 (예: {missing[:5]}) — {err_path}")
    return np.asarray(vecs, dtype=np.float32)


def run_batch(client, types, a, texts, work):
    parts = plan_parts(texts, a.max_tokens)
    log(f"  Batch {len(parts)}조각 (조각당 추정 ≤ {a.max_tokens:,} 토큰)")
    for p, (start, end) in enumerate(parts):
        npy, meta_path = work / f"part_{p:02d}.npy", work / f"part_{p:02d}.json"
        if npy.exists():
            continue
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (meta["start"], meta["end"]) != (start, end):
                meta_path.unlink()  # 조각 계획이 바뀜 → 새로 제출
        if not meta_path.exists():
            req = work / f"part_{p:02d}.jsonl"
            write_jsonl(req, a.model, texts, start, end, a.dim)
            while True:
                try:
                    up = client.files.upload(file=str(req), config=types.UploadFileConfig(
                        display_name=f"{a.model}-{req.stem}", mime_type="jsonl"))
                    job = client.batches.create_embeddings(
                        model=a.model, src={"file_name": up.name},
                        config={"display_name": f"embed-{a.model}-{work.name}-{p}"})
                    break
                except Exception as e:
                    # 다른 작업이 동시 처리 한도를 쓰고 있으면 잠시 대기
                    log(f"  [{p + 1}/{len(parts)}] 제출 대기: {str(e)[:150]}")
                    time.sleep(90)
            save_json({"job": job.name, "start": start, "end": end}, meta_path)
            log(f"  [{p + 1}/{len(parts)}] 제출 {job.name} ({start}~{end})")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        while True:
            job = client.batches.get(name=meta["job"])
            st = state_name(job)
            if st in DONE_STATES:
                break
            time.sleep(30)
        if st != "JOB_STATE_SUCCEEDED":
            meta_path.unlink()
            sys.exit(f"[{p + 1}] {st}: {job.error} — 다시 실행하면 이 조각을 재제출합니다")
        raw = client.files.download(file=job.dest.file_name)
        X = read_results(raw, start, end - start, work / f"part_{p:02d}.errors.json")
        np.save(npy, X)
        log(f"  [{p + 1}/{len(parts)}] 완료 {X.shape}")
    return np.concatenate([np.load(work / f"part_{p:02d}.npy") for p in range(len(parts))])


# ------------------------------------------------------------------ main

def self_test(client, types, model):
    words = ["사과", "배", "과일", "자동차", "가구", "가구점"]
    X = embed_sync(client, types, model, [model_text(model, w) for w in words], None)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    S = X @ X.T
    log(f"OK: {model} → {X.shape[0]}개 × {X.shape[1]}차원")
    log("      " + " ".join(f"{w:>5s}" for w in words))
    for i, w in enumerate(words):
        log(f"{w:>5s} " + " ".join(f"{v:5.2f}" for v in S[i]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemini-embedding-2")
    ap.add_argument("--variants", nargs="+", default=["word", "defall"],
                    choices=list(VARIANTS),
                    help="word=단어만, def=단어+원어+뜻풀이, defonly=뜻풀이만 (게임: word+defonly)")
    ap.add_argument("--mode", choices=["batch", "sync"], default="batch")
    ap.add_argument("--dim", type=int, default=None, help="출력 차원 (기본 3072)")
    ap.add_argument("--max-tokens", type=int, default=400_000,
                    help="Batch 조각당 최대 추정 토큰 (Tier 1 동시 한도 50만보다 작게)")
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N개만 (동작 확인용)")
    ap.add_argument("--cache", default=str(CACHE), help="결과 폴더 (기본 ./cache)")
    ap.add_argument("--test", action="store_true", help="단어 6개로 키·모델만 확인")
    a = ap.parse_args()

    from google import genai
    from google.genai import types
    client = genai.Client()  # GEMINI_API_KEY 환경변수 사용

    if a.test:
        self_test(client, types, a.model)
        return

    rows = load_rows()
    out_dir = Path(a.cache) / a.model
    for variant in a.variants:
        out = out_dir / f"{variant}.npy"
        _, units = build_units(rows, variant)
        if a.limit:
            units = units[: a.limit]
            out = out_dir / f"{variant}.limit{a.limit}.npy"
        # 이미 만든 임베딩은 입력 텍스트가 같으면 재사용하고, 새로 생긴 텍스트만 호출한다
        known = {}
        if out.exists():
            old_units = json.loads(out.with_suffix(".units.json").read_text(encoding="utf-8"))
            old_X = np.load(out, mmap_mode="r")
            known = {u["text"]: i for i, u in enumerate(old_units)}
        todo = list(dict.fromkeys(u["text"] for u in units if u["text"] not in known))
        if not todo:
            log(f"[{variant}] 최신 상태: {out} ({len(units):,}개 모두 있음)")
            continue
        texts = [model_text(a.model, t) for t in todo]
        tag = f"{a.mode}{'.limit' + str(a.limit) if a.limit else ''}"
        if known:
            tag += f".add{len(todo)}"
        work = out_dir / f"{variant}.{tag}.work"
        work.mkdir(parents=True, exist_ok=True)
        log(f"[{variant}] 새로 {len(texts):,}개 (재사용 {len(units) - len(todo):,}개), "
            f"추정 {sum(map(est_tokens, texts)):,} 토큰, 예: {texts[0]!r}")
        t0 = time.time()
        Y = (run_batch if a.mode == "batch" else run_sync)(client, types, a, texts, work)
        assert len(Y) == len(texts)
        new_idx = {t: i for i, t in enumerate(todo)}
        X = np.empty((len(units), Y.shape[1]), dtype=np.float32)
        for i, u in enumerate(units):
            t = u["text"]
            X[i] = old_X[known[t]] if t in known else Y[new_idx[t]]
        np.save(out.with_suffix(".tmp.npy"), X)
        out.with_suffix(".tmp.npy").replace(out)
        save_json(units, out.with_suffix(".units.json"))
        log(f"[{variant}] 저장 {out} {X.shape} ({(time.time() - t0) / 60:.1f}분)")
        log(f"  작업 폴더 {work} 는 지워도 됩니다.")


if __name__ == "__main__":
    main()
