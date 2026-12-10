# 히든 워드

오늘의 비밀 단어를 **뜻이 얼마나 가까운지**만 보고 맞히는 한국어 단어 추측 게임입니다.
Semantle·꼬맨틀과 같은 방식이지만, Word2Vec/FastText 대신 **Gemini Embedding 2**로 유사도를 계산합니다.

[이 곳](https://sminyu.github.io/hidden_word/)에서 실행할 수 있습니다.

## 로컬 실행

Python이 설치되어 있다면 프로젝트 폴더에서 다음 명령을 실행하세요.

```powershell
python -m http.server 8000 --directory site
```

브라우저에서 `http://localhost:8000`을 열면 됩니다. 별도 패키지 설치, API 키, 빌드 과정은 필요하지 않습니다.

## GitHub Pages 배포

1. 이 폴더를 GitHub 저장소로 올립니다 (`cache/`는 `.gitignore`로 제외됨).
2. 저장소 **Settings → Pages → Build and deployment → Source**를 **GitHub Actions**로 바꿉니다.
3. `main`에 push하면 `.github/workflows/pages.yml`이 `site/` 폴더만 배포합니다.

## 게임 방식

- 하루 한 문제, 한국 시간 자정에 바뀝니다 (1번 = `site/data/config.json`의 `start` 날짜).
- 단어를 입력하면 정답과의 유사도(코사인 × 100)를 보여 줍니다.
- 정답과 가까운 1,000개 안에 들면 순위와 막대가 표시됩니다 (막대는 로그 척도: 1위 빨강 → 1,000위 파랑).
- 힌트: 지금까지 가장 가까운 순위의 절반 순위 단어를 알려 줍니다 (1,000위 안이 없으면 500위).
- 정답의 파생어(정답 ‘협동’ ↔ ‘협동하다’)는 순위에서 빼고 🔥로 표시합니다.
- 정답을 맞히거나 포기한 뒤에도 단어를 넣어 나머지 순위를 확인할 수 있습니다 (기록·공유에는 미포함).
- 오늘 문제를 맞히면 **무한 모드**(`?mode=inf`)가 열립니다. 미리 계산한 1,000문제 중 안 푼 문제가 무작위로 이어집니다.
- 지난 문제는 `?n=번호`로 다시 풀 수 있고, 진행 상황·통계는 브라우저(localStorage)에 저장됩니다.

## 단어와 유사도

| 항목 | 내용 |
| --- | --- |
| 어휘 | 국립국어원 국어 기초 어휘 4만 개 (`vocab.xlsx`, 37,720개 표기) + 한국어기초사전 추가분 (`vocab_krdict.tsv`, 13,660개 표기) → 입력 가능 표제어 51,380개 |
| 한국어기초사전 병합 | 구분 '단어'·순한글 표제어만 (부표제어·구·문법 표현·어간/접사 표기·조사 제외). 기초 어휘에 이미 있는 표기는 기초 어휘를 따름. 추가분은 추측어로만 쓰이고 정답 후보에서는 빠짐 |
| 정답 품사 | 명사 70% · 동사 15% · 형용사 10% · 부사 5% (20일 묶음마다 14·3·2·1개를 섞어 배치) |
| 정답 등급 | 1~3등급 85% · 4등급 15% (20일 묶음마다 17·3개를 섞어 배치) |
| 정답 후보 | 1~4등급 · 일반어 · 2글자 이상 · 뜻풀이가 ‘준말’ 같은 참조뿐인 말 제외 → 10위 유사도가 명사 하위 20% 기준선 미만이면 제외 (이웃이 빈약해 단서가 부족한 단어) |
| 합성어 제외 | 두 기초 어휘로 쪼개지고 단어와 두 부분의 유사도가 모두 0.40 이상인 단순 결합어 (국어사전, 김치찌개, 공놀이하다 등 775개). 주사위(주+사위)처럼 우연히 쪼개지는 말은 남음 |
| 품사별 조건 | 명사: 파생형(~하다·~스럽다 등) 제외 / 동사·형용사: ~하다 허용, 피동·사동(~되다·~시키다) 제외 / 부사: 의성어·의태어 제외 / 명사 외: 다른 품사로도 쓰이는 말(요리·멀다) 제외 |
| 임베딩 | `gemini-embedding-2`, 3072차원, 접두어 `task: sentence similarity \| query: ` |
| 구성 | 단어 임베딩(W)과 뜻풀이 임베딩(D, 그 뜻의 모든 풀이 「1」「2」…를 이어 붙임)을 각각 평균 빼기·정규화 후 `0.5·W + 0.5·D` |
| 정답 쪽 예문 | 정답 벡터만 `0.4·W + 0.4·D + 0.2·E`. E = 한국어기초사전 용례 임베딩(정답 단어는 ○로 가림, `vocab_examples.tsv`, 정답 후보 15,490개). 추측어 쪽은 그대로 `0.5·W + 0.5·D` |
| 동형어 | 뜻(행)마다 벡터를 두고, 입력 단어 점수는 그 단어의 뜻들 중 최댓값 |

조합 선택 근거(동의어·상호참조·전문 분야 순도·글자 겹침 비율 평가)는 `postprocess.py`로 재현할 수 있습니다.
`word0.5+defall/center`는 단어만 쓸 때보다 의미 정확도가 높고(참조 쌍 순위 중앙값 27위 → 4위, 동의어 10위 안 81% → 94%),
철자만 같은 이웃(‘민족’ → 민족성·민족사…)이 줄어듭니다(글자 겹침 0.55 → 0.48).
첫 번째 뜻만 쓰던 이전 구성(`0.4·단어 + 0.6·첫 뜻`)보다 다의어의 여러 뜻이 고르게 반영됩니다
(‘희곡’: 소설 261위 → 112위, 문학 83위 → 48위, 작품 286위 → 49위).
정답 쪽에 가린 예문을 0.2 섞으면 같은 의미 범주 이웃이 늘고(0.399 → 0.408) 글자 겹침이 줄며(0.632 → 0.619),
동의어 적중은 거의 같습니다(0.901 → 0.895). 예문을 가리지 않으면 글자 겹침이 오히려 늘고, 0.3을 넘기면 상위 유사도가 떨어집니다.

## 퍼즐 다시 만들기

`site/data/`는 아래 과정으로 만들어집니다. 임베딩 원본(`cache/`, 약 1GB)은 저장소에 넣지 않습니다.

```powershell
pip install -r requirements.txt
$env:GEMINI_API_KEY="발급받은키"            # macOS/Linux: export GEMINI_API_KEY=...
python make_embeddings.py --test           # 키·모델 확인 (단어 6개)
python merge_krdict.py 1_*.xls 2_*.xls 3_*.xls   # (선택) 한국어기초사전 추가분 → vocab_krdict.tsv (pip install xlrd)
python make_embeddings.py                  # word + defall 임베딩, Batch API (약 40~60분, $0.4 미만)
python make_examples.py 1_*.xls 2_*.xls 3_*.xls  # 정답 후보 용례 → vocab_examples.tsv (저장소에 있음)
python make_embeddings.py --variants example     # 용례 임베딩 (약 2.7M 토큰, 약 25분)
python build_puzzles.py --count 365 --start 2026-12-10
```

- `make_embeddings.py`는 끊겨도 다시 실행하면 끝난 조각부터 이어서 합니다.
  Batch 작업은 Tier 1의 모델당 동시 처리 토큰 한도(50만)에 맞춰 조각으로 나눠 순서대로 제출합니다.
  `--mode sync`로 Batch 없이 바로 호출할 수도 있습니다 (요금 2배, 더 빠름).
- 단어만 추가했을 때는 `make_embeddings.py`가 새 단어만 임베딩하고,
  `python build_puzzles.py --keep-answers`로 기존 정답·날짜는 그대로 두고 점수만 다시 계산합니다.
- `build_puzzles.py`는 같은 `--seed`면 순서가 같으므로, `--count`만 늘리면 기존 문제는 그대로 두고 뒤에 이어 붙입니다.
- 평가용 임베딩까지 만들려면 `python make_embeddings.py --variants word def defonly defall` 후 `python postprocess.py`.

## 파일 구성

| 경로 | 역할 |
| --- | --- |
| `site/` | 배포되는 게임 (HTML/CSS/JS, 빌드 없음) |
| `site/data/words.json` | 입력 가능한 표제어 목록 |
| `site/data/config.json` | 시작 날짜·퍼즐 수 |
| `site/data/p/NNNN.bin` | 매일 문제 하나 (정답 정보 + 단어별 점수 int16, 약 100KB) |
| `site/data/inf/NNNN.bin` | 무한 모드 문제 1,000개 (매일 문제·어근 묶음과 겹치지 않는 정답, 합계 약 100MB) |
| `merge_krdict.py` | 한국어기초사전 엑셀에서 추가 단어 추출 → `vocab_krdict.tsv` |
| `make_examples.py` | 한국어기초사전 엑셀에서 정답 후보 용례 추출(정답 단어 가림) → `vocab_examples.tsv` |
| `make_embeddings.py` | Gemini 임베딩 생성 |
| `build_puzzles.py` | 퍼즐 데이터 생성 |
| `postprocess.py` | 후처리 조합 평가 |
| `common.py` | 어휘 로딩·입력 텍스트·평가셋·파생어 묶음 |

## 한계

서버 없이 정적 파일로 동작하므로 정답은 퍼즐 파일 안에 있습니다. 파일을 그대로 열어서는 보이지 않게 XOR 난독화했지만,
`app.js`를 분석하면 풀 수 있습니다. 앞으로 나올 문제 파일도 미리 올라가 있습니다.
