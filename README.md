# 히든 워드

오늘의 비밀 단어를 **문맥적·의미적 유사도**만 보고 맞히는 한국어 단어 추측 게임입니다.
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
| 공기(共起) | 함께 쓰이는 말을 끌어올림: 점수 = 의미 + 0.5·공기′·(1 − 의미). 공기′ = 정규화한 NPMI(0.48 이상 = 1), 정답은 어근 묶음(간파+간파하다)으로 셈. 말뭉치 = 한국어기초사전 용례 63만 문장 + FineWeb-2 한국어 무작위 표본 약 2%(row group 1,400개, 4,309만 문장; `make_cooc.py`). 공기가 0인 단어는 의미 점수 그대로 |
| 동형어 | 뜻(행)마다 벡터를 두고, 입력 단어 점수는 그 단어의 뜻들 중 최댓값 |

조합 선택 근거(동의어·상호참조·전문 분야 순도·글자 겹침 비율 평가)는 `postprocess.py`로 재현할 수 있습니다.
`word0.5+defall/center`는 단어만 쓸 때보다 의미 정확도가 높고(참조 쌍 순위 중앙값 27위 → 4위, 동의어 10위 안 81% → 94%),
철자만 같은 이웃(‘민족’ → 민족성·민족사…)이 줄어듭니다(글자 겹침 0.55 → 0.48).
첫 번째 뜻만 쓰던 이전 구성(`0.4·단어 + 0.6·첫 뜻`)보다 다의어의 여러 뜻이 고르게 반영됩니다
(‘희곡’: 소설 261위 → 112위, 문학 83위 → 48위, 작품 286위 → 49위).
정답 쪽에 가린 예문을 0.2 섞으면 같은 의미 범주 이웃이 늘고(0.399 → 0.408) 글자 겹침이 줄며(0.632 → 0.619),
동의어 적중은 거의 같습니다(0.901 → 0.895). 예문을 가리지 않으면 글자 겹침이 오히려 늘고, 0.3을 넘기면 상위 유사도가 떨어집니다.
공기를 섞으면 함께 쓰이는 단어 쌍(라면-끓이다, 과녁-화살 등 103쌍)의 순위 중앙값이 170위 → 20위로 오르고,
유의어 10위 안 비율은 89% → 88%로 거의 그대로이며, 표시 유사도 범위(1위 평균 80 안팎)도 유지됩니다.
'라면' → 스프 71위→8위, 끓이다 885위→18위 / '그나마' → 다행 709위→8위 / '희곡' → 소설 142위→11위.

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
python make_cooc.py krdict 1_*.xls 2_*.xls 3_*.xls   # 공기 통계: 기초사전 용례 (pip install kiwipiepy scipy)
python make_cooc.py fineweb --row-groups 1400    # 공기 통계: FineWeb-2 한국어 표본 (row group 1개 ≈ 문서 1,000개)
python build_puzzles.py --count 365 --start 2026-12-10
```

- `make_embeddings.py`는 끊겨도 다시 실행하면 끝난 조각부터 이어서 합니다.
  Batch 작업은 Tier 1의 모델당 동시 처리 토큰 한도(50만)에 맞춰 조각으로 나눠 순서대로 제출합니다.
  `--mode sync`로 Batch 없이 바로 호출할 수도 있습니다 (요금 2배, 더 빠름).
- 단어만 추가했을 때는 `make_embeddings.py`가 새 단어만 임베딩하고,
  `python build_puzzles.py --keep-answers`로 기존 정답·날짜는 그대로 두고 점수만 다시 계산합니다.
- `build_puzzles.py`는 같은 `--seed`면 순서가 같으므로, `--count`만 늘리면 기존 문제는 그대로 두고 뒤에 이어 붙입니다.
- 평가용 임베딩까지 만들려면 `python make_embeddings.py --variants word def defonly defall` 후 `python postprocess.py`.

## 분석·평가 스크립트 (`analysis/`)

임베딩(`cache/<모델>/`)과 공기 통계(`cache/cooc/`)가 있어야 합니다. 게임 점수는 `build_puzzles.py`와 같은 함수로 계산합니다.

```powershell
python analysis/similar.py 참기름 --top 50        # 최종 유사도 상위 N (의미 · 공기′ · 의미만 순위 함께)
python analysis/cooc_top.py 간파 --top 20         # 공기(함께 쓰이는 말) 상위 N, 함께 나온 문장 수
python analysis/cooc_norm.py                      # 공기 정규화 기준(--cooc-norm) 구하기
python analysis/eval_cooc.py                      # 공기 결합식 평가 (analysis/cooc_gold.txt 공기쌍 · 유의어 · 점수 분포)
python analysis/eval_examples.py --krdict 1_*.xls 2_*.xls 3_*.xls   # 정답 쪽 예문 가중치 평가
python analysis/compounds.py                      # 합성어 제외 목록 → excluded_compounds.txt
python analysis/check_puzzles.py --show 1 2 3     # 만든 퍼즐의 정답·상위 단어 확인 (--compare 예전사본 으로 정답 유지 확인)
python analysis/corpus_size.py krdict 1_*.xls 2_*.xls 3_*.xls       # 말뭉치 크기 (fineweb: 원문을 지우기 전)
```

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
| `make_cooc.py` | 공기 통계(기초사전 용례 · FineWeb-2 한국어 표본) → `cache/cooc/` |
| `make_embeddings.py` | Gemini 임베딩 생성 |
| `build_puzzles.py` | 퍼즐 데이터 생성 |
| `postprocess.py` | 후처리 조합 평가 |
| `analysis/` | 유사도·공기 조회, 결합식·예문 가중치 평가, 합성어 목록, 퍼즐 확인 |
| `common.py` | 어휘 로딩·입력 텍스트·평가셋·파생어 묶음 |

## 한계

서버 없이 정적 파일로 동작하므로 정답은 퍼즐 파일 안에 있습니다. 파일을 그대로 열어서는 보이지 않게 XOR 난독화했지만,
`app.js`를 분석하면 풀 수 있습니다. 앞으로 나올 문제 파일도 미리 올라가 있습니다.

## 라이선스·출처

**코드**(`*.py`, `analysis/*.py`, `site/` 의 HTML·CSS·JS)는 [MIT 라이선스](LICENSE)입니다.
아래 **데이터**는 MIT가 아니라 각 원 자료의 이용 조건을 따릅니다.

| 파일 | 원 자료 | 라이선스 |
| --- | --- | --- |
| `vocab.xlsx` | 국립국어원, 「2023년 국어 기초 어휘 선정 및 어휘 등급화 연구」(연구책임자 김한샘) 첨부 「국어 기초 어휘 선정 및 어휘 등급화 목록 전체」 ([자료 페이지](https://www.korean.go.kr/front/reportData/reportDataView.do?mn_id=207&report_seq=1160)) | [공공누리 제1유형](https://www.kogl.or.kr/info/licenseType1.do) (출처 표시) |
| `vocab_krdict.tsv` (뜻풀이), `vocab_examples.tsv` (용례) | 국립국어원 「[한국어기초사전](https://krdict.korean.go.kr)」 전체 내려받기 | [CC BY-SA 2.0 KR](https://creativecommons.org/licenses/by-sa/2.0/kr/) |
| `site/data/` (퍼즐 파일, 표제어 목록) | 위 두 자료의 표제어·뜻풀이 + 아래 임베딩·공기 통계로 계산한 점수 | [CC BY-SA 2.0 KR](https://creativecommons.org/licenses/by-sa/2.0/kr/) (한국어기초사전 내용이 들어 있어 동일조건 적용) |
| `analysis/cooc_gold.txt` | 직접 고른 평가용 단어 쌍 | MIT (코드와 같음) |

`site/data/`와 `vocab_krdict.tsv`·`vocab_examples.tsv`를 다시 배포하거나 고쳐 쓸 때는
출처(국립국어원 한국어기초사전, 국어 기초 어휘 목록)를 밝히고 같은 CC BY-SA 2.0 KR 조건으로 배포해야 합니다.

**저장소에 넣지 않았지만 점수 계산에 쓴 자료·서비스**

| 자료 | 쓰임 | 라이선스·약관 |
| --- | --- | --- |
| Hugging Face 「[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)」 한국어(kor_Hang) 약 2% 표본 | 문맥적 유사도(공기 통계). 원문은 배포하지 않고 통계만 사용 | [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/), [Common Crawl 이용약관](https://commoncrawl.org/terms-of-use) 적용 |
| 국립국어원 「한국어기초사전」 용례 | 문맥적 유사도(공기 통계) | CC BY-SA 2.0 KR |
| Google [Gemini API](https://ai.google.dev/) `gemini-embedding-2` | 의미적 유사도(임베딩). API 키는 저장소에 없음 | [Gemini API 추가 서비스 약관](https://ai.google.dev/gemini-api/terms) |

**사용한 라이브러리** (설치해서 쓰며 저장소에 포함하지 않음)

| 라이브러리 | 쓰임 | 라이선스 |
| --- | --- | --- |
| [google-genai](https://github.com/googleapis/python-genai) | Gemini API 호출 | Apache-2.0 |
| [Kiwi (kiwipiepy)](https://github.com/bab2min/kiwipiepy) | 형태소 분석(공기 통계) | Apache-2.0 |
| [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) | 벡터·희소 행렬 계산 | BSD-3-Clause (NumPy 일부 구성요소는 0BSD·MIT·Zlib·CC0) |
| [pyarrow](https://arrow.apache.org/) · [huggingface_hub](https://github.com/huggingface/huggingface_hub) | FineWeb-2 내려받기 | Apache-2.0 |
| [openpyxl](https://openpyxl.readthedocs.io/) · [xlrd](https://github.com/python-excel/xlrd) | 엑셀 읽기 | MIT · BSD |

게임 방식은 David Turner의 [Semantle](https://semantle.com)과 그 한국어판 [꼬맨틀](https://semantle-ko.newsjel.ly)에서 영감을 받았습니다.
두 프로젝트의 코드(GPL-3.0)는 쓰지 않았고, 이 저장소의 코드는 새로 작성했습니다.
