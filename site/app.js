(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const GAME = "히든 워드";
  const TOP = 1000;

  let P = null;   // 퍼즐 정보 {n, today, date, s1, s10, s1000}
  let S = null;   // 이 퍼즐의 진행 상태 (localStorage)
  let latest = null;
  let answerData = null;
  let busy = false;

  // ------------------------------------------------------------ 모드
  // daily: 날짜별 문제 (data/p/), inf: 무한 모드 (data/inf/, 오늘 문제를 맞히면 열림)
  let MODE = "daily";
  const INF_KEY = 1000000;  // build_puzzles.py 의 INF_KEY (무한 모드 키스트림 번호 = n + INF_KEY)
  const isInf = () => MODE === "inf";

  // ------------------------------------------------------------ 저장
  // 퍼즐 세트가 바뀌면(config.json 의 version) 이전 기록은 다른 정답의 것이므로 무시한다.
  const key = (n) => (isInf() ? `hw:inf:${n}` : `hw:puzzle:${n}`);
  const setVersion = () => (isInf() ? CFG.inf.version : CFG.version);
  const loadState = (n) => {
    try {
      const s = JSON.parse(localStorage.getItem(key(n)));
      if (s && s.n === n && s.v === setVersion()) return s;
    } catch (_) {}
    return { n, v: setVersion(), guesses: [], solved: false, gaveUp: false, hints: 0 };
  };
  const save = () => localStorage.setItem(key(S.n), JSON.stringify(S));
  const finished = () => S.solved || S.gaveUp;
  // 정답을 맞히거나 포기한 뒤의 추측(after)은 순위 확인용: 추측 횟수·공유·통계에서 뺀다
  const tries = (st) => st.guesses.filter((g) => !g.hint && !g.after).length;

  function readState(k, v) {
    try { const s = JSON.parse(localStorage.getItem(k)); return s && s.v === v ? s : null; } catch (_) { return null; }
  }
  // 무한 모드는 오늘 문제를 맞힌 뒤에 열린다
  const infUnlocked = () => {
    if (!CFG.inf) return false;
    const s = readState(`hw:puzzle:${todayN()}`, CFG.version);
    return !!(s && s.solved);
  };
  function pickInf(exclude) {
    const open = [];
    for (let n = 1; n <= CFG.inf.count; n++) {
      if (n === exclude) continue;
      const s = readState(`hw:inf:${n}`, CFG.inf.version);
      if (!s || !(s.solved || s.gaveUp)) open.push(n);
    }
    return open.length ? open[Math.floor(Math.random() * open.length)] : null;
  }
  const infURL = (n) => `${location.pathname}?mode=inf&i=${n}`;
  function goNextInf() {
    const n = pickInf(S.n);
    if (!n) { toast("무한 모드 문제를 모두 풀었습니다!"); return; }
    localStorage.setItem("hw:inf:cur", String(n));
    location.href = infURL(n);
  }

  // ------------------------------------------------------------ 퍼즐 엔진 (서버 없이 브라우저에서 계산)
  // 데이터: data/words.json, data/config.json, data/p/NNNN.bin (build_puzzles.py 가 생성)
  const ANSWER = 10000, FAMILY = -32768;
  let WORDS = null, W_IDX = null, CFG = null, Z = null;  // Z: 현재 퍼즐

  async function getJSON(path) {
    const r = await fetch(path, { cache: "no-cache" });
    if (!r.ok) throw new Error(`데이터를 불러오지 못했습니다 (${path})`);
    return r.json();
  }

  function todayN() {
    const kst = new Date(Date.now() + 9 * 3600e3).toISOString().slice(0, 10);  // 한국 시간 날짜
    const d = Math.round((Date.parse(kst) - Date.parse(CFG.start)) / 864e5) + 1;
    return Math.max(1, Math.min(d, CFG.count));
  }

  function unmask(buf, n) {
    // build_puzzles.py 의 keystream() 과 같은 xorshift32
    const b = new Uint8Array(buf);
    let x = ((Math.imul(n, 0x9E3779B1) ^ 0x5EED1234) >>> 0) || 1;
    for (let i = 0; i < b.length; i += 4) {
      x = (x ^ (x << 13)) >>> 0;
      x = (x ^ (x >>> 17)) >>> 0;
      x = (x ^ (x << 5)) >>> 0;
      for (let k = 0; k < 4 && i + k < b.length; k++) b[i + k] ^= (x >>> (8 * k)) & 255;
    }
    return b;
  }

  async function loadPuzzle(n) {
    const dir = isInf() ? "inf" : "p";
    const r = await fetch(`data/${dir}/${String(n).padStart(4, "0")}.bin`, { cache: "no-cache" });
    if (!r.ok) throw new Error("없는 문제입니다.");
    const b = unmask(await r.arrayBuffer(), isInf() ? n + INF_KEY : n);
    if (String.fromCharCode(...b.subarray(0, 4)) !== "GKP1") throw new Error("퍼즐 파일이 올바르지 않습니다.");
    const len = new DataView(b.buffer).getUint32(4, true);
    const meta = JSON.parse(new TextDecoder().decode(b.subarray(8, 8 + len)));
    const scores = new Int16Array(b.buffer.slice(8 + len));
    const ranked = [];
    for (let i = 0; i < scores.length; i++) if (scores[i] !== ANSWER && scores[i] !== FAMILY) ranked.push(i);
    ranked.sort((a, c) => scores[c] - scores[a] || a - c);
    const rank = new Int32Array(scores.length);
    ranked.forEach((i, k) => { rank[i] = k + 1; });
    return {
      n, meta, scores, rank, order: ranked, fam: new Map(meta.fam),
      s1: scores[ranked[0]] / 100, s10: scores[ranked[9]] / 100, s1000: scores[ranked[999]] / 100,
    };
  }

  const ENDINGS = /(었다|았다|였다|었어|았어|했어|해요|어요|아요|습니다|니다|는|은|을|를|이|가|에|의|들)$/;

  function entry(i) {
    const s = Z.scores[i];
    if (s === ANSWER) return { word: WORDS[i], score: 100, rank: null, correct: true, family: false };
    if (s === FAMILY) return { word: WORDS[i], score: Z.fam.get(i) / 100, rank: null, correct: false, family: true };
    return { word: WORDS[i], score: s / 100, rank: Z.rank[i], correct: false, family: false };
  }

  function evalGuess(word) {
    const i = W_IDX.get(word);
    if (i === undefined) {
      let m = `‘${word}’은(는) 단어 목록에 없습니다.`;
      if (word.length > 1 && ENDINGS.test(word)) m += " 조사·어미를 빼고 기본형(예: 먹다, 사랑)으로 입력해 보세요.";
      throw new Error(m);
    }
    return entry(i);
  }

  function hintWord(best) {
    if (best !== null && best <= 1) throw new Error("이미 가장 가까운 단어를 찾았습니다.");
    const target = best === null || best > TOP ? 500 : Math.max(1, Math.floor(best / 2));
    return entry(Z.order[target - 1]);
  }

  function answerInfo() {
    const m = Z.meta;
    return {
      word: m.word, origin: m.origin, pos: m.pos, wtype: m.wtype, grade: m.grade, meaning: m.meaning,
      top: Z.order.slice(0, TOP).map((i) => [WORDS[i], Z.scores[i] / 100]),
    };
  }

  // ------------------------------------------------------------ 표시
  const fmt = (x) => x.toFixed(2);
  function msg(text, ok = false) {
    const m = $("#message");
    m.textContent = text || "";
    m.classList.toggle("ok", ok);
  }
  function toast(text) {
    const t = $("#toast");
    t.textContent = text;
    t.classList.add("show");
    clearTimeout(toast.t);
    toast.t = setTimeout(() => t.classList.remove("show"), 1800);
  }

  // 로그 척도: 1위 → 1, 10위 → 0.67, 100위 → 0.33, 1000위 → 0
  const closeness = (rank) => Math.max(0, 1 - Math.log10(rank) / 3);
  function heat(rank) {
    const hue = Math.round(215 * (1 - closeness(rank)));  // 파랑(멀다) → 빨강(가깝다)
    return `hsl(${hue} 75% 52%)`;
  }

  function proxCell(g) {
    const td = document.createElement("td");
    td.className = "c-rank";
    const box = document.createElement("div");
    box.className = "prox";
    const lbl = document.createElement("span");
    lbl.className = "lbl";
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("div");
    fill.className = "fill";
    if (g.correct) {
      lbl.textContent = "정답!";
      fill.style.width = "100%";
      fill.style.background = "var(--win)";
    } else if (g.family) {
      lbl.textContent = "🔥 어근 같음";
      fill.style.width = "100%";
      fill.style.background = "hsl(20 85% 55%)";
    } else if (g.rank && g.rank <= TOP) {
      lbl.textContent = `${g.rank}위`;
      fill.style.width = `${4 + 96 * closeness(g.rank)}%`;
      fill.style.background = heat(g.rank);
    } else {
      lbl.textContent = "1000위 밖";
      box.classList.add("cold");
    }
    bar.append(fill);
    box.append(lbl, bar);
    td.append(box);
    return td;
  }

  function row(g) {
    const tr = document.createElement("tr");
    if (g.correct) tr.className = "correct";
    const no = document.createElement("td");
    no.className = "c-no";
    no.textContent = g.hint ? "💡" : g.after ? `+${g.idx}` : g.idx;
    if (g.hint) no.title = "힌트";
    if (g.after) { tr.classList.add("after"); no.title = "정답 공개 후 추측 (기록에 포함되지 않음)"; }
    const w = document.createElement("td");
    w.className = "word";
    w.textContent = g.word;
    const sc = document.createElement("td");
    sc.className = "c-score";
    sc.textContent = fmt(g.score);
    tr.append(no, w, sc, proxCell(g));
    return tr;
  }

  function renderTable() {
    const byOrder = localStorage.getItem("hw:order") === "input";
    const list = [...S.guesses].sort(byOrder
      ? (a, b) => b.idx - a.idx
      : (a, b) => (b.correct - a.correct) || (b.score - a.score));
    const lt = $("#latest"), lb = $("#list");
    lt.replaceChildren(latest && (!finished() || latest.after) ? row(latest) : "");
    lb.replaceChildren(...list.map(row));
    $("#empty").hidden = S.guesses.length > 0;
    $("#guesses").hidden = S.guesses.length === 0;
  }

  function renderControls() {
    const done = finished();
    $("#guess").placeholder = done ? "다른 단어의 순위도 확인" : "추측할 단어를 입력하세요";
    $("#hint-btn").disabled = done;
    if (P) $("#inf-btn").hidden = isInf() || !infUnlocked();
    $("#giveup-btn").disabled = done;
    $("#hint-btn").hidden = done;
    $("#giveup-btn").hidden = done;
  }

  function counts() {
    const c = { fire: 0, r10: 0, r100: 0, r1000: 0, cold: 0 };
    for (const g of S.guesses) {
      if (g.correct || g.after) continue;
      if (g.family) c.fire++;
      else if (g.rank && g.rank <= 10) c.r10++;
      else if (g.rank && g.rank <= 100) c.r100++;
      else if (g.rank && g.rank <= TOP) c.r1000++;
      else c.cold++;
    }
    return c;
  }

  function shareText() {
    const t = tries(S);
    const c = counts();
    const name = isInf() ? `${GAME} 무한 #${S.n}` : `${GAME} #${S.n}`;
    const head = S.solved ? `${name} 🎉 ${t}번째 추측 만에 정답!` : `${name} 😢 ${t}번 추측 후 포기`;
    const parts = [];
    if (c.fire) parts.push(`🔥${c.fire}`);
    parts.push(`🟥${c.r10}`, `🟧${c.r100}`, `🟨${c.r1000}`, `⬜${c.cold}`);
    const link = isInf() ? infURL(S.n) : `${location.pathname}?n=${S.n}`;
    return `${head}\n힌트 ${S.hints}회 · ${parts.join(" ")}\n${location.origin}${link}`;
  }

  function renderResult() {
    const box = $("#result");
    if (!finished() || !answerData) { box.hidden = true; return; }
    const a = answerData;
    const t = tries(S);
    box.className = "result" + (S.solved ? "" : " gaveup");
    box.replaceChildren();
    const h = document.createElement("h2");
    h.textContent = S.solved ? `🎉 ${t}번째 추측 만에 맞혔습니다!` : "정답은 이 단어였습니다";
    const ans = document.createElement("div");
    const word = document.createElement("span");
    word.className = "answer";
    word.textContent = a.word;
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = [a.origin, a.pos, a.wtype, `${a.grade}등급`].filter(Boolean).join(" · ");
    ans.append(word, meta);
    const mean = document.createElement("p");
    mean.className = "meaning";
    mean.textContent = a.meaning;
    const btns = document.createElement("div");
    btns.className = "row";
    const share = document.createElement("button");
    share.className = "primary";
    share.textContent = "결과 공유";
    share.onclick = async () => {
      const text = shareText();
      try { await navigator.clipboard.writeText(text); toast("결과를 복사했습니다"); }
      catch (_) { prompt("아래 내용을 복사하세요", text); }
    };
    const top = document.createElement("button");
    top.textContent = "가까운 단어 1,000개";
    top.onclick = openTop;
    btns.append(share, top);
    if (isInf()) {
      const next = document.createElement("button");
      next.className = "primary";
      next.textContent = "다음 문제 ▶";
      next.onclick = goNextInf;
      btns.append(next);
    } else if (infUnlocked()) {
      const inf = document.createElement("button");
      inf.textContent = "무한 모드 ▶";
      inf.onclick = () => { location.href = `${location.pathname}?mode=inf`; };
      btns.append(inf);
    }
    const sub = document.createElement("p");
    sub.className = "meta";
    sub.style.margin = "0 0 10px";
    sub.textContent = `힌트 ${S.hints}회 사용 · 정답과 가장 가까운 단어: ${a.top[0][0]} (${fmt(a.top[0][1])})`;
    const cont = document.createElement("p");
    cont.className = "meta";
    cont.style.margin = "0 0 10px";
    cont.textContent = "계속 단어를 넣어 나머지 순위를 확인할 수 있습니다. 이후 추측(+번호)은 기록에 포함되지 않습니다.";
    box.append(h, ans, mean, sub, cont, btns);
    box.hidden = false;
  }

  function render() {
    renderTable();
    renderControls();
    renderResult();
  }

  // ------------------------------------------------------------ 동작
  function finish() {
    answerData = answerInfo();
    render();
  }

  const norm = (w) => w.normalize("NFC").replace(/\s+/g, "");

  async function submit() {
    if (busy) return;
    const input = $("#guess");
    const word = norm(input.value);
    if (!word) return;
    const dup = S.guesses.find((g) => g.word === word);
    if (dup) {
      latest = dup;
      msg(`‘${word}’은(는) 이미 추측한 단어입니다.`);
      input.value = "";
      renderTable();
      return;
    }
    busy = true;
    try {
      const r = evalGuess(word);
      const after = finished();
      const g = { ...r, idx: S.guesses.filter((x) => !x.hint).length + 1 };
      if (after) g.after = true;
      S.guesses.push(g);
      latest = g;
      input.value = "";
      if (after) {
        msg(g.correct ? "정답입니다. (공개 후 입력이라 기록에는 반영되지 않습니다)" : "", true);
        save();
        render();
        return;
      }
      if (g.correct) {
        S.solved = true;
        msg("");
      } else if (g.family) {
        msg("🔥 정답과 어근이 같은 단어입니다! 기본 형태를 떠올려 보세요.", true);
      } else {
        msg("");
      }
      save();
      if (S.solved) finish(); else render();
    } catch (e) {
      msg(e.message);
    } finally {
      busy = false;
      input.focus();
    }
  }

  async function hint() {
    if (busy || finished()) return;
    const ranks = S.guesses.filter((g) => g.rank).map((g) => g.rank);
    const best = ranks.length ? Math.min(...ranks) : null;
    busy = true;
    try {
      const r = hintWord(best);
      if (S.guesses.some((g) => g.word === r.word)) { msg("새로운 힌트가 없습니다."); return; }
      const g = { ...r, idx: 0, hint: true };
      S.guesses.push(g);
      S.hints++;
      latest = g;
      msg(`💡 힌트: ‘${r.word}’ (${r.rank}위)`, true);
      save();
      render();
    } catch (e) {
      msg(e.message);
    } finally {
      busy = false;
    }
  }

  async function giveUp() {
    if (finished()) return;
    if (!confirm("정말 포기할까요? 정답이 공개됩니다.")) return;
    S.gaveUp = true;
    save();
    msg("");
    finish();
  }

  async function openTop() {
    if (!answerData) return;
    const guessed = new Set(S.guesses.map((g) => g.word));
    $("#top-title").textContent = `‘${answerData.word}’과(와) 가까운 단어`;
    const ol = $("#top-list");
    ol.replaceChildren(...answerData.top.map(([w, s], i) => {
      const li = document.createElement("li");
      const r = document.createElement("span");
      r.className = "r";
      r.textContent = `${i + 1}.`;
      const b = document.createElement(guessed.has(w) ? "b" : "span");
      b.textContent = w;
      const sp = document.createElement("span");
      sp.className = "s";
      sp.textContent = fmt(s);
      li.append(r, b, sp);
      return li;
    }));
    $("#dlg-top").showModal();
    ol.scrollTop = 0;
  }

  // ------------------------------------------------------------ 통계
  function stats() {
    const games = [];
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k.startsWith("hw:puzzle:")) continue;
      try {
        const s = JSON.parse(localStorage.getItem(k));
        if (s.v === CFG.version && s.guesses.length) games.push(s);
      } catch (_) {}
    }
    const won = games.filter((g) => g.solved);
    const solvedN = new Set(won.map((g) => g.n));
    let streak = 0;
    for (let n = solvedN.has(P.today) ? P.today : P.today - 1; n >= 1 && solvedN.has(n); n--) streak++;
    let best = 0, run = 0;
    for (let n = 1; n <= P.today; n++) { run = solvedN.has(n) ? run + 1 : 0; best = Math.max(best, run); }
    const avg = won.length ? Math.round(won.reduce((a, g) => a + tries(g), 0) / won.length) : 0;
    const inf = [];
    if (CFG.inf) {
      for (let i = 0; i < localStorage.length; i++) {
        const k = localStorage.key(i);
        if (!/^hw:inf:\d+$/.test(k)) continue;
        try { const s = JSON.parse(localStorage.getItem(k)); if (s.v === CFG.inf.version && s.solved) inf.push(s); } catch (_) {}
      }
    }
    const infAvg = inf.length ? Math.round(inf.reduce((a, g) => a + tries(g), 0) / inf.length) : 0;
    const items = [
      [games.length, "플레이"], [won.length, "정답"], [streak, "연속 정답"], [best, "최장 연속"],
      [games.length ? Math.round((won.length / games.length) * 100) + "%" : "-", "정답률"],
      [avg || "-", "평균 추측"], [inf.length, "무한 모드 정답"], [infAvg || "-", "무한 평균 추측"],
    ];
    $("#stats-body").replaceChildren(...items.map(([v, c]) => {
      const d = document.createElement("div");
      const num = document.createElement("span");
      num.className = "num";
      num.textContent = v;
      const cap = document.createElement("span");
      cap.className = "cap";
      cap.textContent = c;
      d.append(num, cap);
      return d;
    }));
  }

  // ------------------------------------------------------------ 시작
  function bind() {
    const input = $("#guess");
    input.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      if (e.isComposing || e.keyCode === 229) return; // 한글 조합 중 Enter 중복 방지
      e.preventDefault();
      submit();
    });
    $("#submit").onclick = submit;
    $("#hint-btn").onclick = hint;
    $("#giveup-btn").onclick = giveUp;
    document.querySelectorAll("[data-open]").forEach((b) => {
      b.onclick = () => {
        const name = b.dataset.open;
        if (name === "stats") stats();
        $(`#dlg-${name}`).showModal();
      };
    });
    document.querySelectorAll("dialog").forEach((d) =>
      d.addEventListener("click", (e) => { if (e.target === d) d.close(); }));
    const dark = $("#opt-dark");
    dark.checked = document.documentElement.dataset.theme === "dark";
    dark.onchange = () => {
      const t = dark.checked ? "dark" : "light";
      document.documentElement.dataset.theme = t;
      localStorage.setItem("hw:theme", t);
    };
    const order = $("#opt-order");
    order.checked = localStorage.getItem("hw:order") === "input";
    order.onchange = () => {
      localStorage.setItem("hw:order", order.checked ? "input" : "score");
      renderTable();
    };
    const go = (n) => { location.href = n === P.today ? location.pathname : `${location.pathname}?n=${n}`; };
    $("#prev").onclick = () => go(P.n - 1);
    $("#next").onclick = () => go(P.n + 1);
    $("#today").onclick = () => go(P.today);
    $("#inf-btn").onclick = () => { location.href = `${location.pathname}?mode=inf`; };
    $("#skip").onclick = () => {
      if (S.guesses.length && !finished() && !confirm("이 문제를 두고 다른 문제로 갈까요? 진행 상황은 저장됩니다.")) return;
      goNextInf();
    };
  }

  async function init() {
    bind();
    try {
      [CFG, WORDS] = await Promise.all([getJSON("data/config.json"), getJSON("data/words.json")]);
      W_IDX = new Map(WORDS.map((w, i) => [w, i]));
      const today = todayN();
      const params = new URLSearchParams(location.search);
      let n = today;
      if (params.get("mode") === "inf") {
        if (infUnlocked()) {
          MODE = "inf";
          const i = parseInt(params.get("i"), 10);
          const cur = parseInt(localStorage.getItem("hw:inf:cur"), 10);
          n = Number.isInteger(i) && i >= 1 && i <= CFG.inf.count ? i
            : Number.isInteger(cur) && cur >= 1 && cur <= CFG.inf.count ? cur : pickInf();
          if (!n) { MODE = "daily"; n = today; msg("무한 모드 문제를 모두 풀었습니다!", true); }
          else localStorage.setItem("hw:inf:cur", String(n));
        } else {
          msg("무한 모드는 오늘 문제를 맞히면 열립니다.");
        }
      } else {
        const q = parseInt(params.get("n"), 10);
        n = Number.isInteger(q) && q >= 1 && q <= today ? q : today;
        if (q && n !== q) msg("아직 열리지 않았거나 없는 문제입니다. 오늘 문제를 보여 드립니다.");
      }
      Z = await loadPuzzle(n);
      P = { n, today, date: isInf() ? "" : new Date(Date.parse(CFG.start) + (n - 1) * 864e5).toISOString().slice(0, 10),
            s1: Z.s1, s10: Z.s10, s1000: Z.s1000 };
    } catch (e) {
      msg(e.message);
      return;
    }
    document.body.classList.toggle("inf", isInf());
    $("#mode-label").textContent = isInf() ? "무한 모드 " : "";
    $("#puzzle-no").textContent = (isInf() ? "#" : "") + P.n.toLocaleString();
    $("#puzzle-suffix").textContent = isInf() ? " 문제" : "번째 히든 워드";
    $("#puzzle-date").textContent = P.date ? `(${P.date})` : "";
    $("#s1").textContent = fmt(P.s1);
    $("#s10").textContent = fmt(P.s10);
    $("#s1000").textContent = fmt(P.s1000);
    $("#archive-label").textContent = isInf() ? `무한 모드 #${P.n}` : `#${P.n}${P.n === P.today ? " · 오늘" : ""}`;
    $("#prev").hidden = $("#next").hidden = isInf();
    $("#prev").disabled = P.n <= 1;
    $("#next").disabled = P.n >= P.today;
    $("#today").hidden = !isInf() && P.n === P.today;
    $("#skip").hidden = !isInf();
    $("#inf-btn").hidden = isInf() || !infUnlocked();
    S = loadState(P.n);
    // 저장된 추측의 점수·순위는 지금 퍼즐 파일로 다시 계산 (점수 계산 방식이 바뀌어도 표가 일관되게)
    for (const g of S.guesses) {
      const i = W_IDX.get(g.word);
      if (i !== undefined) Object.assign(g, entry(i));
    }
    if (!localStorage.getItem("hw:seen")) {
      localStorage.setItem("hw:seen", "1");
      $("#dlg-help").showModal();
    }
    render();
    if (finished()) finish();
    $("#guess").focus();
  }

  init();
})();
