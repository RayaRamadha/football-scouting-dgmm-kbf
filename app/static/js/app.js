const $ = s => document.querySelector(s);
const state = { pid: null, target: null, idx: 0, total: 0 };
const posGroups = [...$("#pos").children];

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"
}[c]));

const eur = v => {
  if (v == null || Number.isNaN(v)) return "-";
  if (v >= 1e6) return v < 1e7 ? `€${(v / 1e6).toFixed(2)}M` : `€${(v / 1e6).toFixed(1)}M`;
  return `€${Math.round(v / 1e3)}K`;
};

const eurLimit = v => {
  if (v == null || Number.isNaN(v)) return "-";
  if (v >= 1e6) {
    const m = (v / 1e6).toFixed(2).replace(/0$/, "").replace(/\.$/, "");
    return `€${m}M`;
  }
  return `€${Math.round(v / 1e3)}K`;
};

const face = (u, n, cls = "face") =>
  `<img class="${cls}" src="${esc(u)}" alt="${esc(n)}" loading="eager" onerror="this.style.visibility='hidden'">`;

function clubLeagueText(club, league) {
  if (!league || league === "Tanpa Liga") return club || "-";
  return `${club} · ${league}`;
}

function natLeagueText(nat, league) {
  if (!league || league === "Tanpa Liga") return nat || "-";
  return `${nat} · ${league}`;
}

// ---- Pencarian Pemain Target
let timer, items = [], sel = -1;

$("#q").addEventListener("input", e => {
  clearTimeout(timer);
  const q = e.target.value.trim();
  if (q.length < CFG.min_chars) return hideSuggest();
  timer = setTimeout(async () => {
    try {
      items = await (await fetch(`/api/search?q=${encodeURIComponent(q)}`)).json();
      sel = -1;
      renderSuggest();
    } catch {
      hideSuggest();
    }
  }, 180);
});

$("#q").addEventListener("keydown", e => {
  if (e.key === "ArrowDown") {
    sel = Math.min(sel + 1, items.length - 1);
    renderSuggest();
    e.preventDefault();
  } else if (e.key === "ArrowUp") {
    sel = Math.max(sel - 1, 0);
    renderSuggest();
    e.preventDefault();
  } else if (e.key === "Enter" && sel >= 0) {
    e.preventDefault();
    pick(items[sel]);
  } else if (e.key === "Escape") {
    hideSuggest();
  }
});

document.addEventListener("click", e => {
  if (!e.target.closest(".search")) hideSuggest();
});

function hideSuggest() {
  $("#suggest").hidden = true;
}

function renderSuggest() {
  const ul = $("#suggest");
  ul.hidden = false;
  ul.innerHTML = items.length
    ? items.map((p, i) => `
      <li role="option" aria-selected="${i === sel}" data-i="${i}">
        ${face(`${p.face}${p.face.includes("?") ? "&" : "?"}size=sm`, p.short_name, "face")}
        <div class="s-meta">
          <strong>${esc(p.short_name)}</strong>
          <small>${esc(p.club_name)} · ${esc(p.primary_position)}${p.league && p.league !== "Tanpa Liga" ? ` · ${esc(p.league)}` : ""}</small>
        </div>
        <span class="ovr">${p.overall}</span>
      </li>`).join("")
    : `<li class="empty-item">Pemain tidak ditemukan.</li>`;

  ul.querySelectorAll("li[data-i]").forEach(li => {
    li.onclick = () => pick(items[Number(li.dataset.i)]);
  });
}

document.querySelectorAll(".qp-chip").forEach(btn => {
  btn.addEventListener("click", async () => {
    const q = btn.dataset.query;
    try {
      const res = await (await fetch(`/api/search?q=${encodeURIComponent(q)}`)).json();
      if (res.length) pick(res[0]);
    } catch {
      showInputNotice("Gagal memuat data pemain dari server.");
    }
  });
});

async function pick(p) {
  hideSuggest();
  showInputNotice("");
  $("#q").value = p.short_name;
  try {
    const t = await (await fetch(`/api/player/${p.player_id}`)).json();
    if (t.error) {
      showInputNotice(t.error);
      return;
    }
    state.pid = t.player_id;
    state.target = t;

    const chosen = $("#chosen");
    chosen.className = "chosen";
    chosen.innerHTML = `
      <div class="chosen-top">
        ${face(t.face, t.short_name, "chosen-face")}
        <div class="chosen-info">
          <span class="pos-pill">${esc(t.primary_position)} · ${esc(t.nationality)}</span>
          <div class="chosen-name">${esc(t.short_name)}</div>
          <div class="chosen-sub">${esc(clubLeagueText(t.club_name, t.league))}</div>
        </div>
      </div>
      <div class="chosen-stats">
        <div><strong>${t.overall}</strong><span>Overall</span></div>
        <div><strong>${t.age} thn</strong><span>Usia</span></div>
        <div><strong>${eur(t.value_eur)}</strong><span>Nilai pasar</span></div>
        <div><strong>${t.height_cm ? `${t.height_cm} cm` : "-"}</strong><span>Tinggi</span></div>
      </div>
    `;

    ["#pos", "#age", "#val", "#go"].forEach(s => { $(s).disabled = false; });
    orderPosGroups(t.group);
    $("#pos").value = t.primary_position;
    $("#age").value = Math.min(42, t.age + CFG.age_margin);
    $("#val").value = Math.min(200, Math.max(0.1, +(t.value_eur * CFG.value_factor / 1e6).toFixed(1)));
    syncOut();
  } catch {
    showInputNotice("Tidak dapat terhubung ke server.");
  }
}

function orderPosGroups(group) {
  const selEl = $("#pos");
  const sorted = [...posGroups].sort((a, b) => (b.label === group) - (a.label === group));
  sorted.forEach(g => selEl.appendChild(g));
}

function syncOut() {
  if (!state.pid) {
    $("#ageO").textContent = "-";
    $("#valO").textContent = "-";
    return;
  }
  $("#ageO").textContent = `${$("#age").value} tahun`;
  $("#valO").textContent = `€${(+$("#val").value).toFixed(1)}M`;
}

$("#age").oninput = $("#val").oninput = syncOut;

function showInputNotice(msg) {
  const el = $("#inputNotice");
  el.hidden = !msg;
  el.textContent = msg || "";
}

// ---- Pencarian Rekomendasi & Output Slide Deck
$("#form").addEventListener("submit", async e => {
  e.preventDefault();
  if (!state.pid) return;
  showInputNotice("");
  const btn = $("#go");
  btn.disabled = true;
  btn.querySelector(".btn-label").textContent = "Mencari kandidat...";
  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        player_id: state.pid,
        position: $("#pos").value,
        max_age: +$("#age").value,
        max_value_eur: +$("#val").value * 1e6,
        top_n: +$("#topn").value,
        relax: $("#relax").checked
      })
    });
    const data = await res.json();
    renderOutput(data);
  } catch {
    showInputNotice("Tidak dapat menghubungi server. Silakan coba lagi.");
  } finally {
    btn.disabled = false;
    btn.querySelector(".btn-label").textContent = "Tampilkan Rekomendasi";
  }
});

function buildTargetSlide(d) {
  const t = d.target;
  return `
    <article class="ppt-slide slide-target" aria-label="Pemain Target ${esc(t.short_name)}">
      <div class="target-inner">
        <div class="target-info">
          <div class="target-badge-row">
            <span class="target-pill">TARGET</span>
            <span class="target-meta">${esc(t.primary_position)} &nbsp; ${esc(t.nationality)}</span>
          </div>
          <h1 class="target-name">${esc(t.short_name)}</h1>
          <p class="target-club">${esc(clubLeagueText(t.club_name, t.league))}</p>

          <div class="target-card">
            <div class="target-metrics">
              <div class="t-metric"><strong>${t.overall}</strong><span>Overall</span></div>
              <div class="t-metric"><strong>${t.potential ?? "-"}</strong><span>Potensial</span></div>
              <div class="t-metric"><strong>${t.age}</strong><span>Usia</span></div>
              <div class="t-metric"><strong>${eur(t.value_eur)}</strong><span>Nilai pasar</span></div>
              <div class="t-metric"><strong>${eur(t.wage_eur)}</strong><span>Gaji / minggu</span></div>
              <div class="t-metric"><strong>${t.height_cm ? `${t.height_cm} cm` : "-"}</strong><span>Tinggi</span></div>
            </div>
            <div class="target-style">
              <span>Gaya bermain</span>
              <strong>${esc(t.cluster_name || "-")}</strong>
            </div>
          </div>
        </div>

        <div class="target-portrait-wrap">
          ${face(t.face, t.short_name, "portrait-hero")}
        </div>
      </div>
    </article>
  `;
}

function buildCandidateSlide(c, d) {
  const t = d.target;
  const simPct = (c.similarity * 100).toFixed(1);
  const barsHtml = d.axes.map((axis, i) => `
    <div class="bar-row">
      <div class="bar-head">
        <span>${esc(axis)}</span>
        <b>${c.attrs[i]}</b>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${c.attrs[i]}%"></div>
        <div class="bar-target" style="left:${t.attrs[i]}%" title="Target: ${t.attrs[i]}"></div>
      </div>
    </div>
  `).join("");

  return `
    <article class="ppt-slide slide-cand" aria-label="Rekomendasi #${c.rank} ${esc(c.short_name)}">
      <div class="cand-inner">
        <div class="cand-top">
          <div class="cand-rank">Rekomendasi #${c.rank} · ${esc(c.primary_position)}</div>
          <div class="cand-sim">
            <strong>${simPct}%</strong>
            <span>kemiripan gaya bermain</span>
          </div>
        </div>

        <div class="cand-body">
          <div class="cand-left">
            <h2 class="cand-name">${esc(c.short_name)}</h2>

            <div class="cand-club-block">
              <div class="cand-club-name">${esc(c.club_name)}</div>
              <div class="cand-club-sub">${esc(natLeagueText(c.nationality, c.league))}</div>
            </div>

            <div class="cand-stat-boxes">
              <div class="stat-box">
                <span>Overall</span>
                <strong>${c.overall}</strong>
              </div>
              <div class="stat-box dark">
                <span>Usia</span>
                <strong>${c.age}</strong>
              </div>
              <div class="stat-box wide">
                <span>Nilai pasar</span>
                <strong>${eur(c.value_eur)}</strong>
              </div>
            </div>
          </div>

          <div class="cand-portrait-wrap">
            ${face(c.face, c.short_name, "portrait-hero")}
          </div>

          <div class="cand-right">
            <h3>Profil vs target</h3>
            <div class="bars-list">${barsHtml}</div>
            <div class="bars-legend">
              <span><i class="leg-cand"></i> Kandidat</span>
              <span><i class="leg-tgt"></i> Target</span>
            </div>
          </div>
        </div>
      </div>
    </article>
  `;
}

function renderOutput(d) {
  const c = d.criteria || {};
  $("#pillPos").textContent = c.position || "-";
  $("#pillAge").textContent = `Usia ≤ ${Math.round(c.max_age_used ?? c.max_age ?? 0)}`;
  $("#pillVal").textContent = `Nilai ≤ ${eurLimit(c.max_value_eur_used ?? c.max_value_eur ?? 0)}`;
  const count = d.matched_count ?? (d.candidates ? d.candidates.length : 0);
  $("#pillCount").textContent = `${count} kandidat`;

  const relaxEl = $("#pillRelax");
  if (d.status === "relaxed" && d.relax_log && d.relax_log.length > 1) {
    relaxEl.hidden = false;
    relaxEl.textContent = `Relaksasi KBF (${d.relax_log.length - 1} ronde)`;
  } else {
    relaxEl.hidden = true;
  }

  const track = $("#track");
  if (d.status === "failed") {
    track.innerHTML = `
      <article class="ppt-slide slide-error">
        <div class="error-box">
          <h2>Tidak Ada Kandidat</h2>
          <p>${esc(d.message)}</p>
          <button type="button" class="primary" onclick="backToSearch()">← Ubah Kriteria Pencarian</button>
        </div>
      </article>
    `;
    state.total = 1;
  } else {
    track.innerHTML = buildTargetSlide(d) + d.candidates.map(cand => buildCandidateSlide(cand, d)).join("");
    state.total = d.candidates.length + 1;
  }

  $("#inputSlide").hidden = true;
  $("#outputDeck").hidden = false;
  track.scrollLeft = 0;
  buildDots(state.total);
  setSlideState(0);
  track.focus({ preventScroll: true });
}

function buildDots(n) {
  const dots = $("#dots");
  if (n <= 1) {
    dots.hidden = true;
    dots.innerHTML = "";
    return;
  }
  dots.hidden = false;
  dots.innerHTML = Array.from({ length: n }, (_, i) =>
    `<button type="button" role="tab" aria-label="Slide ${i + 1}" ${i === 0 ? 'aria-current="true"' : ""}></button>`
  ).join("");
  dots.querySelectorAll("button").forEach((b, i) => {
    b.onclick = () => goToSlide(i);
  });
}

function setSlideState(idx) {
  state.idx = idx;
  $("#prev").disabled = idx <= 0 || state.total <= 1;
  $("#next").disabled = idx >= state.total - 1 || state.total <= 1;
  $("#dots").querySelectorAll("button").forEach((b, j) => {
    if (j === idx) b.setAttribute("aria-current", "true");
    else b.removeAttribute("aria-current");
  });
}

function goToSlide(idx) {
  const clamped = Math.max(0, Math.min(state.total - 1, idx));
  const track = $("#track");
  track.scrollTo({ left: clamped * track.clientWidth, behavior: "smooth" });
  setSlideState(clamped);
}

$("#prev").onclick = () => goToSlide(state.idx - 1);
$("#next").onclick = () => goToSlide(state.idx + 1);

$("#track").addEventListener("scroll", () => {
  const track = $("#track");
  if (!track.clientWidth) return;
  const idx = Math.round(track.scrollLeft / track.clientWidth);
  if (idx !== state.idx) setSlideState(idx);
});

window.addEventListener("resize", () => {
  if (!$("#outputDeck").hidden) {
    const track = $("#track");
    track.scrollLeft = state.idx * track.clientWidth;
  }
});

document.addEventListener("keydown", e => {
  if ($("#outputDeck").hidden) return;
  if (e.key === "ArrowRight") {
    e.preventDefault();
    goToSlide(state.idx + 1);
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    goToSlide(state.idx - 1);
  }
});

function backToSearch() {
  $("#outputDeck").hidden = true;
  $("#inputSlide").hidden = false;
  $("#q").focus();
}

$("#backBtn").onclick = backToSearch;
window.backToSearch = backToSearch;

syncOut();
