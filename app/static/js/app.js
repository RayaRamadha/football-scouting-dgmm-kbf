const $ = s => document.querySelector(s);
const state = {pid: null, target: null};
const posGroups = [...$("#pos").children];
const eur = v => v >= 1e6 ? `€${(v/1e6).toFixed(1)}M` : `€${Math.round(v/1e3)}K`;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const face = (u, n) => `<img class="face" src="${esc(u)}" alt="${esc(n)}" loading="lazy" onerror="this.style.visibility='hidden'">`;

// ---- pencarian
let timer, items = [], sel = -1;
$("#q").addEventListener("input", e => {
  clearTimeout(timer);
  const q = e.target.value.trim();
  if (q.length < CFG.min_chars) return hideSuggest();
  timer = setTimeout(async () => {
    items = await (await fetch(`/api/search?q=${encodeURIComponent(q)}`)).json();
    sel = -1; renderSuggest();
  }, 200);
});
$("#q").addEventListener("keydown", e => {
  if (e.key === "ArrowDown") { sel = Math.min(sel + 1, items.length - 1); renderSuggest(); e.preventDefault(); }
  else if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); renderSuggest(); e.preventDefault(); }
  else if (e.key === "Enter" && sel >= 0) { e.preventDefault(); pick(items[sel]); }
  else if (e.key === "Escape") hideSuggest();
});
document.addEventListener("click", e => { if (!e.target.closest(".search")) hideSuggest(); });
function hideSuggest() { $("#suggest").hidden = true; }
function renderSuggest() {
  const ul = $("#suggest");
  ul.hidden = false;
  ul.innerHTML = items.length ? items.map((p, i) => `<li role="option" aria-selected="${i === sel}" data-i="${i}">
    ${face(p.face, p.short_name)}<div>${esc(p.short_name)}<small>${esc(p.club_name)} · ${esc(p.primary_position)}</small></div>
    <span class="ovr">${p.overall}</span></li>`).join("") : `<li>No matching players.</li>`;
  ul.querySelectorAll("li[data-i]").forEach(li => li.onclick = () => pick(items[li.dataset.i]));
}
async function pick(p) {
  hideSuggest(); $("#q").value = p.short_name;
  const t = await (await fetch(`/api/player/${p.player_id}`)).json();
  state.pid = t.player_id; state.target = t;
  $("#chosen").className = "chosen";
  $("#chosen").innerHTML = `${face(t.face, t.short_name)}<div><div class="name">${esc(t.short_name)}</div>
    <small>${esc(t.primary_position)} · Overall ${t.overall} · Age ${t.age} · ${eur(t.value_eur)}<br>${esc(t.club_name)}</small></div>`;
  ["#pos", "#age", "#val", "#go"].forEach(s => $(s).disabled = false);
  orderPosGroups(t.group);
  $("#pos").value = t.primary_position;
  $("#age").value = Math.min(42, t.age + CFG.age_margin);
  $("#val").value = Math.min(200, Math.max(0.1, +(t.value_eur * CFG.value_factor / 1e6).toFixed(1)));
  syncOut();
}
function orderPosGroups(group) {
  const sel = $("#pos");
  const sorted = [...posGroups].sort((a, b) => (b.label === group) - (a.label === group));
  sorted.forEach(g => sel.appendChild(g));
}
function syncOut() { $("#ageO").textContent = `${$("#age").value} years`; $("#valO").textContent = `€${(+$("#val").value).toFixed(1)}M`; }
$("#age").oninput = $("#val").oninput = syncOut;

// ---- rekomendasi
$("#form").addEventListener("submit", async e => {
  e.preventDefault();
  if (!state.pid) return;
  $("#go").disabled = true; $("#go").textContent = "Searching…";
  try {
    const res = await fetch("/api/recommend", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({player_id: state.pid, position: $("#pos").value, max_age: +$("#age").value,
        max_value_eur: $("#val").value * 1e6, top_n: +$("#topn").value, relax: $("#relax").checked})});
    render(await res.json());
  } catch { notice("Cannot reach the server. Please try again.", true); }
  $("#go").disabled = false; $("#go").textContent = "Find recommendations";
});
function notice(msg, err) { const n = $("#notice"); n.hidden = !msg; n.textContent = msg || ""; n.className = "notice" + (err ? " err" : ""); }

function ring(v, color) {
  const r = 28, c = 2 * Math.PI * r;
  return `<div class="ring"><svg width="64" height="64"><circle cx="32" cy="32" r="${r}" fill="none" stroke="currentColor" stroke-opacity=".2" stroke-width="5"/>
  <circle cx="32" cy="32" r="${r}" fill="none" stroke="${color}" stroke-width="5" stroke-linecap="round" stroke-dasharray="${c * v / 100} ${c}"/></svg>
  <b><span>${v}<i>OVR</i></span></b></div>`;
}
function radar(axes, vals) {
  const R = 70, cx = 130, cy = 100, n = axes.length;
  const pt = (i, k) => { const a = -Math.PI / 2 + 2 * Math.PI * i / n; return [cx + R * k * Math.cos(a), cy + R * k * Math.sin(a)]; };
  const poly = k => axes.map((_, i) => pt(i, k).join(",")).join(" ");
  const lo = Math.min(...vals) - 10, hi = 100;
  const shape = vals.map((v, i) => pt(i, Math.max(.05, (v - lo) / (hi - lo))).join(",")).join(" ");
  return `<svg class="radar" viewBox="0 0 260 200" width="100%" role="img" aria-label="Target attribute profile">
  ${[.33, .66, 1].map(k => `<polygon points="${poly(k)}" fill="none" stroke="currentColor" stroke-opacity=".25"/>`).join("")}
  <polygon points="${shape}" fill="#e2434d" fill-opacity=".35" stroke="#ff8088" stroke-width="2"/>
  ${axes.map((a, i) => { const [x, y] = pt(i, 1.22); return `<text x="${x}" y="${y}" text-anchor="middle" dominant-baseline="middle">${esc(a)}</text>`; }).join("")}</svg>`;
}
function bars(axes, vals, tvals) {
  return axes.map((a, i) => `<div class="bar"><div><span>${esc(a)}</span><b>${vals[i]}</b></div>
    <div class="t"><i style="width:${vals[i]}%"></i><s style="left:${tvals[i]}%"></s></div></div>`).join("");
}
function render(d) {
  notice("");
  const track = $("#track"), t = d.target;
  $("#rtitle").textContent = `Recommendations for ${t.short_name}`;
  const cl = t.cluster_name ? `Playing-style cluster: ${t.cluster_name}` : "";
  $("#rsub").textContent = `${cl} · ${d.pool_size} players in cluster`;
  if (d.status === "failed") {
    track.innerHTML = `<div class="empty-state"><h3>No candidates found</h3><p>${esc(d.message)}</p></div>`;
    notice(d.message, true); dots(0); return;
  }
  if (d.status === "relaxed") {
    const l = d.relax_log[d.relax_log.length - 1];
    notice(`Criteria relaxed automatically: max age ${l.max_age}, max value ${eur(l.max_value_eur)} (${d.relax_log.length - 1} rounds).`);
  }
  const top = `<article class="card target"><div class="hd"><div><small>Target player</small><div class="name">${esc(t.short_name)}</div></div>${ring(t.overall, "#fff")}</div>
    <div class="mid">${face(t.face, t.short_name)}<dl><dt>Age</dt><dd>${t.age}</dd><dt>Value</dt><dd>${eur(t.value_eur)}</dd><dt>Pos</dt><dd>${esc(t.primary_position)}</dd><dt>Club</dt><dd style="font-size:13px">${esc(t.club_name)}</dd></dl></div>
    <div class="sec"><h3>Attribute profile</h3>${radar(d.axes, t.attrs)}<p class="legend">Six attributes that stand out most versus the position average.</p></div></article>`;
  const cards = d.candidates.map((c, i) => {
    const s = (c.similarity * 100).toFixed(1);
    const tag = c.age < t.age ? "Younger than target" : c.potential - c.overall >= 5 ? "High potential" : "Like-for-like style";
    return `<article class="card cand ${i === 0 ? "top" : ""}"><div class="hd"><div><small>Candidate #${c.rank}</small><div class="name">${esc(c.short_name)}</div>
      <div class="sim ${c.similarity >= .9 ? "hi" : ""}">Similarity: ${s}%</div></div>${ring(c.overall, "var(--red)")}</div>
      <div class="mid">${face(c.face, c.short_name)}<dl><dt>Age</dt><dd>${c.age}</dd><dt>Value</dt><dd>${eur(c.value_eur)}</dd><dt>Pos</dt><dd>${esc(c.primary_position)}</dd><dt>Club</dt><dd style="font-size:13px">${esc(c.club_name)}</dd></dl></div>
      <span class="tag">${tag} · potential ${c.potential}</span>
      <div class="sec"><h3>Attribute comparison</h3>${bars(d.axes, c.attrs, t.attrs)}<p class="legend">Black marker = target value</p></div></article>`;
  }).join("");
  track.innerHTML = top + cards; track.scrollLeft = 0;
  dots(d.candidates.length + 1);
}
// ---- carousel
function dots(n) {
  $("#dots").innerHTML = Array.from({length: n}, (_, i) => `<button aria-label="Card ${i + 1}" ${i ? "" : 'aria-current="true"'}></button>`).join("");
  $("#dots").querySelectorAll("button").forEach((b, i) => b.onclick = () => $("#track").children[i]?.scrollIntoView({behavior: "smooth", inline: "start", block: "nearest"}));
}
const step = d => $("#track").scrollBy({left: d * ($("#track").firstElementChild?.offsetWidth + 20 || 300), behavior: "smooth"});
$("#prev").onclick = () => step(-1); $("#next").onclick = () => step(1);
$("#track").addEventListener("scroll", () => {
  const k = $("#track"), w = k.firstElementChild?.offsetWidth + 20 || 1, i = Math.round(k.scrollLeft / w);
  $("#dots").querySelectorAll("button").forEach((b, j) => j === i ? b.setAttribute("aria-current", "true") : b.removeAttribute("aria-current"));
});
syncOut();
