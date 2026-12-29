"""Aplikasi web Flask untuk sistem rekomendasi scouting (DGMM + KBF).
Jalankan dari root proyek:  python -m app.app   (atau: flask --app app.app run)
"""
import html
import re
import sys
import urllib.request
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.clustering import pretty_attr
from src.features import GK_ATTRS, NON_GK_ATTRS
from src.recommender import Recommender

app = Flask(__name__)
rec = Recommender()
N_AXES = 6
FACE_CACHE_DIR = config.CACHE_DIR / "faces"
_FACE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://sofifa.com/",
}
_FACE_URLS = dict(zip(rec.players["player_id"].astype(int), rec.players["player_face_url"]))
_PLAYER_NAMES = dict(zip(rec.players["player_id"].astype(int), rec.players["short_name"]))


def _num(v):
    return None if v is None or v != v else (v.item() if hasattr(v, "item") else v)


def _placeholder_face_svg(name):
    parts = [p.strip(".") for p in str(name or "").split() if p.strip(".")]
    initials = "".join(p[0].upper() for p in parts[:2]) or "?"
    safe = html.escape(initials)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">'
        '<rect width="120" height="120" fill="#f3e6e7"/>'
        '<text x="60" y="66" text-anchor="middle" dominant-baseline="middle" '
        'font-family="Inter,Arial,sans-serif" font-size="40" font-weight="700" fill="#8b1822">'
        f"{safe}</text></svg>"
    ).encode("utf-8")


def _player_extra(pid):
    row = rec.players[rec.players["player_id"] == pid].iloc[0]
    return {"face": f"/api/face/{int(pid)}?v=2", "nationality": row["nationality_name"],
            "foot": row["preferred_foot"], "league": row["league_name"],
            "height_cm": _num(row["height_cm"])}


def _axes(target_id):
    """6 atribut yang paling menonjol pada target dibanding rata-rata posisinya."""
    g, _ = rec._loc[target_id]
    G = rec.groups[g]
    attrs = GK_ATTRS if g == "GK" else NON_GK_ATTRS
    t = G[G["player_id"] == target_id].iloc[0]
    diff = {a: t[a] - G[a].mean() for a in attrs}
    top = sorted(diff, key=diff.get, reverse=True)[:N_AXES]
    return g, top


@app.get("/")
def index():
    positions = {g: [c for c in codes] for g, codes in config.POSITION_GROUPS.items()}
    return render_template("index.html", positions=positions, cfg={
        "age_margin": config.DEFAULT_AGE_MARGIN, "value_factor": config.DEFAULT_VALUE_FACTOR,
        "top_n": config.TOP_N_OPTIONS, "min_chars": config.SEARCH_MIN_CHARS})


def _fetch_face(url):
    """Unduh gambar wajah dari URL SoFIFA; kembalikan (bytes, content_type) atau (None, None)."""
    try:
        req = urllib.request.Request(url, headers=_FACE_HEADERS)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = resp.read()
            ctype = resp.headers.get_content_type() or "image/png"
        if data and ctype.startswith("image/"):
            return data, ctype
    except Exception:
        pass
    return None, None


def _save_face_cache(path, data):
    try:
        FACE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError:
        pass


@app.get("/api/face/<int:pid>")
def player_face(pid):
    if pid not in _FACE_URLS:
        return ("", 404)
    small = request.args.get("size") == "sm"
    hq_path = FACE_CACHE_DIR / f"{pid}_hq.png"
    legacy_path = FACE_CACHE_DIR / f"{pid}.png"

    if hq_path.is_file() and hq_path.stat().st_size > 0:
        return Response(
            hq_path.read_bytes(),
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    if small and legacy_path.is_file() and legacy_path.stat().st_size > 0:
        return Response(
            legacy_path.read_bytes(),
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    url = _FACE_URLS[pid]
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        if not small:
            for sz in (360, 240):
                hq_url = re.sub(r"_\d+(\.\w+)$", f"_{sz}\\1", url)
                if hq_url != url:
                    data, ctype = _fetch_face(hq_url)
                    if data:
                        _save_face_cache(hq_path, data)
                        return Response(
                            data,
                            mimetype=ctype,
                            headers={"Cache-Control": "public, max-age=86400"},
                        )

        if legacy_path.is_file() and legacy_path.stat().st_size > 0:
            return Response(
                legacy_path.read_bytes(),
                mimetype="image/png",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        data, ctype = _fetch_face(url)
        if data:
            _save_face_cache(legacy_path, data)
            return Response(
                data,
                mimetype=ctype,
                headers={"Cache-Control": "public, max-age=86400"},
            )

    if legacy_path.is_file() and legacy_path.stat().st_size > 0:
        return Response(
            legacy_path.read_bytes(),
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    return Response(
        _placeholder_face_svg(_PLAYER_NAMES.get(pid, "")),
        mimetype="image/svg+xml",
        headers={"Cache-Control": "public, max-age=300"},
    )


@app.get("/api/search")
def search():
    df = rec.search(request.args.get("q", ""))
    out = []
    for r in df.to_dict("records"):
        out.append({**{k: _num(v) for k, v in r.items()}, **_player_extra(int(r["player_id"]))})
    return jsonify(out)


@app.get("/api/player/<int:pid>")
def player(pid):
    if pid not in rec._loc:
        return jsonify({"error": "Pemain tidak ditemukan"}), 404
    g, i = rec._loc[pid]
    t = rec.groups[g].iloc[i]
    return jsonify({"player_id": pid, "short_name": t["short_name"], "club_name": t["club_name"],
                    "primary_position": t["primary_position"], "group": g, "age": _num(t["age"]),
                    "overall": _num(t["overall"]), "potential": _num(t["potential"]),
                    "value_eur": _num(t["value_eur"]), "wage_eur": _num(t["wage_eur"]),
                    "cluster_name": t["cluster_name"], **_player_extra(pid)})


@app.post("/api/recommend")
def recommend():
    b = request.get_json(force=True)
    pid = int(b["player_id"])
    r = rec.recommend(pid, position=b.get("position"), max_age=b.get("max_age"),
                      max_value_eur=b.get("max_value_eur"), top_n=int(b.get("top_n", 5)))
    if r.status == "not_found":
        return jsonify({"status": "not_found", "message": r.message}), 404
    relax = bool(b.get("relax", True))
    if r.status == "relaxed" and not relax:
        r.status = "failed"
        r.message = ("Tidak ada kandidat yang memenuhi kriteria awal. Aktifkan relaksasi KBF "
                     "otomatis atau longgarkan batas usia/nilai pasar.")
        r.candidates = r.candidates.iloc[0:0]
    g, axes = _axes(pid)
    G = rec.groups[g].set_index("player_id")
    labels = [pretty_attr(a) for a in axes]
    tvals = [int(G.loc[pid, a]) for a in axes]
    cands = []
    for c in r.candidates.to_dict("records"):
        cid = int(c["player_id"])
        cands.append({**{k: _num(v) for k, v in c.items()}, **_player_extra(cid),
                      "attrs": [int(G.loc[cid, a]) for a in axes]})
    matched_count = int(r.relax_log[-1]["n_kandidat"]) if r.relax_log else 0
    return jsonify({"status": r.status, "message": r.message,
                    "target": {**{k: _num(v) for k, v in r.target.items()}, **_player_extra(pid),
                               "attrs": tvals, "group": g},
                    "axes": labels, "candidates": cands, "criteria": r.criteria,
                    "relax_log": r.relax_log, "pool_size": r.pool_size,
                    "matched_count": matched_count})


if __name__ == "__main__":
    app.run(debug=True)
