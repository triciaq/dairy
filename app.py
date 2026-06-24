import io, os, uuid, json, re
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_file, render_template, session

from pipeline import (
    parse_raw_file, generate_check_file,
    process_reviewed, df_to_excel_bytes, check_to_excel_bytes,
)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "emata-dairy-2026-ro")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

STORE: dict[str, dict] = {}

def S():
    sid = session.get("sid")
    if not sid or sid not in STORE:
        sid = str(uuid.uuid4())
        session["sid"] = sid
        STORE[sid] = {}
    return STORE[sid]

def now_str():
    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

def safe(v):
    if v is None: return None
    if isinstance(v, float) and np.isnan(v): return None
    return v

def df_preview(df, date_cols):
    rows = []
    for _, r in df.iterrows():
        total = sum(float(r[c]) for c in date_cols if c in r.index and not pd.isna(r[c]) and r[c] != 0)
        days  = sum(1 for c in date_cols if c in r.index and not pd.isna(r[c]) and r[c] != 0)
        rows.append({
            "surname":    safe(r.get("surname")),
            "given name": safe(r.get("given name")),
            "gender":     safe(r.get("gender")),
            "phone":      safe(r.get("phone")),
            "total_L":    round(total, 1),
            "days":       days,
        })
    return rows

def delivery_series(df, date_cols):
    """Return list of {name, dates:[], values:[]} for charting."""
    series = []
    for _, r in df.iterrows():
        name = " ".join(filter(None, [str(r.get("surname","") or ""), str(r.get("given name","") or "")])).strip()
        vals = [float(r[c]) if c in r.index and not pd.isna(r[c]) else 0 for c in date_cols]
        series.append({"name": name, "dates": date_cols, "values": vals})
    return series

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/upload", methods=["POST"])
def api_upload():
    s = S()
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".xlsx"):
        return jsonify({"error": "Only .xlsx files are supported"}), 400
    raw = f.read()
    try:
        new_df, old_df, date_cols, meta = parse_raw_file(raw)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    s.clear()
    s["filename"]  = f.filename
    s["new_df"]    = new_df.to_json(orient="records", date_format="iso")
    s["old_df"]    = old_df.to_json(orient="records", date_format="iso")
    s["date_cols"] = date_cols
    s["step"]      = "uploaded"

    return jsonify({
        "status": "ok", "filename": f.filename,
        "new_count": meta["new_count"], "old_count": meta["old_count"],
        "date_range": meta["date_range"],
        "new_profiles": df_preview(new_df, date_cols),
        "old_profiles": [{"id": safe(r.get("id")), "surname": safe(r.get("surname")), "given name": safe(r.get("given name"))} for _, r in old_df.iterrows()],
    })

@app.route("/api/generate-check", methods=["POST"])
def api_generate_check():
    s = S()
    if s.get("step") not in ("uploaded", "check_generated"):
        return jsonify({"error": "Upload a file first"}), 400
    new_df = pd.read_json(io.StringIO(s["new_df"]), orient="records")
    old_df = pd.read_json(io.StringIO(s["old_df"]), orient="records")
    date_cols = s["date_cols"]
    for df in (new_df, old_df):
        if "_full_name" not in df.columns:
            df["_full_name"] = (df["surname"].fillna("").astype(str).str.strip() + " " + df.get("given name", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()).str.strip().str.title()

    check_df = generate_check_file(new_df, old_df)
    stem = Path(s["filename"]).stem
    check_fname = f"{stem}_NewFarmerscheck_{now_str()}.xlsx"
    (OUTPUT_DIR / check_fname).write_bytes(check_to_excel_bytes(check_df))

    s["check_fname"] = check_fname
    s["check_df"]    = check_df.to_json(orient="records")
    s["step"]        = "check_generated"

    # Build chart data for each new profile vs its best match in old farmers
    chart_data = []
    for row in check_df[check_df["New profile"].notna()].to_dict(orient="records"):
        new_name  = row.get("New profile", "")
        best_name = row.get("Best Match from existing profiles", "")
        # new farmer series
        nf_row = new_df[new_df["_full_name"].str.title() == str(new_name).title()]
        of_row = old_df[old_df["_full_name"].str.title() == str(best_name).title()] if best_name else pd.DataFrame()
        new_vals = [float(nf_row.iloc[0][c]) if not nf_row.empty and c in nf_row.columns and not pd.isna(nf_row.iloc[0][c]) else 0 for c in date_cols]
        old_vals = [float(of_row.iloc[0][c]) if not of_row.empty and c in of_row.columns and not pd.isna(of_row.iloc[0][c]) else 0 for c in date_cols]
        chart_data.append({
            "new_name":  new_name,
            "best_name": best_name,
            "dates":     date_cols,
            "new_vals":  new_vals,
            "old_vals":  old_vals,
            "all_matches": row.get("All matches from existing profiles", ""),
        })

    rows = check_df[check_df["New profile"].notna()].replace({np.nan: None}).to_dict(orient="records")
    return jsonify({"status": "ok", "check_filename": check_fname, "rows": rows, "chart_data": chart_data})

@app.route("/api/submit-review", methods=["POST"])
def api_submit_review():
    s = S()
    if s.get("step") not in ("check_generated", "processed"):
        return jsonify({"error": "Generate check file first"}), 400
    data = request.get_json(force=True) or {}
    return _run(s, pd.DataFrame(data.get("rows", [])))

@app.route("/api/upload-reviewed", methods=["POST"])
def api_upload_reviewed():
    s = S()
    if s.get("step") not in ("check_generated", "processed"):
        return jsonify({"error": "Generate check file first"}), 400
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    try:
        reviewed_df = pd.read_excel(request.files["file"])
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    if "New profile" not in reviewed_df.columns:
        return jsonify({"error": "File must have a 'New profile' column"}), 400
    return _run(s, reviewed_df)

def _run(s, reviewed_df):
    new_df    = pd.read_json(io.StringIO(s["new_df"]), orient="records")
    old_df    = pd.read_json(io.StringIO(s["old_df"]), orient="records")
    date_cols = s["date_cols"]
    for df in (new_df, old_df):
        if "_full_name" not in df.columns:
            df["_full_name"] = (df["surname"].fillna("").astype(str).str.strip() + " " + df.get("given name", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()).str.strip().str.title()
        for dc in date_cols:
            if dc in df.columns:
                df[dc] = pd.to_numeric(df[dc], errors="coerce")
    try:
        updated_old, truly_new, stats = process_reviewed(new_df, old_df, reviewed_df, date_cols)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    stem = Path(s["filename"]).stem
    ts   = now_str()
    nf   = f"{stem}_NewFarmers_{ts}.xlsx"
    of   = f"{stem}_OldFarmers_{ts}.xlsx"
    (OUTPUT_DIR / nf).write_bytes(df_to_excel_bytes(truly_new))
    (OUTPUT_DIR / of).write_bytes(df_to_excel_bytes(updated_old))

    s.update({"new_fname": nf, "old_fname": of, "stats": stats, "step": "processed"})

    log = [
        f"Processing {stats['total_new_in_file']} 'new' profiles",
        f"{stats['duplicates_merged']} duplicate profiles found and merged",
        f"{stats['truly_new']} new profiles generated",
        f"{stats['old_profiles_updated']} old profiles updated",
        f"{stats['truly_new']} new profiles will be created",
    ]
    return jsonify({
        "status": "ok", "stats": stats, "log": log,
        "new_filename": nf, "old_filename": of,
        "new_farmers_preview": df_preview(truly_new, date_cols),
        "old_farmers_preview": df_preview(updated_old, date_cols),
    })

@app.route("/api/download/<filename>")
def api_download(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        return jsonify({"error": "File not found"}), 404
    return send_file(str(path.resolve()), as_attachment=True, download_name=filename)

@app.route("/api/status")
def api_status():
    s = S()
    return jsonify({"step": s.get("step","none"), "filename": s.get("filename"), "stats": s.get("stats")})

@app.route("/api/reset", methods=["POST"])
def api_reset():
    S().clear()
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print(f"\n  Emata Dairy Pipeline → http://localhost:{port}\n")
    app.run(debug=False, host="0.0.0.0", port=port)
