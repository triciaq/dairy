"""
Dairy data cleaning pipeline — replicates emata library logic.
Handles: raw file parsing -> check file generation -> reviewed file processing -> output files
"""
import io
import re
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process as rfp

# ── Column name helpers ────────────────────────────────────────────────────────

PROFILE_COLS_RAW  = ["id", "surname", "given_name", "gender", "phone"]   # underscore variant
PROFILE_COLS_OUT  = ["id", "surname", "given name",  "gender", "phone"]  # space variant (output)

def _normalise_col(c):
    """Normalise a column name: strip, lower, collapse spaces."""
    return str(c).strip().lower().replace("_", " ")

def _find_col(df, *candidates):
    """Find first matching column from candidates (case-insensitive)."""
    norm = {_normalise_col(c): c for c in df.columns}
    for cand in candidates:
        key = _normalise_col(cand)
        if key in norm:
            return norm[key]
    return None

def _is_date_col(col):
    if hasattr(col, "strftime"):
        return True
    try:
        pd.to_datetime(str(col))
        return not str(col).strip().lower() in ("id","surname","given name","given_name","gender","phone","name")
    except Exception:
        return False

def _date_str(col):
    try:
        return pd.to_datetime(col).strftime("%Y-%m-%d")
    except Exception:
        return str(col)

# ── STEP 1: Parse raw file ─────────────────────────────────────────────────────

def parse_raw_file(path_or_bytes):
    """
    Read raw cooperative Excel file.
    Returns (new_df, old_df, date_cols_str, meta) where:
      - new_df  = rows without id  (new farmers)
      - old_df  = rows with id     (existing farmers)
      - date_cols_str = list of YYYY-MM-DD strings
      - meta    = {filename, new_count, old_count, date_range}
    Both dataframes have standardised columns:
      id | surname | given name | gender | phone | <date cols as YYYY-MM-DD strings>
    """
    if isinstance(path_or_bytes, (str,)):
        df = pd.read_excel(path_or_bytes, header=0)
    else:
        df = pd.read_excel(io.BytesIO(path_or_bytes), header=0)

    # Normalise column names for lookup
    rename = {}
    for col in df.columns:
        norm = _normalise_col(col)
        if norm in ("given name", "given_name"):
            rename[col] = "given name"
        elif norm == "id":
            rename[col] = "id"
        elif norm == "surname":
            rename[col] = "surname"
        elif norm == "gender":
            rename[col] = "gender"
        elif norm == "phone":
            rename[col] = "phone"
        elif _is_date_col(col):
            rename[col] = _date_str(col)
    df = df.rename(columns=rename)

    # Validate required columns
    required = {"surname"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"File missing required column(s): {missing}. "
            f"Expected: id | surname | given name | gender | phone | [date columns]"
        )

    # Add missing optional profile cols as empty
    for col in ["id", "given name", "gender", "phone"]:
        if col not in df.columns:
            df[col] = np.nan

    date_cols = sorted([c for c in df.columns if c not in {"id","surname","given name","gender","phone"} and re.match(r"\d{4}-\d{2}-\d{2}", str(c))])

    if not date_cols:
        raise ValueError(
            "No date columns found. Expected columns like '2026-04-01', '2026-04-02', etc."
        )

    keep = ["id", "surname", "given name", "gender", "phone"] + date_cols
    df = df[[c for c in keep if c in df.columns]].copy()

    # Fill gender default
    df["gender"] = df["gender"].fillna("male")

    # Split on id presence
    new_df = df[df["id"].isna()].copy().reset_index(drop=True)
    old_df = df[df["id"].notna()].copy().reset_index(drop=True)

    # Build full_name for new farmers (used in matching)
    new_df["_full_name"] = (
        new_df["surname"].fillna("").astype(str).str.strip()
        + " " + new_df["given name"].fillna("").astype(str).str.strip()
    ).str.strip().str.title()

    old_df["_full_name"] = (
        old_df["surname"].fillna("").astype(str).str.strip()
        + " " + old_df["given name"].fillna("").astype(str).str.strip()
    ).str.strip().str.title()

    return new_df, old_df, date_cols, {
        "new_count": len(new_df),
        "old_count": len(old_df),
        "date_range": [date_cols[0], date_cols[-1]],
        "date_cols": date_cols,
    }

# ── STEP 2: Generate check file ────────────────────────────────────────────────

def _fuzzy_match_all(query, choices, threshold=40):
    """Return (best_match, all_matches_above_threshold)."""
    if not choices or not query:
        return "", []
    results = rfp.extract(query, choices, scorer=fuzz.token_sort_ratio, limit=10)
    above = [(r[0], r[1]) for r in results if r[1] >= threshold]
    if not above:
        return "", []
    best = above[0][0]
    return best, [r[0] for r in above]

def generate_check_file(new_df, old_df):
    """
    Replicate generate_new_dairy_profile_check_file().
    Returns DataFrame with columns matching the emata check file format.
    """
    existing_names = old_df["_full_name"].dropna().tolist()
    existing_names = [n for n in existing_names if n.strip()]

    rows = []
    for _, row in new_df.iterrows():
        name = row.get("_full_name", "") or ""
        best, all_matches = _fuzzy_match_all(name, existing_names, threshold=40)

        rows.append({
            "New profile": name,
            "All matches from existing profiles": ", ".join(all_matches),
            "Best Match from existing profiles": best,
            "correct_match": "",
            "Full Names / Name correction": "",
            "Comments": "",
            "All existing profiles": "",
        })

    check_df = pd.DataFrame(rows)

    # Fill "All existing profiles" column with existing names (one per row)
    for i, name in enumerate(existing_names):
        if i < len(check_df):
            check_df.at[i, "All existing profiles"] = name
        else:
            check_df.loc[len(check_df)] = {
                "New profile": None,
                "All matches from existing profiles": "",
                "Best Match from existing profiles": "",
                "correct_match": "",
                "Full Names / Name correction": "",
                "Comments": "",
                "All existing profiles": name,
            }

    return check_df

# ── STEP 3: Process reviewed check file ───────────────────────────────────────

def process_reviewed(new_df, old_df, reviewed_df, date_cols):
    """
    Replicate process_dairy_duplicate_profiles().
    reviewed_df must have 'New profile' and 'correct_match' columns.

    Returns (updated_old_df, truly_new_df, stats_dict)
    """
    # Clean reviewed: drop rows where New profile is NaN
    rev = reviewed_df[reviewed_df["New profile"].notna()][
        ["New profile", "correct_match"]
    ].copy()

    # Where correct_match is blank/NaN -> treat as new farmer (use their own name)
    rev["correct_match"] = rev["correct_match"].fillna("").astype(str).str.strip()
    rev["New profile"] = rev["New profile"].astype(str).str.strip().str.title()
    rev["correct_match_norm"] = rev["correct_match"].str.title()

    # Build map: new_name_title -> correct_name_title
    # If correct_match is empty string -> new farmer
    match_map = {}
    for _, r in rev.iterrows():
        np_name = r["New profile"]
        cm = r["correct_match_norm"]
        match_map[np_name] = cm if cm else np_name  # blank = keep own name

    # Existing farmer names (title case) for lookup
    old_name_set = set(old_df["_full_name"].dropna().str.title())

    # Apply map to new_df
    new_df = new_df.copy()
    new_df["_mapped_name"] = new_df["_full_name"].apply(
        lambda n: match_map.get(n.title(), n.title()) if n else n
    )

    # Split: duplicates are those whose mapped name exists in old farmers
    is_dup = new_df["_mapped_name"].isin(old_name_set)
    duplicates = new_df[is_dup].copy()
    truly_new  = new_df[~is_dup].copy()

    # Merge duplicate delivery data into old_df
    updated_old = old_df.copy()
    for _, dup_row in duplicates.iterrows():
        target_name = dup_row["_mapped_name"]
        mask = updated_old["_full_name"].str.title() == target_name
        if mask.any():
            idx = updated_old[mask].index[0]
            for dc in date_cols:
                if dc in updated_old.columns and dc in dup_row.index:
                    old_val = updated_old.at[idx, dc]
                    new_val = dup_row[dc]
                    if (pd.isna(old_val) or old_val == 0) and not pd.isna(new_val) and new_val > 0:
                        updated_old.at[idx, dc] = new_val

    # ── Finalise truly_new ──
    # Use _mapped_name to set surname / given name correctly
    def _split(full):
        parts = str(full or "").strip().split(None, 1)
        return parts[0].title() if parts else "", parts[1].title() if len(parts) > 1 else ""

    truly_new["surname"]    = truly_new["_mapped_name"].apply(lambda n: _split(n)[0])
    truly_new["given name"] = truly_new["_mapped_name"].apply(lambda n: _split(n)[1])
    truly_new["id"]         = np.nan
    truly_new["gender"]     = truly_new["gender"].fillna("male")

    # Keep only standard columns
    out_cols = ["id", "surname", "given name", "gender", "phone"] + date_cols
    truly_new = truly_new[[c for c in out_cols if c in truly_new.columns]].sort_values("surname").reset_index(drop=True)

    # ── Finalise updated_old ──
    updated_old["surname"]    = updated_old["_full_name"].apply(lambda n: _split(n)[0])
    updated_old["given name"] = updated_old["_full_name"].apply(lambda n: _split(n)[1])
    out_cols_old = ["id", "surname", "given name", "gender", "phone"] + date_cols
    updated_old = updated_old[[c for c in out_cols_old if c in updated_old.columns]].sort_values("surname").reset_index(drop=True)

    stats = {
        "total_new_in_file":    len(new_df),
        "duplicates_merged":    len(duplicates),
        "truly_new":            len(truly_new),
        "old_profiles_updated": len(updated_old),
    }

    return updated_old, truly_new, stats

# ── Excel writer ───────────────────────────────────────────────────────────────

def df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df2 = df.replace([0.0], np.nan).copy()
    # Round numeric delivery cols
    date_like = [c for c in df2.columns if re.match(r"\d{4}-\d{2}-\d{2}", str(c))]
    for c in date_like:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        df2.to_excel(writer, index=False)
        wb = writer.book
        ws = writer.sheets["Sheet1"]
        # Header format
        hdr_fmt = wb.add_format({"bold": True, "bg_color": "#E1F5EE", "border": 1})
        for col_num, col_name in enumerate(df2.columns):
            ws.write(0, col_num, str(col_name), hdr_fmt)
        ws.freeze_panes(1, 5)  # freeze after phone col
    buf.seek(0)
    return buf.read()

def check_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False)
        wb = writer.book
        ws = writer.sheets["Sheet1"]
        hdr_fmt = wb.add_format({"bold": True, "bg_color": "#FAEEDA", "border": 1})
        fill_fmt = wb.add_format({"bg_color": "#FFF9F0", "border": 1})
        for col_num, col_name in enumerate(df.columns):
            ws.write(0, col_num, col_name, hdr_fmt)
            ws.set_column(col_num, col_num, 28)
        # Highlight the correct_match column
        cm_idx = df.columns.tolist().index("correct_match") if "correct_match" in df.columns else None
        if cm_idx is not None:
            for row_num in range(1, len(df) + 1):
                ws.write(row_num, cm_idx, "", fill_fmt)
    buf.seek(0)
    return buf.read()

