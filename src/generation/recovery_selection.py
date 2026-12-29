from pathlib import Path

def check_selection(rows, scope):
    rows = [row for row in rows if row["split"] == "calibration"]
    if len(rows) != 200 or len({r["source_id"] for r in rows}) != 200:
        raise ValueError("Calibration requires 200 unique sources")
    if scope == "first":
        ids = set((Path(__file__).resolve().parents[2] / "datasets/metadata/first_batch.txt").read_text().splitlines())
        rows = [r for r in rows if r["source_id"] in ids]
    n = {"first":10,"calibration":100}[scope]
    if any(sum(r["generator"]==g for r in rows)!=n for g in ["sdxl","pixart_alpha"]):
        raise ValueError("Wrong generator distribution")
    return rows
