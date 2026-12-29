"""Select an execution window within the frozen cohort without changing its identity."""
from pathlib import Path
import os
def select_batch(rows):
    name=os.environ.get('SE_BATCH_IDS')
    if not name:return rows
    ids=Path(name).read_text().splitlines()
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Batch IDs must be nonempty and unique')
    selected=[row for row in rows if row['source_id'] in ids]
    if not selected:raise ValueError('no eligible entries for scheduled batch')
    return selected

