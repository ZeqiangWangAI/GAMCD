#!/usr/bin/env python3
"""Attach MIMIC-IV head/spine neuroimaging radiology reports to mimic_neuro splits without target leakage.
  - Baseline imaging: charttime <= admittime + 24h (appended to baseline_text)
  - Follow-up imaging: charttime > admittime + 24h (appended to course_text)
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

RAW_NOTE = (Path(__file__).resolve().parents[1] / "data/raw/mimic-iv-note/2.2/note")
COHORT_DIR = (Path(__file__).resolve().parents[1] / "data/processed/mimic_neuro")

NEURO_RAD_RE = re.compile(
    r"\b(head|brain|cta head|ct head|mri brain|mr brain|mra head|intracranial|"
    r"c-spine|cervical spine|t-spine|thoracic spine|l-spine|lumbar spine|"
    r"spine|skull|carotid|cerebral|pituitary|sella|orbit)\b",
    re.IGNORECASE,
)
IMPRESSION_RE = re.compile(r"(?is)(IMPRESSION\s*:.*)")


def parse_dt(s: str) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def compact_rad_text(text: str, max_chars: int = 1600) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    m = IMPRESSION_RE.search(text)
    if m and len(m.group(1)) <= max_chars:
        head_budget = max_chars - len(m.group(1)) - 20
        if head_budget > 200:
            return text[:head_budget].strip() + "\n...\n" + m.group(1).strip()
        return m.group(1).strip()[:max_chars]
    return text[:max_chars]


def main() -> None:
    rad_path = RAW_NOTE / "radiology.csv.gz"
    rad_det_path = RAW_NOTE / "radiology_detail.csv.gz"
    assert rad_path.exists() and rad_det_path.exists(), "radiology files missing"

    # 1. Collect target hadm_ids and admittimes from all splits
    hadm_admit: dict[str, datetime | None] = {}
    for split in ("train", "val", "locked_test"):
        with (COHORT_DIR / f"{split}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                hadm_admit[r["hadm_id"]] = parse_dt(r.get("admittime") or "")
    print(f"[attach_radiology] target hadm_ids={len(hadm_admit)}", flush=True)

    # 2. Load exam names from radiology_detail.csv.gz to identify neuro/spine imaging
    neuro_note_ids: set[str] = set()
    note_exam_name: dict[str, str] = {}
    with gzip.open(rad_det_path, "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            if row["field_name"] == "exam_name":
                val = (row["field_value"] or "").strip()
                if NEURO_RAD_RE.search(val):
                    nid = row["note_id"]
                    neuro_note_ids.add(nid)
                    note_exam_name[nid] = val
    print(f"[attach_radiology] neuro/spine exam note_ids in detail={len(neuro_note_ids)}", flush=True)

    # 3. Stream radiology.csv.gz and bucket into baseline (<= admittime + 24h) vs course (> 24h)
    base_rads: dict[str, list[tuple[str, str]]] = defaultdict(list)
    course_rads: dict[str, list[tuple[str, str]]] = defaultdict(list)
    rad_stats = Counter()

    with gzip.open(rad_path, "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            if not hid or hid not in hadm_admit:
                continue
            nid = row["note_id"]
            txt = row["text"] or ""
            is_neuro = (nid in neuro_note_ids) or bool(NEURO_RAD_RE.search(txt[:400]))
            if not is_neuro:
                continue
            admit_dt = hadm_admit[hid]
            chart_dt = parse_dt(row["charttime"] or "")
            exam = note_exam_name.get(nid, "Neuro Imaging")
            snippet = f"[{exam} | {row['charttime']}]\n{compact_rad_text(txt)}"
            if admit_dt and chart_dt and chart_dt <= admit_dt + timedelta(hours=24):
                if len(base_rads[hid]) < 3:
                    base_rads[hid].append((row["charttime"] or "", snippet))
                    rad_stats["baseline_neuro_reports"] += 1
            else:
                if len(course_rads[hid]) < 4:
                    course_rads[hid].append((row["charttime"] or "", snippet))
                    rad_stats["course_neuro_reports"] += 1

    # 4. Write updated splits atomically
    for split in ("train", "val", "locked_test"):
        src = COHORT_DIR / f"{split}.jsonl"
        tmp = COHORT_DIR / f"{split}.jsonl.tmp"
        with src.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
            for line in fin:
                r = json.loads(line)
                hid = r["hadm_id"]
                b_items = [x[1] for x in sorted(base_rads.get(hid, []))]
                c_items = [x[1] for x in sorted(course_rads.get(hid, []))]
                if b_items:
                    r["baseline_text"] = r["baseline_text"] + "\n\n## admission_neuroimaging_24h\n" + "\n\n".join(b_items)
                    r["has_baseline_neuroimaging"] = 1
                    rad_stats[f"{split}_with_baseline_rad"] += 1
                else:
                    r["has_baseline_neuroimaging"] = 0
                if c_items:
                    r["course_text"] = (r.get("course_text") or "") + "\n\n## followup_neuroimaging\n" + "\n\n".join(c_items)
                    r["has_followup_neuroimaging"] = 1
                    rad_stats[f"{split}_with_followup_rad"] += 1
                else:
                    r["has_followup_neuroimaging"] = 0
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(src)

    (COHORT_DIR / "radiology_attach_summary.json").write_text(json.dumps(dict(rad_stats), indent=2), encoding="utf-8")
    print(json.dumps(dict(rad_stats), indent=2), flush=True)


if __name__ == "__main__":
    main()
