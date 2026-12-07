#!/usr/bin/env python3
"""Build multi-hospital eICU-CRD v2.0 Neurosurgery cohort with strict admission-baseline vs in-ICU split."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RAW_EICU = (Path(__file__).resolve().parents[1] / "data/raw/eicu/2.0")
GEM_PATH = (Path(__file__).resolve().parents[1] / "data/processed/ontologies/icd9_to_icd10_gem.json")
OUT_DIR = (Path(__file__).resolve().parents[1] / "data/processed/eicu_neuro")

NEURO_DX_PREFIXES = (
    "I60", "I61", "I62", "I671", "Q282", "S06", "S020", "S021",
    "C71", "C793", "D32", "D33", "D352", "G91", "G935", "G936",
    "G95", "M480", "M50", "M51",
)
NEURO_TEXT_RE = re.compile(
    r"\b(subarachnoid|intracerebral hemorrhage|intraparenchymal hemorrhage|subdural hematoma|"
    r"epidural hematoma|intraventricular hemorrhage|cerebral aneurysm|craniotomy|craniectomy|"
    r"traumatic brain injury|head trauma|brain tumor|glioblastoma|glioma|meningioma|"
    r"pituitary adenoma|brain metastasis|hydrocephalus|ventriculostomy|cerebral edema|"
    r"brain herniation|spinal cord injury|spinal stenosis|cervical laminectomy)\b",
    re.IGNORECASE,
)


def parse_age(s: str) -> int | None:
    s = (s or "").strip()
    if not s:
        return None
    if s.startswith(">"):
        return 90
    try:
        return int(float(s))
    except ValueError:
        return None


def parse_eicu_codes(raw_code: str, i9_to_i10: dict[str, list[str]]) -> tuple[set[str], set[str]]:
    """Parse eICU icd9code field which often contains '414.00, I25.10' (ICD-9 and/or ICD-10)."""
    full_codes: set[str] = set()
    c3_codes: set[str] = set()
    for tok in re.split(r"[,;\s]+", (raw_code or "").strip()):
        tok = tok.strip().replace(".", "").upper()
        if not tok:
            continue
        if tok[0].isalpha() and tok[0] not in {"V", "E"} or (len(tok) >= 3 and tok[0] in {"V", "E"} and tok[1].isdigit() and len(tok) <= 7 and any(ch.isalpha() for ch in tok[1:])):
            # Looks like ICD-10
            full_codes.add(tok)
            c3_codes.add(tok[:3])
        else:
            # Treat as ICD-9 and map via GEMs
            mapped = i9_to_i10.get(tok, [])
            for m10 in mapped:
                full_codes.add(m10)
                c3_codes.add(m10[:3])
    return full_codes, c3_codes


def is_neuro_icd10(code: str) -> bool:
    return any(code.startswith(p) for p in NEURO_DX_PREFIXES)


def assign_hospital_split(hospital_id: str) -> str:
    # Hospital-disjoint split for genuine multi-center OOD generalization (70/15/15 by hospital)
    h = int(hashlib.sha256(f"graphbrain_eicu_hosp_v1:{hospital_id}".encode()).hexdigest()[:8], 16)
    bucket = h % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "locked_test"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gem = json.load(GEM_PATH.open("r", encoding="utf-8"))
    i9_to_i10: dict[str, list[str]] = gem["icd9_to_icd10_full"]

    # 1. Load hospitals
    hospitals: dict[str, dict] = {}
    with gzip.open(RAW_EICU / "hospital.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hospitals[row["hospitalid"]] = {
                "numbedscategory": row["numbedscategory"],
                "teachingstatus": row["teachingstatus"],
                "region": row["region"],
            }

    # 2. Load patients (all ICU stays)
    stays: dict[str, dict] = {}
    neuro_icu_stays: set[str] = set()
    dx_text_neuro_stays: set[str] = set()
    with gzip.open(RAW_EICU / "patient.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            unittype = (row["unittype"] or "").strip()
            admit_dx = (row["apacheadmissiondx"] or "").strip()
            if "neuro" in unittype.lower():
                neuro_icu_stays.add(sid)
            if NEURO_TEXT_RE.search(admit_dx):
                dx_text_neuro_stays.add(sid)
            stays[sid] = {
                "patientunitstayid": sid,
                "uniquepid": row["uniquepid"],
                "hospitalid": row["hospitalid"],
                "unittype": unittype,
                "apacheadmissiondx": admit_dx,
                "age": parse_age(row["age"]),
                "gender": row["gender"],
                "ethnicity": row["ethnicity"],
                "hospitaldischargestatus": row["hospitaldischargestatus"],
                "unitdischargestatus": row["unitdischargestatus"],
                "icu_los_days": round(float(row["unitdischargeoffset"]) / 1440.0, 3) if row["unitdischargeoffset"] else None,
                "hosp_los_days": round((float(row["hospitaldischargeoffset"]) - float(row["hospitaladmitoffset"])) / 1440.0, 3)
                if (row["hospitaldischargeoffset"] and row["hospitaladmitoffset"]) else None,
            }

    # 3. Scan diagnosis.csv.gz to identify neurosurgical diagnosis stays and split baseline (<=1440 min) vs in-ICU (>1440 min)
    stay_dx_baseline: dict[str, list[str]] = defaultdict(list)
    stay_dx_course: dict[str, list[str]] = defaultdict(list)
    stay_icd10_full: dict[str, set[str]] = defaultdict(set)
    stay_icd10_3char: dict[str, set[str]] = defaultdict(set)
    neuro_icd_stays: set[str] = set()

    with gzip.open(RAW_EICU / "diagnosis.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            dstr = (row["diagnosisstring"] or "").strip()
            offset = int(float(row["diagnosisoffset"])) if row["diagnosisoffset"] else 0
            f_codes, c3_codes = parse_eicu_codes(row["icd9code"], i9_to_i10)
            if any(is_neuro_icd10(c) for c in f_codes) or NEURO_TEXT_RE.search(dstr):
                neuro_icd_stays.add(sid)
            # We only store text/codes for candidate stays after first pass or store compactly if neuro
            # Better: filter in two fast steps? No, diagnosis is only 33MB, keep neuro candidates directly:
            if sid in neuro_icu_stays or sid in dx_text_neuro_stays or sid in neuro_icd_stays:
                stay_icd10_full[sid].update(f_codes)
                stay_icd10_3char[sid].update(c3_codes)
                if offset <= 1440:
                    if dstr and dstr not in stay_dx_baseline[sid]:
                        stay_dx_baseline[sid].append(dstr)
                else:
                    if dstr and dstr not in stay_dx_course[sid]:
                        stay_dx_course[sid].append(dstr)

    # Re-scan diagnosis for stays discovered mid-file so earlier rows for those stays aren't missed
    selected_stays = neuro_icu_stays | dx_text_neuro_stays | neuro_icd_stays
    stay_dx_baseline.clear()
    stay_dx_course.clear()
    stay_icd10_full.clear()
    stay_icd10_3char.clear()
    with gzip.open(RAW_EICU / "diagnosis.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            if sid not in selected_stays:
                continue
            dstr = (row["diagnosisstring"] or "").strip()
            offset = int(float(row["diagnosisoffset"])) if row["diagnosisoffset"] else 0
            f_codes, c3_codes = parse_eicu_codes(row["icd9code"], i9_to_i10)
            stay_icd10_full[sid].update(f_codes)
            stay_icd10_3char[sid].update(c3_codes)
            if offset <= 1440:
                if dstr and dstr not in stay_dx_baseline[sid]:
                    stay_dx_baseline[sid].append(dstr)
            else:
                if dstr and dstr not in stay_dx_course[sid]:
                    stay_dx_course[sid].append(dstr)

    # 4. Collect admissionDx, pastHistory, admissionDrug, note, treatment for selected_stays
    stay_admit_dx: dict[str, list[str]] = defaultdict(list)
    with gzip.open(RAW_EICU / "admissionDx.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            if sid not in selected_stays:
                continue
            txt = (row["admitdxpath"] or row["admitdxtext"] or "").strip()
            if txt and txt not in stay_admit_dx[sid]:
                stay_admit_dx[sid].append(txt)

    stay_pmh: dict[str, list[str]] = defaultdict(list)
    with gzip.open(RAW_EICU / "pastHistory.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            if sid not in selected_stays:
                continue
            txt = (row["pasthistorypath"] or row["pasthistoryvaluetext"] or "").strip()
            if txt and txt not in stay_pmh[sid]:
                stay_pmh[sid].append(txt)

    stay_meds: dict[str, list[str]] = defaultdict(list)
    with gzip.open(RAW_EICU / "admissionDrug.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            if sid not in selected_stays:
                continue
            drug = (row["drugname"] or "").strip()
            if drug and drug not in stay_meds[sid]:
                stay_meds[sid].append(drug)

    stay_notes_base: dict[str, list[str]] = defaultdict(list)
    stay_notes_course: dict[str, list[str]] = defaultdict(list)
    with gzip.open(RAW_EICU / "note.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            if sid not in selected_stays:
                continue
            offset = int(float(row["noteoffset"])) if row["noteoffset"] else 0
            npath = (row["notepath"] or "").strip()
            nval = (row["notetext"] or row["notevalue"] or "").strip()
            entry = f"{npath}: {nval}" if nval and nval != npath else npath
            if not entry:
                continue
            target = stay_notes_base[sid] if offset <= 1440 else stay_notes_course[sid]
            if len(target) < 80 and entry not in target:
                target.append(entry)

    stay_tx_course: dict[str, list[str]] = defaultdict(list)
    with gzip.open(RAW_EICU / "treatment.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"]
            if sid not in selected_stays:
                continue
            tstr = (row["treatmentstring"] or "").strip()
            if tstr and len(stay_tx_course[sid]) < 100 and tstr not in stay_tx_course[sid]:
                stay_tx_course[sid].append(tstr)

    # 5. Write hospital-disjoint splits
    split_files = {
        "train": (OUT_DIR / "train.jsonl").open("w", encoding="utf-8"),
        "val": (OUT_DIR / "val.jsonl").open("w", encoding="utf-8"),
        "locked_test": (OUT_DIR / "locked_test.jsonl").open("w", encoding="utf-8"),
    }
    stats = Counter()
    split_hospitals: dict[str, set[str]] = defaultdict(set)
    unit_counter = Counter()

    for sid in sorted(selected_stays):
        st = stays[sid]
        hid = st["hospitalid"]
        hosp = hospitals.get(hid, {})
        stratum = "NEURO_ICU" if sid in neuro_icu_stays else "NEURO_DX_OTHER_ICU"
        split = assign_hospital_split(hid)
        split_hospitals[split].add(hid)
        unit_counter[st["unittype"]] += 1

        base_parts = []
        if st["apacheadmissiondx"]:
            base_parts.append(f"## apache_admission_dx\n{st['apacheadmissiondx']}")
        if stay_admit_dx[sid]:
            base_parts.append("## admission_dx\n" + "\n".join(stay_admit_dx[sid][:40]))
        if stay_pmh[sid]:
            base_parts.append("## past_medical_history\n" + "\n".join(stay_pmh[sid][:60]))
        if stay_meds[sid]:
            base_parts.append("## medications_on_admission\n" + "\n".join(stay_meds[sid][:50]))
        if stay_dx_baseline[sid]:
            base_parts.append("## baseline_diagnoses_24h\n" + "\n".join(stay_dx_baseline[sid][:50]))
        if stay_notes_base[sid]:
            base_parts.append("## baseline_notes_24h\n" + "\n".join(stay_notes_base[sid][:40]))
        baseline_text = "\n\n".join(base_parts)

        course_parts = []
        if stay_dx_course[sid]:
            course_parts.append("## inpatient_diagnoses_post24h\n" + "\n".join(stay_dx_course[sid][:60]))
        if stay_notes_course[sid]:
            course_parts.append("## inpatient_notes_post24h\n" + "\n".join(stay_notes_course[sid][:40]))
        if stay_tx_course[sid]:
            course_parts.append("## inpatient_treatments\n" + "\n".join(stay_tx_course[sid][:60]))
        course_text = "\n\n".join(course_parts)

        if not baseline_text:
            stats["skipped_empty_baseline"] += 1
            continue

        expire = 1 if (st["hospitaldischargestatus"] or "").lower() == "expired" else 0
        record = {
            "source": "eicu_crd_2.0",
            "note_id": f"eicu_{sid}",
            "subject_id": st["uniquepid"],
            "hadm_id": sid,
            "hospital_id": hid,
            "hospital_meta": hosp,
            "split": split,
            "stratum": stratum,
            "unit_type": st["unittype"],
            "demographics": {
                "age": st["age"],
                "gender": st["gender"],
                "race": st["ethnicity"],
            },
            "outcomes": {
                "hospital_expire_flag": expire,
                "los_days": st["hosp_los_days"],
                "icu_flag": 1,
                "icu_los_days": st["icu_los_days"],
            },
            "billed_icd10_3char": sorted(stay_icd10_3char[sid]),
            "billed_icd10_full": sorted(stay_icd10_full[sid]),
            "baseline_text": baseline_text,
            "course_text": course_text,
        }
        split_files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
        stats["total_records"] += 1
        stats[f"stratum_{stratum}"] += 1
        stats[f"split_{split}"] += 1
        if expire:
            stats[f"deaths_{stratum}"] += 1

    for f in split_files.values():
        f.close()

    overlap_tv = len(split_hospitals["train"] & split_hospitals["val"])
    overlap_tt = len(split_hospitals["train"] & split_hospitals["locked_test"])
    overlap_vt = len(split_hospitals["val"] & split_hospitals["locked_test"])
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0

    summary = {
        "counts": dict(stats),
        "unique_hospitals_per_split": {k: len(v) for k, v in split_hospitals.items()},
        "total_unique_hospitals": len(split_hospitals["train"] | split_hospitals["val"] | split_hospitals["locked_test"]),
        "hospital_overlap_check": {"train_val": overlap_tv, "train_test": overlap_tt, "val_test": overlap_vt},
        "top_unit_types": unit_counter.most_common(10),
    }
    (OUT_DIR / "cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
