#!/usr/bin/env python3
"""Build leakage-free, patient-disjoint MIMIC-IV v2.2 Neurosurgery dual-stratum cohort."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

RAW_HOSP = (Path(__file__).resolve().parents[1] / "data/raw/mimiciv/2.2/hosp")
RAW_ICU = (Path(__file__).resolve().parents[1] / "data/raw/mimiciv/2.2/icu")
RAW_NOTE = (Path(__file__).resolve().parents[1] / "data/raw/mimic-iv-note/2.2/note")
GEM_PATH = (Path(__file__).resolve().parents[1] / "data/processed/ontologies/icd9_to_icd10_gem.json")
OUT_DIR = (Path(__file__).resolve().parents[1] / "data/processed/mimic_neuro")

# Core neurosurgical index conditions in ICD-10 (3-char or 4-char prefix)
NEURO_DX_PREFIXES = (
    "I60",   # Nontraumatic subarachnoid hemorrhage (aSAH)
    "I61",   # Nontraumatic intracerebral hemorrhage (ICH)
    "I62",   # Other/unspecified nontraumatic intracranial hemorrhage (SDH/EDH)
    "I671",  # Cerebral aneurysm, nonruptured
    "Q282",  # Arteriovenous malformation of cerebral vessels
    "S06",   # Intracranial injury (TBI)
    "S020",  # Fracture of vault of skull
    "S021",  # Fracture of base of skull
    "C71",   # Malignant neoplasm of brain (glioma etc.)
    "C793",  # Secondary malignant neoplasm of brain and cerebral meninges
    "D32",   # Benign neoplasm of meninges (meningioma)
    "D33",   # Benign neoplasm of brain and other parts of CNS
    "D352",  # Benign neoplasm of pituitary gland
    "G91",   # Hydrocephalus
    "G935",  # Compression of brain / herniation
    "G936",  # Cerebral edema
    "G95",   # Other diseases of spinal cord
    "M480",  # Spinal stenosis
    "M50",   # Cervical disc disorders
    "M51",   # Thoracic/lumbar intervertebral disc disorders
)

# Section splitting regexes tuned to MIMIC-IV discharge summary headings
SECTION_HEADERS = [
    ("chief_complaint", r"Chief Complaint\s*:"),
    ("major_procedure", r"Major Surgical or Invasive Procedure\s*:"),
    ("hpi", r"History of Present Illness\s*:"),
    ("pmh", r"Past Medical History\s*:"),
    ("social_history", r"Social History\s*:"),
    ("family_history", r"Family History\s*:"),
    ("physical_exam", r"Physical Exam\s*:"),
    ("pertinent_results", r"Pertinent Results\s*:"),
    ("brief_hospital_course", r"Brief Hospital Course\s*:"),
    ("medications_on_admission", r"Medications on Admission\s*:"),
    ("discharge_medications", r"Discharge Medications\s*:"),
    ("discharge_disposition", r"Discharge Disposition\s*:"),
    ("discharge_diagnosis", r"Discharge Diagnosis\s*:"),
    ("discharge_condition", r"Discharge Condition\s*:"),
    ("discharge_instructions", r"Discharge Instructions\s*:"),
    ("followup_instructions", r"Followup Instructions\s*:"),
]
SECTION_REGEX = re.compile(
    r"(?m)^\s*(" + "|".join(f"(?P<{k}>{pat})" for k, pat in SECTION_HEADERS) + r")"
)

BASELINE_SECTIONS = ("chief_complaint", "hpi", "pmh", "medications_on_admission")
COURSE_SECTIONS = ("major_procedure", "pertinent_results", "brief_hospital_course", "discharge_diagnosis")


def parse_dt(s: str) -> datetime | None:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def split_sections(text: str) -> dict[str, str]:
    matches = list(SECTION_REGEX.finditer(text))
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        sec_name = next(k for k, v in m.groupdict().items() if v is not None)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            # Keep first occurrence or concatenate cleanly if repeated
            sections[sec_name] = (sections[sec_name] + "\n" + body) if sec_name in sections else body
    return sections


def assign_split(subject_id: str) -> str:
    # Deterministic patient-disjoint 70/15/15 hash split (zero patient leakage)
    h = int(hashlib.sha256(f"graphbrain_neuro_v1:{subject_id}".encode()).hexdigest()[:8], 16)
    bucket = h % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "locked_test"


def is_neuro_dx(icd10_code: str) -> bool:
    return any(icd10_code.startswith(p) for p in NEURO_DX_PREFIXES)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gem = json.load(GEM_PATH.open("r", encoding="utf-8"))
    i9_to_i10_full: dict[str, list[str]] = gem["icd9_to_icd10_full"]

    # 1. Load patients
    patients: dict[str, dict] = {}
    with gzip.open(RAW_HOSP / "patients.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            patients[row["subject_id"]] = {
                "gender": row["gender"],
                "anchor_age": int(row["anchor_age"]),
                "anchor_year": int(row["anchor_year"]),
                "dod": row["dod"] or None,
            }

    # 2. Load admissions & compute 30-day unplanned readmission per subject
    admissions: dict[str, dict] = {}
    subj_adms: dict[str, list[tuple[datetime, str, datetime | None]]] = defaultdict(list)
    with gzip.open(RAW_HOSP / "admissions.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hadm_id = row["hadm_id"]
            admit_dt = parse_dt(row["admittime"])
            disch_dt = parse_dt(row["dischtime"])
            los_days = (disch_dt - admit_dt).total_seconds() / 86400.0 if (admit_dt and disch_dt) else None
            admissions[hadm_id] = {
                "subject_id": row["subject_id"],
                "hadm_id": hadm_id,
                "admittime": row["admittime"],
                "dischtime": row["dischtime"],
                "los_days": round(los_days, 3) if los_days is not None else None,
                "admission_type": row["admission_type"],
                "discharge_location": row["discharge_location"],
                "race": row["race"],
                "hospital_expire_flag": int(row["hospital_expire_flag"]),
                "deathtime": row["deathtime"] or None,
                "readmit_30d": 0,
            }
            if admit_dt:
                subj_adms[row["subject_id"]].append((admit_dt, hadm_id, disch_dt))

    for sid, items in subj_adms.items():
        items.sort(key=lambda x: x[0])
        for i in range(len(items) - 1):
            _, cur_hadm, cur_disch = items[i]
            next_admit, _, _ = items[i + 1]
            if cur_disch is not None:
                gap_days = (next_admit - cur_disch).total_seconds() / 86400.0
                if 0.0 <= gap_days <= 30.0:
                    admissions[cur_hadm]["readmit_30d"] = 1

    # 3. Load services per hadm
    hadm_services: dict[str, list[str]] = defaultdict(list)
    with gzip.open(RAW_HOSP / "services.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            svc = row["curr_service"].strip()
            if svc and svc not in hadm_services[row["hadm_id"]]:
                hadm_services[row["hadm_id"]].append(svc)

    # 4. Load ICU stays per hadm
    hadm_icu: dict[str, dict] = {}
    with gzip.open(RAW_ICU / "icustays.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            los = float(row["los"]) if row["los"] else 0.0
            cu = row["first_careunit"]
            if hid not in hadm_icu:
                hadm_icu[hid] = {"icu_flag": 1, "icu_los_days": los, "icu_units": [cu]}
            else:
                hadm_icu[hid]["icu_los_days"] += los
                if cu not in hadm_icu[hid]["icu_units"]:
                    hadm_icu[hid]["icu_units"].append(cu)

    # 5. Load billed diagnoses & map ICD-9 -> ICD-10 via CMS GEMs
    hadm_billed_raw: dict[str, list[dict]] = defaultdict(list)
    hadm_icd10_full: dict[str, set[str]] = defaultdict(set)
    hadm_icd10_3char: dict[str, set[str]] = defaultdict(set)
    hadm_has_neuro_dx: set[str] = set()

    with gzip.open(RAW_HOSP / "diagnoses_icd.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            code = row["icd_code"].strip()
            ver = row["icd_version"].strip()
            seq = int(row["seq_num"])
            hadm_billed_raw[hid].append({"code": code, "version": ver, "seq_num": seq})
            if ver == "10":
                hadm_icd10_full[hid].add(code)
                hadm_icd10_3char[hid].add(code[:3])
                if is_neuro_dx(code):
                    hadm_has_neuro_dx.add(hid)
            elif ver == "9":
                mapped = i9_to_i10_full.get(code, [])
                for m10 in mapped:
                    hadm_icd10_full[hid].add(m10)
                    hadm_icd10_3char[hid].add(m10[:3])
                    if is_neuro_dx(m10):
                        hadm_has_neuro_dx.add(hid)

    # 6. Stream discharge notes and keep Stratum A (NSURG service) + Stratum B (neurosurgical dx in other service)
    split_files = {
        "train": (OUT_DIR / "train.jsonl").open("w", encoding="utf-8"),
        "val": (OUT_DIR / "val.jsonl").open("w", encoding="utf-8"),
        "locked_test": (OUT_DIR / "locked_test.jsonl").open("w", encoding="utf-8"),
    }

    stats = Counter()
    split_subjects: dict[str, set[str]] = defaultdict(set)
    service_counter = Counter()
    neuro_dx_counter = Counter()

    with gzip.open(RAW_NOTE / "discharge.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            sid = row["subject_id"]
            text = row["text"]
            svcs = hadm_services.get(hid, [])
            is_nsurg_svc = ("NSURG" in svcs) or ("Service: NEUROSURGERY" in text[:500])
            has_neuro_dx = hid in hadm_has_neuro_dx

            if not (is_nsurg_svc or has_neuro_dx):
                continue

            stratum = "NSURG_SERVICE" if is_nsurg_svc else "NEURO_DX_OTHER_SERVICE"
            adm = admissions.get(hid)
            pat = patients.get(sid)
            if adm is None or pat is None:
                stats["skipped_missing_meta"] += 1
                continue

            sections = split_sections(text)
            baseline_parts = [f"## {k}\n{sections[k]}" for k in BASELINE_SECTIONS if k in sections]
            course_parts = [f"## {k}\n{sections[k]}" for k in COURSE_SECTIONS if k in sections]
            baseline_text = "\n\n".join(baseline_parts)
            course_text = "\n\n".join(course_parts)
            if not baseline_text:
                stats["skipped_empty_baseline"] += 1
                continue

            icu_info = hadm_icu.get(hid, {"icu_flag": 0, "icu_los_days": 0.0, "icu_units": []})
            split = assign_split(sid)
            split_subjects[split].add(sid)

            # Extract service header from note text for cross-check
            m_svc = re.search(r"Service:\s*([A-Z/ \-]+)", text[:500])
            note_service = m_svc.group(1).strip() if m_svc else (svcs[0] if svcs else "UNKNOWN")
            service_counter[note_service] += 1

            c3_sorted = sorted(hadm_icd10_3char.get(hid, set()))
            neuro_c3 = [c for c in c3_sorted if is_neuro_dx(c) or any(fc.startswith(c) and is_neuro_dx(fc) for fc in hadm_icd10_full.get(hid, set()))]
            for nc in neuro_c3:
                neuro_dx_counter[nc] += 1

            record = {
                "source": "mimic_iv_2.2",
                "note_id": row["note_id"],
                "subject_id": sid,
                "hadm_id": hid,
                "split": split,
                "stratum": stratum,
                "note_service": note_service,
                "services_table": svcs,
                "demographics": {
                    "age": pat["anchor_age"],
                    "gender": pat["gender"],
                    "race": adm["race"],
                },
                "outcomes": {
                    "hospital_expire_flag": adm["hospital_expire_flag"],
                    "los_days": adm["los_days"],
                    "readmit_30d": adm["readmit_30d"],
                    "discharge_location": adm["discharge_location"],
                    "icu_flag": icu_info["icu_flag"],
                    "icu_los_days": round(icu_info["icu_los_days"], 3),
                    "icu_units": icu_info["icu_units"],
                    "dod": pat["dod"],
                },
                "billed_icd10_3char": c3_sorted,
                "billed_icd10_full": sorted(hadm_icd10_full.get(hid, set())),
                "billed_icd_versions": sorted({x["version"] for x in hadm_billed_raw.get(hid, [])}),
                "admittime": adm["admittime"],
                "dischtime": adm["dischtime"],
                "baseline_text": baseline_text,
                "course_text": course_text,
                "sections_present": sorted(sections.keys()),
            }
            split_files[split].write(json.dumps(record, ensure_ascii=False) + "\n")

            stats["total_records"] += 1
            stats[f"stratum_{stratum}"] += 1
            stats[f"split_{split}"] += 1
            if adm["hospital_expire_flag"] == 1:
                stats[f"deaths_{stratum}"] += 1
            if adm["readmit_30d"] == 1:
                stats[f"readmit30_{stratum}"] += 1
            if icu_info["icu_flag"] == 1:
                stats[f"icu_{stratum}"] += 1

    for f in split_files.values():
        f.close()

    # Verify zero subject overlap across splits
    overlap_tv = len(split_subjects["train"] & split_subjects["val"])
    overlap_tt = len(split_subjects["train"] & split_subjects["locked_test"])
    overlap_vt = len(split_subjects["val"] & split_subjects["locked_test"])
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0, "Patient leakage detected across splits!"

    summary = {
        "counts": dict(stats),
        "unique_patients_per_split": {k: len(v) for k, v in split_subjects.items()},
        "patient_overlap_check": {"train_val": overlap_tv, "train_test": overlap_tt, "val_test": overlap_vt},
        "top_note_services": service_counter.most_common(15),
        "top_neuro_icd10_3char": neuro_dx_counter.most_common(20),
    }
    (OUT_DIR / "cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
