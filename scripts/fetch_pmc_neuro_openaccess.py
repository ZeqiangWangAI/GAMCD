#!/usr/bin/env python3
"""Fetch neurosurgery open-access case reports directly from NCBI PMC E-utilities XML API."""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

OUT_FILE = (Path(__file__).resolve().parents[1] / "data/processed/pmc_neuro/pmc_neurosurgery_cases.jsonl")

SUB_QUERIES = [
    ("asah", '"subarachnoid hemorrhage"[Title] AND "case report"[Title] AND open access[filter]'),
    ("ich", '"intracerebral hemorrhage"[Title] AND "case report"[Title] AND open access[filter]'),
    ("sdh", '"subdural hematoma"[Title] AND "case report"[Title] AND open access[filter]'),
    ("tbi", '"traumatic brain injury"[Title] AND "case report"[Title] AND open access[filter]'),
    ("glioma", '"glioblastoma"[Title] AND "case report"[Title] AND open access[filter]'),
    ("meningioma", '"meningioma"[Title] AND "case report"[Title] AND open access[filter]'),
    ("hydrocephalus", '"hydrocephalus"[Title] AND "case report"[Title] AND open access[filter]'),
    ("aneurysm", '"cerebral aneurysm"[Title] AND "case report"[Title] AND open access[filter]'),
]

CASE_SEC_RE = re.compile(r"(case\s+(presentation|report|description|summary)|patient|clinical\s+course)", re.I)


def elem_text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def extract_case_record(article: ET.Element) -> dict | None:
    pmc_id = ""
    pmid = ""
    for aid in article.findall(".//article-id"):
        t = aid.attrib.get("pub-id-type", "")
        if t == "pmc":
            pmc_id = (aid.text or "").strip()
        elif t == "pmid":
            pmid = (aid.text or "").strip()
    title = elem_text(article.find(".//article-title"))
    abstract = elem_text(article.find(".//abstract"))

    case_chunks = []
    for sec in article.findall(".//body//sec"):
        sec_title = elem_text(sec.find("title"))
        if CASE_SEC_RE.search(sec_title):
            txt = elem_text(sec)
            if len(txt) >= 120:
                case_chunks.append(txt)

    text = "\n\n".join(case_chunks) if case_chunks else abstract
    if not text or len(text) < 200:
        return None
    if len(text) > 12000:
        text = text[:12000]

    return {
        "source": "pmc_oa_neuro",
        "note_id": f"PMC{pmc_id}" if pmc_id and not pmc_id.startswith("PMC") else (pmc_id or f"pmid_{pmid}"),
        "pmid": pmid,
        "title": title,
        "text": text,
    }


def main(per_disease: int = 150, batch_size: int = 40) -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "GraphBrainAcademicResearch/0.1 (University of Surrey)"}

    ids_with_tag: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    per_disease_available: dict[str, int] = {}

    for tag, term in SUB_QUERIES:
        r = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pmc", "term": term, "retmax": per_disease, "retmode": "json"},
            headers=headers,
            timeout=45,
        )
        r.raise_for_status()
        res = r.json()["esearchresult"]
        per_disease_available[tag] = int(res.get("count", 0))
        for pid in res.get("idlist", []):
            if pid not in seen_ids:
                seen_ids.add(pid)
                ids_with_tag.append((pid, tag))
        time.sleep(0.4)

    print(f"[pmc_oa] unique_ids={len(ids_with_tag)} available_per_disease={per_disease_available}", flush=True)
    id_to_tag = dict(ids_with_tag)
    ids = [x[0] for x in ids_with_tag]

    kept = 0
    with OUT_FILE.open("w", encoding="utf-8") as fout:
        for i in range(0, len(ids), batch_size):
            chunk = ids[i : i + batch_size]
            for attempt in range(3):
                try:
                    fr = requests.post(
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                        data={"db": "pmc", "id": ",".join(chunk), "retmode": "xml"},
                        headers=headers,
                        timeout=60,
                    )
                    fr.raise_for_status()
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2.0 * (attempt + 1))

            root = ET.fromstring(fr.content)
            for art in root.findall(".//article"):
                rec = extract_case_record(art)
                if rec:
                    raw_num = rec["note_id"].replace("PMC", "")
                    rec["disease_tag"] = id_to_tag.get(raw_num, "neuro")
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
            fout.flush()
            time.sleep(0.4)

    summary = {"requested": len(ids), "kept": kept, "available_per_disease": per_disease_available}
    (OUT_FILE.parent / "pmc_neuro_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
