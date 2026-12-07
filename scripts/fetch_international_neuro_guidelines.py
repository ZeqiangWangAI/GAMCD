#!/usr/bin/env python3
"""Fetch multi-society international neurosurgery clinical practice guidelines from NCBI PMC Open Access
(AHA/ASA, CNS/AANS, EANO, BTF, WSES, Neurocritical Care Society) and merge with NICE guidelines
so the consensus graph covers both US and European authoritative guidelines (eliminating single-country guideline bias).
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_DIR = (Path(__file__).resolve().parents[1] / "data/processed/guidelines")
NICE_FILE = OUT_DIR / "nice_neurosurgery_clauses.jsonl"

GUIDELINE_QUERIES = [
    (
        "AHA_ASA_ICH",
        '("intracerebral hemorrhage"[Title] AND ("guideline"[Title] OR "guidelines"[Title] OR "consensus"[Title] OR "management"[Title])) AND "open access"[filter]',
    ),
    (
        "AHA_ASA_aSAH",
        '(("aneurysmal subarachnoid hemorrhage"[Title] OR "subarachnoid hemorrhage"[Title]) AND ("guideline"[Title] OR "guidelines"[Title] OR "consensus"[Title])) AND "open access"[filter]',
    ),
    (
        "BTF_TBI",
        '(("traumatic brain injury"[Title] OR "severe head injury"[Title]) AND ("guidelines"[Title] OR "guideline"[Title] OR "consensus"[Title]) AND ("Brain Trauma Foundation"[Text Word] OR "neurocritical"[Text Word] OR "WSES"[Text Word] OR "management"[Title])) AND "open access"[filter]',
    ),
    (
        "EANO_CNS_GLIOMA",
        '(("glioma"[Title] OR "glioblastoma"[Title] OR "brain metastases"[Title]) AND ("guideline"[Title] OR "guidelines"[Title]) AND ("EANO"[Text Word] OR "CNS"[Text Word] OR "ASCO"[Text Word] OR "SNO"[Text Word])) AND "open access"[filter]',
    ),
    (
        "EANO_MENINGIOMA",
        '("meningioma"[Title] AND ("guideline"[Title] OR "guidelines"[Title] OR "consensus"[Title])) AND "open access"[filter]',
    ),
    (
        "CNS_SPINE_HYDRO",
        '(("hydrocephalus"[Title] OR "cervical spondylotic myelopathy"[Title] OR "lumbar spinal stenosis"[Title] OR "subdural hematoma"[Title] OR "pituitary adenoma"[Title]) AND ("guideline"[Title] OR "guidelines"[Title] OR "consensus"[Title])) AND "open access"[filter]',
    ),
    (
        "NCS_NEUROCRITICAL",
        '(("Neurocritical Care Society"[Text Word] OR "status epilepticus"[Title] OR "cerebral edema"[Title] OR "intracranial pressure"[Title] OR "venous thromboembolism"[Title]) AND ("neurocritical"[Text Word] OR "neurosurgery"[Text Word]) AND ("guideline"[Title] OR "guidelines"[Title])) AND "open access"[filter]',
    ),
]


def http_get(url: str, retries: int = 3) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "GraphBrain-Research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def esearch_pmc(query: str, retmax: int = 12) -> list[str]:
    params = urllib.parse.urlencode(
        {"db": "pmc", "term": query, "retmax": retmax, "retmode": "json", "sort": "relevance"}
    )
    data = json.loads(http_get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"))
    return data.get("esearchresult", {}).get("idlist", [])


def extract_guideline_clauses(xml_bytes: bytes, pmcid_to_topic: dict[str, str]) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    clauses: list[dict] = []

    rec_kw = re.compile(
        r"\b(recommend|should|must|indicated|contraindicated|risk factor|complication|comorbid|"
        r"associated with|monitor|prophylaxis|prevent|avoid|screen|anticoagul|seizure|vasospasm|"
        r"hydrocephalus|rebleed|herniation|edema|infection|thrombosis|hypertension|diabetes|"
        r"class [i1-3]|level [a-c]|grade [1-2])\b",
        re.I,
    )

    for art in root.findall(".//article"):
        pmcid = ""
        for aid in art.findall(".//article-meta/article-id"):
            if aid.attrib.get("pub-id-type") in {"pmc", "pmcid"} and aid.text:
                pmcid = aid.text.strip().upper()
                if not pmcid.startswith("PMC"):
                    pmcid = "PMC" + pmcid
                break
        if not pmcid:
            continue

        title_el = art.find(".//article-meta/title-group/article-title")
        title = re.sub(r"\s+", " ", "".join(title_el.itertext())).strip() if title_el is not None else ""
        journal_el = art.find(".//journal-meta//journal-title")
        journal = re.sub(r"\s+", " ", "".join(journal_el.itertext())).strip() if journal_el is not None else ""
        year_el = art.find(".//article-meta/pub-date/year")
        year = year_el.text.strip() if year_el is not None and year_el.text else ""
        topic = pmcid_to_topic.get(pmcid, "INTL_NEURO")

        if not re.search(r"guideline|consensus|recommendation|practice parameter|position statement|evidence-based", title, re.I):
            continue

        body = art.find(".//body")
        if body is None:
            continue

        art_clauses = 0
        for sec in body.findall(".//sec"):
            sec_title_el = sec.find("title")
            sec_title = re.sub(r"\s+", " ", "".join(sec_title_el.itertext())).strip() if sec_title_el is not None else ""
            if re.search(r"method|search strategy|conflict of interest|funding|acknowledg|disclosure|abbreviations", sec_title, re.I):
                continue

            candidates = list(sec.findall("p")) + list(sec.findall("list/list-item/p"))
            for el in candidates:
                txt = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
                if len(txt) < 60 or len(txt) > 1200:
                    continue
                if not rec_kw.search(txt):
                    continue
                art_clauses += 1
                clauses.append(
                    {
                        "guideline_id": f"{topic}_{pmcid}",
                        "society_group": topic,
                        "pmcid": pmcid,
                        "guideline_title": title,
                        "journal": journal,
                        "year": year,
                        "section": sec_title[:160],
                        "clause_id": f"{pmcid}_c{art_clauses:03d}",
                        "text": txt,
                    }
                )
                if art_clauses >= 65:
                    break
            if art_clauses >= 65:
                break

    return clauses


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pmcid_to_topic: dict[str, str] = {}
    per_topic_ids: dict[str, int] = {}

    for topic, query in GUIDELINE_QUERIES:
        ids = esearch_pmc(query, retmax=8)
        per_topic_ids[topic] = len(ids)
        for pid in ids:
            key = pid if pid.startswith("PMC") else f"PMC{pid}"
            pmcid_to_topic.setdefault(key, topic)
        time.sleep(0.4)

    all_ids = list(pmcid_to_topic.keys())
    print(f"[intl_guidelines] candidate PMC guidelines={len(all_ids)} per_topic={per_topic_ids}", flush=True)

    intl_clauses: list[dict] = []
    seen_texts: set[str] = set()
    for start in range(0, len(all_ids), 10):
        batch = all_ids[start : start + 10]
        id_str = ",".join(x.replace("PMC", "") for x in batch)
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={id_str}&retmode=xml"
        try:
            xml_bytes = http_get(url)
            got = extract_guideline_clauses(xml_bytes, pmcid_to_topic)
            for c in got:
                sig = c["text"][:120].lower()
                if sig not in seen_texts:
                    seen_texts.add(sig)
                    intl_clauses.append(c)
        except Exception as e:
            print(f"  batch error: {e}", flush=True)
        time.sleep(0.45)

    intl_path = OUT_DIR / "international_neurosurgery_clauses.jsonl"
    with intl_path.open("w", encoding="utf-8") as f:
        for c in intl_clauses:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    merged: list[dict] = []
    if NICE_FILE.exists():
        for line in NICE_FILE.open("r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                r.setdefault("society_group", "NICE_UK")
                merged.append(r)
    merged.extend(intl_clauses)

    merged_path = OUT_DIR / "all_neurosurgery_guidelines_clauses.jsonl"
    with merged_path.open("w", encoding="utf-8") as f:
        for c in merged:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    unique_docs = len({c["guideline_id"] for c in merged})
    by_society: dict[str, int] = {}
    for c in merged:
        g = c.get("society_group", "OTHER")
        by_society[g] = by_society.get(g, 0) + 1

    summary = {
        "nice_clauses": len(merged) - len(intl_clauses),
        "international_pmc_clauses": len(intl_clauses),
        "total_merged_clauses": len(merged),
        "unique_guideline_documents": unique_docs,
        "by_society_group": by_society,
    }
    (OUT_DIR / "all_guidelines_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
