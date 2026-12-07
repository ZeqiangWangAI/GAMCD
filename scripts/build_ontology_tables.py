#!/usr/bin/env python3
"""Compile clean ICD-10 (3-char + clinical concept level), CMS GEMs ICD-9->10, and HPO ontology targets."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ICD10_CODEBOOK = (Path(__file__).resolve().parents[1] / "data/raw/ontologies/icd10-codebook.json")
GEM_I9_TO_I10 = (Path(__file__).resolve().parents[1] / "data/raw/ontologies/transfer/cms-gems-2018/2018_I9gem.txt")
HPO_OBO = (Path(__file__).resolve().parents[1] / "data/raw/ontologies/hp.obo")
OUT_DIR = (Path(__file__).resolve().parents[1] / "data/processed/ontologies")

ENCOUNTER_SUFFIX_RE = re.compile(r",\s*(initial encounter|subsequent encounter|sequela)\b", re.IGNORECASE)


def build_icd10_tables() -> dict:
    raw = json.load(ICD10_CODEBOOK.open("r", encoding="utf-8"))
    diag_entries = [x for x in raw if x.get("system") == "icd10_diag"]

    by_code = {x["code"]: x["description"] for x in diag_entries}
    cat3: dict[str, str] = {}
    for x in diag_entries:
        c = x["code"]
        if len(c) == 3:
            cat3[c] = x["description"]

    # Build deduplicated clinical concept targets at <=4-char granularity (plus 5-char where clinically distinct
    # and not an encounter-type duplicate), preserving exact official ICD-10-CM codes and 3-char parent.
    concepts = []
    seen_codes: set[str] = set()
    for x in diag_entries:
        code = x["code"]
        desc = x["description"].strip()
        c3 = code[:3]
        if c3 not in cat3:
            continue
        # Skip 7th-char encounter variants (initial/subsequent/sequela) that flood top-K dense retrieval
        if len(code) >= 6 and ENCOUNTER_SUFFIX_RE.search(desc):
            continue
        # Keep 3-char categories and 4-char/5-char specific concepts (exclude ultra-granular 6/7-char laterality duplicates)
        if len(code) > 5:
            continue
        if code in seen_codes:
            continue
        seen_codes.add(code)
        parent_desc = cat3[c3]
        embed_text = desc if code == c3 else f"{desc} ({parent_desc})"
        concepts.append(
            {
                "code": code,
                "code_3char": c3,
                "description": desc,
                "parent_3char_description": parent_desc,
                "is_3char": len(code) == 3,
                "embed_text": embed_text,
            }
        )

    cat3_list = [
        {"code_3char": c, "description": d, "embed_text": f"{c}: {d}"}
        for c, d in sorted(cat3.items())
    ]

    with (OUT_DIR / "icd10_3char_catalog.jsonl").open("w", encoding="utf-8") as f:
        for row in cat3_list:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (OUT_DIR / "icd10_diag_concepts.jsonl").open("w", encoding="utf-8") as f:
        for row in concepts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Also save full 95k exact lookup dict for verifying any MIMIC code
    with (OUT_DIR / "icd10_full_lookup.json").open("w", encoding="utf-8") as f:
        json.dump(by_code, f, ensure_ascii=False)

    return {
        "icd10_full_diag": len(diag_entries),
        "icd10_3char_count": len(cat3_list),
        "icd10_retrieval_concepts": len(concepts),
    }


def build_gem_table() -> dict:
    i9_to_i10: dict[str, list[str]] = defaultdict(list)
    i9_to_i10_3char: dict[str, list[str]] = defaultdict(list)
    with GEM_I9_TO_I10.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            i9, i10, flags = parts[0], parts[1], parts[2]
            if i10 == "NoDx":
                continue
            if i10 not in i9_to_i10[i9]:
                i9_to_i10[i9].append(i10)
            c3 = i10[:3]
            if c3 not in i9_to_i10_3char[i9]:
                i9_to_i10_3char[i9].append(c3)

    payload = {
        "icd9_to_icd10_full": dict(i9_to_i10),
        "icd9_to_icd10_3char": dict(i9_to_i10_3char),
    }
    with (OUT_DIR / "icd9_to_icd10_gem.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return {"gem_icd9_mapped_codes": len(i9_to_i10)}


def build_hpo_table() -> dict:
    terms: dict[str, dict] = {}
    parents: dict[str, list[str]] = defaultdict(list)
    cur: dict | None = None

    def flush(entry: dict | None) -> None:
        if not entry or "id" not in entry or entry.get("obsolete"):
            return
        terms[entry["id"]] = entry

    with HPO_OBO.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                flush(cur)
                cur = {"synonyms": [], "is_a": [], "obsolete": False}
                continue
            if line.startswith("[") and line.endswith("]"):
                flush(cur)
                cur = None
                continue
            if cur is None or not line:
                continue
            if line.startswith("id: HP:"):
                cur["id"] = line.split("id: ", 1)[1].strip()
            elif line.startswith("name: "):
                cur["name"] = line.split("name: ", 1)[1].strip()
            elif line.startswith("def: "):
                m = re.search(r'"(.*?)"', line)
                if m:
                    cur["definition"] = m.group(1)
            elif line.startswith("synonym: "):
                m = re.search(r'"(.*?)"', line)
                if m and "obsolete_synonym" not in line:
                    syn = m.group(1).strip()
                    if syn and syn not in cur["synonyms"]:
                        cur["synonyms"].append(syn)
            elif line.startswith("is_a: HP:"):
                pid = line.split("is_a: ", 1)[1].split("!")[0].strip()
                cur["is_a"].append(pid)
                if "id" in cur:
                    parents[cur["id"]].append(pid)
            elif line == "is_obsolete: true":
                cur["obsolete"] = True
    flush(cur)

    # Identify top-level organ systems (direct children of HP:0000118 Phenotypic abnormality)
    root = "HP:0000118"
    top_systems = {tid: t["name"] for tid, t in terms.items() if root in t["is_a"]}

    # Memoized ancestor system lookup to filter strictly to Phenotypic abnormality subtree
    memo: dict[str, set[str]] = {}

    def get_systems(tid: str) -> set[str]:
        if tid in memo:
            return memo[tid]
        if tid in top_systems:
            memo[tid] = {top_systems[tid]}
            return memo[tid]
        res: set[str] = set()
        memo[tid] = res  # cycle guard
        for p in terms.get(tid, {}).get("is_a", []):
            res.update(get_systems(p))
        memo[tid] = res
        return res

    rows = []
    for tid, t in sorted(terms.items()):
        if tid == root or "name" not in t:
            continue
        sys_names = sorted(get_systems(tid))
        if not sys_names:
            continue
        syns = t["synonyms"][:6]
        embed_text = t["name"] if not syns else f"{t['name']}; synonyms: {', '.join(syns)}"
        rows.append(
            {
                "hpo_id": tid,
                "name": t["name"],
                "synonyms": t["synonyms"],
                "definition": t.get("definition", ""),
                "organ_systems": sys_names,
                "is_nervous_system": "Abnormality of the nervous system" in sys_names,
                "embed_text": embed_text,
            }
        )

    with (OUT_DIR / "hpo_phenotypes.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "hpo_active_phenotypes": len(rows),
        "hpo_nervous_system_count": sum(1 for r in rows if r["is_nervous_system"]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    summary.update(build_icd10_tables())
    summary.update(build_gem_table())
    summary.update(build_hpo_table())
    with (OUT_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
