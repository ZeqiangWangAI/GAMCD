#!/usr/bin/env python3
"""Normalize extracted clinical guideline relations into the exact same ICD-10 (3-char) + HPO graph space."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from graphbrain.normalize_entities import (
    HPO_ENTITY_TYPES,
    ICD10_ENTITY_TYPES,
    disambiguate_with_llm,
    load_hpo_targets,
    load_icd10_targets,
    norm_key,
    run_normalization_for_ontology,
)
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guideline-kg-jsonl", required=True, type=Path)
    parser.add_argument("--icd10-targets", required=True, type=Path)
    parser.add_argument("--hpo-targets", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--embed-model", default="FremyCompany/BioLORD-2023-M")
    parser.add_argument("--llm-model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--skip-llm-disambig", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(l) for l in args.guideline_kg_jsonl.open("r", encoding="utf-8") if l.strip()]

    icd_terms: dict[str, dict] = {}
    hpo_terms: dict[str, dict] = {}

    def register(term: str, etype: str) -> None:
        term = (term or "").strip()
        if not term:
            return
        if etype in ICD10_ENTITY_TYPES:
            lk = f"ICD10::{norm_key(term)}"
            icd_terms.setdefault(lk, {"canonical_en": term, "entity_type": etype, "sample_mentions": [term]})
        elif etype in HPO_ENTITY_TYPES:
            lk = f"HPO::{norm_key(term)}"
            hpo_terms.setdefault(lk, {"canonical_en": term, "entity_type": etype, "sample_mentions": [term]})

    for row in rows:
        g = (row.get("extractions") or {}).get("guideline") or {}
        for rel in g.get("relations", []):
            register(rel.get("source_term", ""), rel.get("source_type", ""))
            register(rel.get("target_term", ""), rel.get("target_type", ""))

    icd_targets, icd_exact = load_icd10_targets(args.icd10_targets)
    hpo_targets, hpo_exact = load_hpo_targets(args.hpo_targets)

    icd_res, icd_ambig = run_normalization_for_ontology(
        "ICD10", icd_terms, icd_targets, icd_exact, args.embed_model, 15, 0.85, 0.04, 0.45, device
    )
    hpo_res, hpo_ambig = run_normalization_for_ontology(
        "HPO", hpo_terms, hpo_targets, hpo_exact, args.embed_model, 15, 0.85, 0.04, 0.45, device
    )
    resolved = {**icd_res, **hpo_res}
    ambig = icd_ambig + hpo_ambig

    if ambig and not args.skip_llm_disambig:
        choices = disambiguate_with_llm(ambig, args.llm_model)
        for item in ambig:
            lk = item["lookup_key"]
            ch = choices.get(lk, "UNMAPPED")
            cmap = {c["code"]: c for c in item["candidates"]}
            if ch != "UNMAPPED" and ch in cmap:
                c = cmap[ch]
                resolved[lk] = {
                    "norm_ontology": item["ontology"],
                    "norm_code": c["code"],
                    "norm_code_3char": c["code_3char"],
                    "norm_label": c["label"],
                    "norm_score": c["score"],
                    "norm_method": "llm_disambig",
                }
            else:
                resolved[lk] = {"norm_ontology": item["ontology"], "norm_code": None, "norm_code_3char": None}
    elif ambig:
        for item in ambig:
            c = item["candidates"][0]
            resolved[item["lookup_key"]] = {
                "norm_ontology": item["ontology"],
                "norm_code": c["code"],
                "norm_code_3char": c["code_3char"],
                "norm_label": c["label"],
                "norm_score": c["score"],
                "norm_method": "dense_top1",
            }

    def map_node(term: str, etype: str) -> tuple[str | None, str | None]:
        if etype in ICD10_ENTITY_TYPES:
            r = resolved.get(f"ICD10::{norm_key(term)}")
            if r and r.get("norm_code_3char"):
                return f"ICD:{r['norm_code_3char']}", r.get("norm_label")
        elif etype in HPO_ENTITY_TYPES:
            r = resolved.get(f"HPO::{norm_key(term)}")
            if r and r.get("norm_code"):
                return f"HPO:{r['norm_code']}", r.get("norm_label")
        return None, None

    # Build both explicit directed edges and clause-level co-mention edges (with provenance)
    directed_edges: dict[str, list[dict]] = defaultdict(list)
    undirected_edges: dict[str, list[dict]] = defaultdict(list)
    nodes_meta: dict[str, str] = {}

    for row in rows:
        g = (row.get("extractions") or {}).get("guideline") or {}
        clause_nodes: set[str] = set()
        for rel in g.get("relations", []):
            src_id, src_lbl = map_node(rel.get("source_term", ""), rel.get("source_type", ""))
            dst_id, dst_lbl = map_node(rel.get("target_term", ""), rel.get("target_type", ""))
            if src_id:
                nodes_meta[src_id] = src_lbl or rel.get("source_term", "")
                clause_nodes.add(src_id)
            if dst_id:
                nodes_meta[dst_id] = dst_lbl or rel.get("target_term", "")
                clause_nodes.add(dst_id)
            if src_id and dst_id and src_id != dst_id:
                prov = {
                    "guideline_id": row.get("guideline_id"),
                    "clause_id": row.get("clause_id"),
                    "section": row.get("section"),
                    "relation_type": rel.get("relation_type"),
                    "evidence_phrase": rel.get("evidence_phrase"),
                    "edge_origin": "explicit_relation",
                }
                directed_edges[f"{src_id}->{dst_id}"].append(prov)
                u, v = sorted([src_id, dst_id])
                undirected_edges[f"{u}--{v}"].append(prov)

        # Also record same-clause co-mentioned disease/phenotype pairs (lower provenance tier)
        cn_list = sorted(clause_nodes)
        for i in range(len(cn_list)):
            for j in range(i + 1, len(cn_list)):
                key = f"{cn_list[i]}--{cn_list[j]}"
                if not any(x["edge_origin"] == "explicit_relation" for x in undirected_edges[key]):
                    undirected_edges[key].append(
                        {
                            "guideline_id": row.get("guideline_id"),
                            "clause_id": row.get("clause_id"),
                            "section": row.get("section"),
                            "relation_type": "clause_co_mention",
                            "evidence_phrase": "",
                            "edge_origin": "clause_co_mention",
                        }
                    )

    payload = {
        "total_clauses": len(rows),
        "unique_nodes": len(nodes_meta),
        "unique_directed_edges": len(directed_edges),
        "unique_undirected_edges": len(undirected_edges),
        "nodes": nodes_meta,
        "directed_edges": dict(directed_edges),
        "undirected_edges": dict(undirected_edges),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "total_clauses": payload["total_clauses"],
                "unique_nodes": payload["unique_nodes"],
                "unique_directed_edges": payload["unique_directed_edges"],
                "unique_undirected_edges": payload["unique_undirected_edges"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
