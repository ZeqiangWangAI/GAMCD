#!/usr/bin/env python3
"""Zero-hallucination two-step clinical entity normalization on GPU:
  Step 1: BioLORD-2023-M dense retrieval (Top-K candidates from ICD-10 and HPO)
  Step 2: Exact / high-confidence auto-accept + vLLM constrained-choice disambiguation for ambiguous/short terms
  Step 3: Backfill normalized codes and compute billed-ICD coverage & unbilled-discovery audit metrics
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ICD10_ENTITY_TYPES = {"disease", "complication"}
HPO_ENTITY_TYPES = {"symptom_sign", "imaging_finding"}
ABBREV_RE = re.compile(r"^[A-Za-z0-9/\-]{1,5}$")


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(summed / counts, p=2, dim=-1)


@torch.inference_mode()
def encode_texts(
    texts: list[str],
    model_name: str,
    batch_size: int = 512,
    max_length: int = 128,
    device: str = "cuda",
) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True, torch_dtype=torch.bfloat16)
    model.eval().to(device)

    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc)
        emb = mean_pool(out.last_hidden_state, enc["attention_mask"]).to(torch.float32).cpu()
        chunks.append(emb)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0) if chunks else torch.empty((0, 768))


def load_icd10_targets(path: Path) -> tuple[list[dict], dict[str, dict]]:
    targets = []
    exact_map: dict[str, dict] = {}
    seen_codes: set[str] = set()
    parent_headers: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            targets.append(row)
            seen_codes.add(row["code"])
            c3 = row.get("code_3char")
            pdesc = (row.get("parent_3char_description") or "").strip()
            if c3 and pdesc and c3 not in parent_headers:
                parent_headers[c3] = pdesc
            k = norm_key(row["description"])
            if k not in exact_map or len(row["code"]) < len(exact_map[k]["code"]):
                exact_map[k] = row

    # Add 3-character ICD-10 category headers explicitly so general clinical terms
    # (e.g., 'diabetes mellitus', 'subdural hematoma', 'hypertension') always have a clean parent candidate
    for c3, pdesc in sorted(parent_headers.items()):
        if c3 not in seen_codes:
            hdr = {
                "code": c3,
                "code_3char": c3,
                "description": pdesc,
                "parent_3char_description": pdesc,
                "embed_text": pdesc,
            }
            targets.append(hdr)
            k = norm_key(pdesc)
            if k not in exact_map or len(c3) < len(exact_map[k]["code"]):
                exact_map[k] = hdr
    return targets, exact_map


def load_hpo_targets(path: Path) -> tuple[list[dict], dict[str, dict]]:
    targets = []
    exact_map: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            targets.append(row)
            k = norm_key(row["name"])
            exact_map.setdefault(k, row)
            for syn in row.get("synonyms", []):
                sk = norm_key(syn)
                if sk and len(sk) > 3:
                    exact_map.setdefault(sk, row)
    return targets, exact_map


def dense_topk(
    query_emb: torch.Tensor,
    target_emb: torch.Tensor,
    top_k: int = 15,
    chunk_size: int = 2048,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    t_gpu = target_emb.to(device)
    scores_list = []
    idx_list = []
    for i in range(0, query_emb.size(0), chunk_size):
        q = query_emb[i : i + chunk_size].to(device)
        sim = torch.mm(q, t_gpu.t())
        vals, idxs = torch.topk(sim, k=min(top_k, t_gpu.size(0)), dim=1)
        scores_list.append(vals.cpu())
        idx_list.append(idxs.cpu())
    del t_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(scores_list, dim=0), torch.cat(idx_list, dim=0)


def disambiguate_with_llm(
    ambiguous_items: list[dict],
    llm_model: str,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
) -> dict[str, str]:
    """Use vLLM StructuredOutputsParams(choice=...) so output is strictly one of the Top-K codes or UNMAPPED."""
    if not ambiguous_items:
        return {}

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    tokenizer = AutoTokenizer.from_pretrained(llm_model, local_files_only=True)
    llm = LLM(
        model=llm_model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=256,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=42,
    )

    sys_prompt = (
        "You are a clinical ontology normalization specialist. "
        "Select the SINGLE closest clinically appropriate standardized code from the candidate list for the target clinical term. "
        "When the input term is general or omits subtype/laterality (e.g., 'diabetes mellitus', 'subdural hematoma', 'anemia', 'altered mental status'), "
        "select the best matching general/unspecified parent or primary clinical code from the candidates. "
        "ONLY output UNMAPPED if the term is a normal/healthy exam finding (e.g., 'full strength', 'normal gait'), "
        "a non-pathological hardware/device ('spinal hardware'), or genuinely unrelated to every candidate. "
        "Output ONLY the chosen code string or UNMAPPED."
    )

    prompts = []
    params_list = []
    keys = []
    for item in ambiguous_items:
        cand_lines = "\n".join(f"- {c['code']}: {c['label']}" for c in item["candidates"])
        ctx = "; ".join(item["sample_mentions"][:3])
        user_msg = (
            f"Ontology: {item['ontology']}\n"
            f"Entity type: {item['entity_type']}\n"
            f"Canonical term: {item['canonical_en']}\n"
            f"Raw mentions in notes: {ctx}\n\n"
            f"Candidates:\n{cand_lines}\n- UNMAPPED\n\n"
            f"Select the single best code:"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        choices = [c["code"] for c in item["candidates"]] + ["UNMAPPED"]
        prompts.append(prompt)
        params_list.append(
            SamplingParams(
                temperature=0.0,
                max_tokens=24,
                seed=42,
                structured_outputs=StructuredOutputsParams(choice=choices),
            )
        )
        keys.append(item["lookup_key"])

    outputs = llm.generate(prompts, params_list, use_tqdm=False)
    resolved: dict[str, str] = {}
    for k, out in zip(keys, outputs):
        choice = (out.outputs[0].text if out.outputs else "UNMAPPED").strip()
        resolved[k] = choice

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return resolved


def run_normalization_for_ontology(
    ontology_name: str,
    unique_terms: dict[str, dict],
    targets: list[dict],
    exact_map: dict[str, dict],
    embed_model: str,
    top_k: int,
    high_conf_sim: float,
    high_conf_margin: float,
    min_sim_floor: float,
    device: str,
) -> tuple[dict[str, dict], list[dict]]:
    """Return (resolved_map, ambiguous_items_for_llm)."""
    resolved: dict[str, dict] = {}
    to_retrieve_keys: list[str] = []
    to_retrieve_texts: list[str] = []

    for lkey, info in unique_terms.items():
        term_norm = norm_key(info["canonical_en"])
        # Exact lexical match skips dense retrieval unless it's a risky short abbreviation
        if term_norm in exact_map and not ABBREV_RE.match(info["canonical_en"].strip()):
            t = exact_map[term_norm]
            code = t["code"] if ontology_name == "ICD10" else t["hpo_id"]
            label = t["description"] if ontology_name == "ICD10" else t["name"]
            resolved[lkey] = {
                "norm_ontology": ontology_name,
                "norm_code": code,
                "norm_code_3char": t["code_3char"] if ontology_name == "ICD10" else None,
                "norm_label": label,
                "norm_score": 1.0,
                "norm_method": "exact",
            }
        else:
            to_retrieve_keys.append(lkey)
            to_retrieve_texts.append(info["canonical_en"])

    print(
        f"[normalize:{ontology_name}] total_unique={len(unique_terms)} "
        f"exact={len(resolved)} dense_retrieve={len(to_retrieve_keys)}",
        flush=True,
    )
    if not to_retrieve_keys:
        return resolved, []

    target_texts = [t["embed_text"] for t in targets]
    target_emb = encode_texts(target_texts, embed_model, batch_size=512, max_length=96, device=device)
    query_emb = encode_texts(to_retrieve_texts, embed_model, batch_size=512, max_length=64, device=device)
    retrieve_k = max(top_k * 2, 30) if ontology_name == "ICD10" else top_k
    top_scores, top_idxs = dense_topk(query_emb, target_emb, top_k=retrieve_k, device=device)

    ambiguous_items: list[dict] = []
    for qi, lkey in enumerate(to_retrieve_keys):
        info = unique_terms[lkey]
        raw_scores = top_scores[qi].tolist()
        raw_idxs = top_idxs[qi].tolist()

        # For ICD10, diversify top-K across distinct 3-char categories (max 2 codes per 3-char parent)
        if ontology_name == "ICD10":
            scores, idxs = [], []
            per_c3: Counter = Counter()
            for s, ti in zip(raw_scores, raw_idxs):
                c3 = targets[ti]["code_3char"]
                if per_c3[c3] < 2:
                    per_c3[c3] += 1
                    scores.append(s)
                    idxs.append(ti)
                    if len(scores) >= top_k:
                        break
        else:
            scores, idxs = raw_scores[:top_k], raw_idxs[:top_k]

        top1_s = scores[0]
        top2_s = scores[1] if len(scores) > 1 else 0.0
        margin = top1_s - top2_s

        if top1_s < min_sim_floor:
            resolved[lkey] = {
                "norm_ontology": ontology_name,
                "norm_code": None,
                "norm_code_3char": None,
                "norm_label": None,
                "norm_score": round(top1_s, 4),
                "norm_method": "unmapped_low_sim",
            }
            continue

        is_short_abbrev = bool(ABBREV_RE.match(info["canonical_en"].strip()))
        best_t = targets[idxs[0]]
        # Auto-resolve if high-confidence with margin OR if top-3 raw ICD-10 hits all share the exact same 3-char category
        same_3char_top3 = (
            ontology_name == "ICD10"
            and top1_s >= 0.80
            and len(raw_idxs) >= 3
            and len({targets[ti]["code_3char"] for ti in raw_idxs[:3]}) == 1
        )
        if (not is_short_abbrev) and ((top1_s >= high_conf_sim and margin >= high_conf_margin) or same_3char_top3):
            code = best_t["code"] if ontology_name == "ICD10" else best_t["hpo_id"]
            label = best_t["description"] if ontology_name == "ICD10" else best_t["name"]
            resolved[lkey] = {
                "norm_ontology": ontology_name,
                "norm_code": code,
                "norm_code_3char": best_t["code_3char"] if ontology_name == "ICD10" else None,
                "norm_label": label,
                "norm_score": round(top1_s, 4),
                "norm_method": "dense_3char_consensus" if same_3char_top3 else "dense_high_conf",
            }
        else:
            cands = []
            for s, ti in zip(scores, idxs):
                t = targets[ti]
                code = t["code"] if ontology_name == "ICD10" else t["hpo_id"]
                label = t["description"] if ontology_name == "ICD10" else t["name"]
                cands.append(
                    {
                        "code": code,
                        "code_3char": t["code_3char"] if ontology_name == "ICD10" else None,
                        "label": label,
                        "score": round(s, 4),
                    }
                )
            ambiguous_items.append(
                {
                    "lookup_key": lkey,
                    "ontology": ontology_name,
                    "entity_type": info["entity_type"],
                    "canonical_en": info["canonical_en"],
                    "sample_mentions": info["sample_mentions"],
                    "candidates": cands,
                }
            )

    print(
        f"[normalize:{ontology_name}] auto_resolved={len(resolved)} llm_disambig_needed={len(ambiguous_items)}",
        flush=True,
    )
    return resolved, ambiguous_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--icd10-targets", required=True, type=Path)
    parser.add_argument("--hpo-targets", required=True, type=Path)
    parser.add_argument("--embed-model", default="FremyCompany/BioLORD-2023-M")
    parser.add_argument("--llm-model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--high-conf-sim", type=float, default=0.86)
    parser.add_argument("--high-conf-margin", type=float, default=0.04)
    parser.add_argument("--min-sim-floor", type=float, default=0.45)
    parser.add_argument("--term-cache-in", type=Path, default=None, help="Optional read-only frozen term cache JSON")
    parser.add_argument("--skip-llm-disambig", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pre_resolved: dict[str, dict] = {}
    if args.term_cache_in is not None and args.term_cache_in.exists():
        pre_resolved = json.loads(args.term_cache_in.read_text(encoding="utf-8"))
        print(f"[normalize] Loaded read-only frozen term cache: {len(pre_resolved)} entries from {args.term_cache_in}", flush=True)

    # 1. Read extracted records and gather unique terms per ontology (skipping terms already in frozen cache)
    rows = [json.loads(line) for line in args.input_jsonl.open("r", encoding="utf-8") if line.strip()]
    icd_terms: dict[str, dict] = {}
    hpo_terms: dict[str, dict] = {}
    cache_hits = 0

    for row in rows:
        exts = row.get("extractions") or {}
        for view_name, payload in exts.items():
            for ent in payload.get("entities", []):
                etype = ent.get("entity_type")
                canon = (ent.get("canonical_en") or ent.get("mention") or "").strip()
                if not canon:
                    continue
                if etype in ICD10_ENTITY_TYPES:
                    lkey = f"ICD10::{norm_key(canon)}"
                    if lkey in pre_resolved:
                        cache_hits += 1
                        continue
                    if lkey not in icd_terms:
                        icd_terms[lkey] = {
                            "canonical_en": canon,
                            "entity_type": etype,
                            "sample_mentions": [],
                        }
                    m = (ent.get("mention") or "").strip()
                    if m and m not in icd_terms[lkey]["sample_mentions"] and len(icd_terms[lkey]["sample_mentions"]) < 5:
                        icd_terms[lkey]["sample_mentions"].append(m)
                elif etype in HPO_ENTITY_TYPES:
                    lkey = f"HPO::{norm_key(canon)}"
                    if lkey in pre_resolved:
                        cache_hits += 1
                        continue
                    if lkey not in hpo_terms:
                        hpo_terms[lkey] = {
                            "canonical_en": canon,
                            "entity_type": etype,
                            "sample_mentions": [],
                        }
                    m = (ent.get("mention") or "").strip()
                    if m and m not in hpo_terms[lkey]["sample_mentions"] and len(hpo_terms[lkey]["sample_mentions"]) < 5:
                        hpo_terms[lkey]["sample_mentions"].append(m)

    if pre_resolved:
        print(
            f"[normalize] Cache hits={cache_hits}, new_unseen_icd={len(icd_terms)}, new_unseen_hpo={len(hpo_terms)}",
            flush=True,
        )

    # 2. Dense retrieval + exact/high-conf pass
    icd_targets, icd_exact = load_icd10_targets(args.icd10_targets)
    hpo_targets, hpo_exact = load_hpo_targets(args.hpo_targets)

    icd_resolved, icd_ambig = run_normalization_for_ontology(
        "ICD10", icd_terms, icd_targets, icd_exact, args.embed_model,
        args.top_k, args.high_conf_sim, args.high_conf_margin, args.min_sim_floor, device
    )
    hpo_resolved, hpo_ambig = run_normalization_for_ontology(
        "HPO", hpo_terms, hpo_targets, hpo_exact, args.embed_model,
        args.top_k, args.high_conf_sim, args.high_conf_margin, args.min_sim_floor, device
    )

    all_resolved = {**pre_resolved, **icd_resolved, **hpo_resolved}
    all_ambig = icd_ambig + hpo_ambig

    # 3. Constrained-choice LLM disambiguation
    if all_ambig and not args.skip_llm_disambig:
        print(f"[normalize] Running vLLM constrained disambiguation on {len(all_ambig)} unique terms...", flush=True)
        llm_choices = disambiguate_with_llm(all_ambig, args.llm_model)
        for item in all_ambig:
            lkey = item["lookup_key"]
            chosen = llm_choices.get(lkey, "UNMAPPED")
            cand_by_code = {c["code"]: c for c in item["candidates"]}
            if chosen != "UNMAPPED" and chosen in cand_by_code:
                c = cand_by_code[chosen]
                all_resolved[lkey] = {
                    "norm_ontology": item["ontology"],
                    "norm_code": c["code"],
                    "norm_code_3char": c["code_3char"],
                    "norm_label": c["label"],
                    "norm_score": c["score"],
                    "norm_method": "llm_disambig",
                }
            else:
                all_resolved[lkey] = {
                    "norm_ontology": item["ontology"],
                    "norm_code": None,
                    "norm_code_3char": None,
                    "norm_label": None,
                    "norm_score": item["candidates"][0]["score"] if item["candidates"] else 0.0,
                    "norm_method": "llm_unmapped",
                }
    elif all_ambig:
        for item in all_ambig:
            c = item["candidates"][0]
            all_resolved[item["lookup_key"]] = {
                "norm_ontology": item["ontology"],
                "norm_code": c["code"],
                "norm_code_3char": c["code_3char"],
                "norm_label": c["label"],
                "norm_score": c["score"],
                "norm_method": "dense_top1_fallback",
            }

    # 3b. Cross-ontology rescue: neuroimaging/symptom terms that are actually clinical diagnoses
    # (e.g., 'left frontal meningiomas', 'bilateral cerebral infarctions') and unmapped in HPO -> retry in ICD-10
    rescue_icd_terms: dict[str, dict] = {}
    for lkey, info in hpo_terms.items():
        if all_resolved.get(lkey, {}).get("norm_code") is None:
            rescue_icd_terms[lkey] = info
    if rescue_icd_terms:
        r_res, r_ambig = run_normalization_for_ontology(
            "ICD10", rescue_icd_terms, icd_targets, icd_exact, args.embed_model,
            args.top_k, args.high_conf_sim, args.high_conf_margin, 0.72, device
        )
        for lk, rv in r_res.items():
            if rv.get("norm_code"):
                rv["norm_method"] = f"cross_rescue_{rv['norm_method']}"
                all_resolved[lk] = rv
        if r_ambig and not args.skip_llm_disambig:
            print(f"[normalize] Cross-ontology ICD-10 rescue on {len(r_ambig)} unmapped HPO/imaging terms...", flush=True)
            r_choices = disambiguate_with_llm(r_ambig, args.llm_model)
            for item in r_ambig:
                lk = item["lookup_key"]
                chosen = r_choices.get(lk, "UNMAPPED")
                cand_by_code = {c["code"]: c for c in item["candidates"]}
                if chosen != "UNMAPPED" and chosen in cand_by_code:
                    c = cand_by_code[chosen]
                    all_resolved[lk] = {
                        "norm_ontology": "ICD10",
                        "norm_code": c["code"],
                        "norm_code_3char": c["code_3char"],
                        "norm_label": c["label"],
                        "norm_score": c["score"],
                        "norm_method": "cross_rescue_llm",
                    }

    # 4. Backfill normalized codes and compute audit stats
    method_counts = Counter()
    billed_total = 0
    billed_covered = 0
    note_only_counter = Counter()
    billed_only_counter = Counter()
    icd3_labels = {t["code_3char"]: t["parent_3char_description"] for t in icd_targets}

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for row in rows:
            pos_icd3_all: set[str] = set()
            pos_icd3_base: set[str] = set()
            pos_icd3_course: set[str] = set()
            pos_hpo_base: set[str] = set()
            pos_hpo_course: set[str] = set()

            for view_name, payload in (row.get("extractions") or {}).items():
                for ent in payload.get("entities", []):
                    etype = ent.get("entity_type")
                    canon = (ent.get("canonical_en") or ent.get("mention") or "").strip()
                    if etype in ICD10_ENTITY_TYPES and canon:
                        res = all_resolved.get(f"ICD10::{norm_key(canon)}")
                    elif etype in HPO_ENTITY_TYPES and canon:
                        res = all_resolved.get(f"HPO::{norm_key(canon)}")
                    else:
                        res = {
                            "norm_ontology": "NONE",
                            "norm_code": None,
                            "norm_code_3char": None,
                            "norm_label": None,
                            "norm_score": None,
                            "norm_method": "not_applicable",
                        }
                    if res:
                        ent.update(res)
                        method_counts[f"{res['norm_ontology']}:{res['norm_method']}"] += 1
                        if ent.get("assertion") in {"present", "historical"}:
                            if res["norm_ontology"] == "ICD10" and res["norm_code_3char"]:
                                c3 = res["norm_code_3char"]
                                pos_icd3_all.add(c3)
                                if view_name == "baseline":
                                    pos_icd3_base.add(c3)
                                else:
                                    pos_icd3_course.add(c3)
                            elif res["norm_ontology"] == "HPO" and res["norm_code"]:
                                hid = res["norm_code"]
                                if view_name == "baseline":
                                    pos_hpo_base.add(hid)
                                else:
                                    pos_hpo_course.add(hid)

            row["normalized_summary"] = {
                "baseline_icd10_3char": sorted(pos_icd3_base),
                "course_icd10_3char": sorted(pos_icd3_course),
                "all_positive_icd10_3char": sorted(pos_icd3_all),
                "baseline_hpo": sorted(pos_hpo_base),
                "course_hpo": sorted(pos_hpo_course),
            }

            billed = set(row.get("billed_icd10_3char") or [])
            if billed:
                # Filter out pure administrative Z-codes / external cause V/W/X/Y when measuring clinical diagnosis recall
                clinical_billed = {c for c in billed if not c.startswith(("Z", "V", "W", "X", "Y"))}
                billed_total += len(clinical_billed)
                billed_covered += len(clinical_billed & pos_icd3_all)
                for c in pos_icd3_all - billed:
                    note_only_counter[c] += 1
                for c in clinical_billed - pos_icd3_all:
                    billed_only_counter[c] += 1

            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")

    audit = {
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "records": len(rows),
        "unique_icd_terms": len(icd_terms),
        "unique_hpo_terms": len(hpo_terms),
        "method_counts": dict(method_counts),
        "billed_clinical_icd3_recall": round(billed_covered / billed_total, 4) if billed_total else None,
        "billed_clinical_icd3_total": billed_total,
        "billed_clinical_icd3_covered": billed_covered,
        "top20_note_only_unbilled_icd3": [
            {"code_3char": c, "count": n, "description": icd3_labels.get(c, "")}
            for c, n in note_only_counter.most_common(20)
        ],
        "top20_billed_only_missed_icd3": [
            {"code_3char": c, "count": n, "description": icd3_labels.get(c, "")}
            for c, n in billed_only_counter.most_common(20)
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    audit_path = args.output_jsonl.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Save reusable term normalization cache for consistent cross-shard / cross-source lookup
    cache_path = args.output_jsonl.with_suffix(".term_cache.json")
    cache_path.write_text(json.dumps(all_resolved, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
