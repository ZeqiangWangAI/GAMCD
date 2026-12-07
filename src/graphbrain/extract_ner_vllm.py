#!/usr/bin/env python3
"""GPU batch clinical NER + contextual/temporal extraction using vLLM structured outputs.

Supports:
  - clinical_dual: extracts baseline_text and course_text separately (zero leakage)
  - single_text: extracts a single clinical narrative field (`text`)
  - guideline: extracts entities and explicit clinical relations from guideline clauses
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


class ClinicalEntity(BaseModel):
    mention: str = Field(..., description="Short verbatim phrase from the note (<=6 words)")
    canonical_en: str = Field(
        ...,
        description="Concise standardized English clinical term with abbreviations expanded (e.g., 'aneurysmal subarachnoid hemorrhage', 'hypertension')",
    )
    entity_type: Literal[
        "disease",
        "complication",
        "symptom_sign",
        "imaging_finding",
    ]
    assertion: Literal["present", "absent", "uncertain", "historical"]


class ClinicalExtraction(BaseModel):
    entities: list[ClinicalEntity]


class GuidelineRelation(BaseModel):
    source_term: str
    source_type: Literal["disease", "complication", "symptom_sign", "imaging_finding", "procedure", "medication"]
    relation_type: Literal[
        "complication_of",
        "risk_factor_for",
        "symptom_of",
        "imaging_marker_of",
        "indicated_for",
        "contraindicated_in",
        "screen_or_monitor_for",
        "differential_diagnosis",
    ]
    target_term: str
    target_type: Literal["disease", "complication", "symptom_sign", "imaging_finding", "procedure", "medication"]
    evidence_phrase: str


class GuidelineExtraction(BaseModel):
    entities: list[str]
    relations: list[GuidelineRelation]


CLINICAL_SYSTEM_PROMPT = (
    "You are a board-certified neurosurgery clinical NLP extractor. "
    "Extract ONLY clinically meaningful diseases, comorbidities, complications, neurological symptoms/signs, "
    "and neuroimaging findings from the provided text segment. Do NOT extract medications, lab values, or procedures.\n"
    "Rules:\n"
    "1. Expand clinical abbreviations accurately in `canonical_en` using context (e.g., SAH -> subarachnoid hemorrhage, "
    "ICH -> intracerebral hemorrhage or intracranial hypertension per context, SDH -> subdural hematoma, HTN -> hypertension, Afib -> atrial fibrillation, CKD -> chronic kidney disease).\n"
    "2. Mark negated findings as assertion='absent' (e.g. 'no hydrocephalus', 'denies seizures'), ruled-out/suspected as 'uncertain', prior history as 'historical', active/confirmed as 'present'.\n"
    "3. Deduplicate repeated mentions within the same segment; keep `mention` and `canonical_en` concise (<=6 words each, max 35 distinct clinical entities per segment).\n"
    "4. Output compact valid JSON matching the schema with no extra whitespace."
)

GUIDELINE_SYSTEM_PROMPT = (
    "You are a clinical practice guideline knowledge extractor for neurosurgery and neurology. "
    "From the given official guideline recommendation clause, extract all explicit medical entities (diseases, complications, "
    "symptoms, neuroimaging markers, procedures, medications) and every explicitly stated clinical relationship between them "
    "(complication_of, risk_factor_for, symptom_of, imaging_marker_of, indicated_for, contraindicated_in, screen_or_monitor_for, differential_diagnosis). "
    "Do not infer relationships not stated in the clause. Output strict JSON matching the schema."
)


def build_prompt(tokenizer, system_prompt: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def load_done_ids(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "record_id" in obj:
                    done.add(str(obj["record_id"]))
            except json.JSONDecodeError:
                continue
    return done


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    # Keep head and tail (preserves admission header/PMH and discharge diagnosis/impression)
    head = int(max_chars * 0.7)
    tail = max_chars - head
    return text[:head] + "\n...[TRUNCATED]...\n" + text[-tail:]


def parse_json_output(raw_text: str) -> tuple[dict | None, str | None]:
    txt = raw_text.strip()
    if not txt:
        return None, "empty_output"
    try:
        return json.loads(txt), None
    except json.JSONDecodeError as e:
        return None, f"json_error: {e}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--mode", choices=["clinical_dual", "single_text", "guideline"], default="clinical_dual")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="0 means all remaining records")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-input-chars", type=int, default=12000)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_done_ids(args.output_jsonl)

    records: list[dict] = []
    with args.input_jsonl.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < args.offset:
                continue
            if args.limit > 0 and len(records) >= args.limit:
                break
            row = json.loads(line)
            rid = str(row.get("note_id") or row.get("clause_id") or row.get("guideline_id") or f"row_{idx}")
            if rid in done_ids:
                continue
            row["_record_id"] = rid
            records.append(row)

    print(
        f"[extract_ner_vllm] model={args.model} mode={args.mode} "
        f"offset={args.offset} limit={args.limit} pending={len(records)} already_done={len(done_ids)}",
        flush=True,
    )
    if not records:
        print("[extract_ner_vllm] Nothing to do; exiting cleanly.", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_num_seqs=256,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=False,
        seed=args.seed,
    )

    schema = (
        GuidelineExtraction.model_json_schema()
        if args.mode == "guideline"
        else ClinicalExtraction.model_json_schema()
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
        structured_outputs=StructuredOutputsParams(json=schema),
    )

    t0 = time.time()
    n_written = 0
    n_errors = 0

    with args.output_jsonl.open("a", encoding="utf-8") as out_f:
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            prompts: list[str] = []
            prompt_meta: list[tuple[int, str]] = []

            for bi, rec in enumerate(batch):
                if args.mode == "clinical_dual":
                    base_txt = truncate_text(rec.get("baseline_text") or "", args.max_input_chars)
                    if base_txt:
                        prompts.append(
                            build_prompt(
                                tokenizer,
                                CLINICAL_SYSTEM_PROMPT,
                                f"Segment: ADMISSION_BASELINE (strictly pre-admission & presenting status)\n\n{base_txt}",
                            )
                        )
                        prompt_meta.append((bi, "baseline"))
                    course_txt = truncate_text(rec.get("course_text") or "", args.max_input_chars)
                    if course_txt:
                        prompts.append(
                            build_prompt(
                                tokenizer,
                                CLINICAL_SYSTEM_PROMPT,
                                f"Segment: HOSPITAL_COURSE (inpatient course, procedures, complications, discharge diagnosis)\n\n{course_txt}",
                            )
                        )
                        prompt_meta.append((bi, "course"))
                elif args.mode == "single_text":
                    txt = truncate_text(rec.get("text") or "", args.max_input_chars)
                    prompts.append(
                        build_prompt(
                            tokenizer,
                            CLINICAL_SYSTEM_PROMPT,
                            f"Segment: CLINICAL_CASE_SUMMARY\n\n{txt}",
                        )
                    )
                    prompt_meta.append((bi, "single"))
                else:
                    g_title = rec.get("title") or rec.get("guideline_title") or ""
                    clause_header = f"Guideline: {g_title} ({rec.get('guideline_id', '')})\nSection: {rec.get('section', '')}\nClause {rec.get('clause_id', '')}:"
                    txt = truncate_text(f"{clause_header}\n{rec.get('text', '')}", args.max_input_chars)
                    prompts.append(build_prompt(tokenizer, GUIDELINE_SYSTEM_PROMPT, txt))
                    prompt_meta.append((bi, "guideline"))

            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

            per_record: list[dict] = [{} for _ in batch]
            for (bi, view_name), out in zip(prompt_meta, outputs):
                gen_text = out.outputs[0].text if out.outputs else ""
                parsed, err = parse_json_output(gen_text)
                if err is not None:
                    n_errors += 1
                    per_record[bi][view_name] = {"entities": [], "parse_error": err}
                else:
                    per_record[bi][view_name] = parsed

            for bi, rec in enumerate(batch):
                out_row = {
                    "record_id": rec["_record_id"],
                    "source": rec.get("source"),
                    "subject_id": rec.get("subject_id"),
                    "hadm_id": rec.get("hadm_id"),
                    "hospital_id": rec.get("hospital_id"),
                    "hospital_meta": rec.get("hospital_meta"),
                    "disease_tag": rec.get("disease_tag"),
                    "split": rec.get("split"),
                    "stratum": rec.get("stratum"),
                    "note_service": rec.get("note_service"),
                    "unit_type": rec.get("unit_type"),
                    "demographics": rec.get("demographics"),
                    "outcomes": rec.get("outcomes"),
                    "billed_icd10_3char": rec.get("billed_icd10_3char"),
                    "billed_icd10_full": rec.get("billed_icd10_full"),
                    "model": args.model,
                    "mode": args.mode,
                    "extractions": per_record[bi],
                }
                if args.mode == "guideline":
                    out_row["guideline_id"] = rec.get("guideline_id")
                    out_row["clause_id"] = rec.get("clause_id")
                    out_row["section"] = rec.get("section")
                    out_row["domain"] = rec.get("domain")
                out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                n_written += 1

            out_f.flush()
            elapsed = time.time() - t0
            rate = n_written / max(elapsed, 1e-6)
            print(
                f"[extract_ner_vllm] done={n_written}/{len(records)} "
                f"parse_errors={n_errors} elapsed={elapsed:.1f}s rate={rate:.2f} rec/s",
                flush=True,
            )

    summary = {
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "model": args.model,
        "mode": args.mode,
        "written": n_written,
        "parse_errors": n_errors,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_path = args.output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
