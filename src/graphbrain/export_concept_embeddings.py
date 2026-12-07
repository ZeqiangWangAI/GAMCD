#!/usr/bin/env python3
"""Export normalized BioLORD-2023-M semantic embeddings for all public ICD-10 3-char and HPO concepts.

Uses strictly public ontology metadata (ICD-10 titles + HPO names/definitions) — ZERO patient data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_ontology_texts(icd3_path: Path, hpo_path: Path) -> tuple[list[str], list[str]]:
    keys: list[str] = []
    texts: list[str] = []

    n_icd = 0
    with icd3_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            code = str(r.get("code_3char") or r.get("code3") or r.get("code") or "").strip()
            title = str(r.get("description") or r.get("title") or r.get("name") or "").strip()
            if code and title:
                keys.append(f"ICD:{code}")
                texts.append(f"Disease or diagnosis: {title}")
                n_icd += 1

    n_hpo = 0
    with hpo_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            hid = str(r.get("hpo_id") or r.get("id") or "").strip()
            name = str(r.get("name") or "").strip()
            defn = str(r.get("definition") or "").strip()
            if hid and name:
                keys.append(f"HPO:{hid}")
                desc = f"Clinical phenotype or finding: {name}"
                if defn:
                    desc += f". {defn[:220]}"
                texts.append(desc)
                n_hpo += 1

    if n_icd < 1500 or n_hpo < 15000:
        raise RuntimeError(f"Unexpected ontology catalog counts: n_icd={n_icd}, n_hpo={n_hpo}")
    print(f"[BioLORD-Export] Loaded {n_icd} ICD-10 3-char + {n_hpo} HPO = {len(keys)} total ontology concepts")
    return keys, texts


def encode_texts(model_name: str, texts: list[str], batch_size: int = 256, device: str = "cuda") -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--icd3-catalog", type=Path, required=True)
    parser.add_argument("--hpo-catalog", type=Path, required=True)
    parser.add_argument("--model", type=str, default="FremyCompany/BioLORD-2023-M")
    parser.add_argument("--output-npz", type=Path, required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    keys, texts = load_ontology_texts(args.icd3_catalog, args.hpo_catalog)
    emb = encode_texts(args.model, texts, device=device)
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        keys=np.array(keys, dtype=object),
        embeddings=emb,
    )
    print(f"[BioLORD-Export] Encoded {len(keys)} public ontology concepts -> {emb.shape} saved to {args.output_npz}")


if __name__ == "__main__":
    main()
