#!/usr/bin/env python3
"""Subgroup clinical fairness & calibration audit (Age <65 vs >=65, Female vs Male)
comparing ERM, GuidelineOnly, RawGraph, and GAMCD on OOD validation splits (zero locked_test).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from graphbrain.ood_debias_models import (
    load_eb_graphs,
    load_dataset_tensors,
    BaseClinicalNet,
    GAMCDNet,
    seed_everything,
    fit_temperature,
    eval_metrics,
    roc_auc_score,
)
import torch.nn.functional as F


def eval_subgroups_for_task(
    name: str,
    train_p: Path,
    val_p: Path,
    gamcd_npz: Path,
    guide_graph: Path,
    train_stratum: str | None = None,
    val_stratum: str | None = None,
    seeds: list[int] = [11, 22, 33],
) -> dict:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    vocab, A_cons, A_blind, A_spur, A_raw = load_eb_graphs(gamcd_npz, gamcd_npz.parent / "all_edges.jsonl", guide_graph)
    X_tr, Z_tr, y_tr, e_tr, tr_envs, _ = load_dataset_tensors(
        [train_p], vocab, "mortality", "normalized", "baseline", allow_locked_test=False, stratum_filter=train_stratum
    )
    X_va, Z_va, y_va, e_va, va_envs, _ = load_dataset_tensors(
        [val_p], vocab, "mortality", "normalized", "baseline", allow_locked_test=False, stratum_filter=val_stratum
    )
    seen_mask = (X_tr.sum(axis=0) >= 10).astype(np.float32)
    is_hpo = torch.tensor([1.0 if k.startswith("HPO:") else 0.0 for k in vocab], dtype=torch.float32, device=device)
    src_deg = float(X_tr.sum(axis=1).mean())

    X_tr_d, Z_tr_d, y_tr_d, e_tr_d = [torch.from_numpy(a).to(device) for a in (X_tr, Z_tr, y_tr, e_tr)]
    X_va_d, Z_va_d = torch.from_numpy(X_va).to(device), torch.from_numpy(Z_va).to(device)

    # Demographic masks on Val (Z[:,0] = (age-60)/20 => age>=65 iff Z[:,0] >= 0.25)
    sub_masks = {
        "Age < 65": Z_va[:, 0] < 0.25,
        "Age >= 65": Z_va[:, 0] >= 0.25,
        "Male": Z_va[:, 1] > 0.5,
        "Female": Z_va[:, 2] > 0.5,
    }

    out = {"task": name, "subgroups": {}}
    for method in ["ERM", "GuidelineOnly", "RawGraph", "GAMCD"]:
        per_sub = {k: [] for k in sub_masks}
        per_sub["Overall"] = []
        for seed in seeds:
            seed_everything(seed)
            V = len(vocab)
            if method == "ERM":
                model = BaseClinicalNet(V, 3).to(device)
            elif method == "GuidelineOnly":
                model = GAMCDNet(V, 3, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, mode="guideline_only").to(device)
            elif method == "RawGraph":
                model = GAMCDNet(V, 3, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, mode="raw_graph").to(device)
            else:
                model = GAMCDNet(V, 3, A_cons, A_blind, A_spur, seen_mask, A_raw=A_raw, mode="gamcd").to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
            rng = np.random.RandomState(seed)
            perm = rng.permutation(len(y_tr))
            n_es = max(int(0.15 * len(y_tr)), 200)
            es_t = torch.from_numpy(perm[:n_es]).to(device)
            fit_t = torch.from_numpy(perm[n_es:]).to(device)
            y_es_np = y_tr[perm[:n_es]]
            do_drop = (src_deg > 8.0) and (method != "ERM")
            best_auc, best_st = -1.0, None

            for ep in range(25):
                model.train()
                order = fit_t[torch.randperm(len(fit_t), device=device)]
                ann = min(1.0, (ep + 1) / 6.0)
                for s0 in range(0, len(order), 512):
                    b = order[s0 : s0 + 512]
                    if len(b) < 16:
                        continue
                    xb, zb, yb = X_tr_d[b], Z_tr_d[b], y_tr_d[b]
                    if do_drop:
                        pk = torch.empty((len(xb), 1), device=device).uniform_(0.35, 1.0)
                        mk = (torch.rand_like(xb) < pk).float()
                        dh = (torch.rand((len(xb), 1), device=device) < 0.30).float()
                        xb = xb * mk * (1.0 - dh * is_hpo.unsqueeze(0))
                    opt.zero_grad()
                    lg, _ = model(xb, zb)
                    loss = F.binary_cross_entropy_with_logits(lg, yb)
                    if method == "GAMCD":
                        ls, _, li = model.structural_losses(use_spur_orth=True, use_inv_lap=True, use_node_att=False)
                        loss = loss + ann * (0.015 * ls + 0.03 * li)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                model.eval()
                with torch.inference_mode():
                    pe = torch.sigmoid(model(X_tr_d[es_t], Z_tr_d[es_t])[0]).cpu().numpy()
                    auc = roc_auc_score(y_es_np, pe)
                    if auc > best_auc:
                        best_auc = auc
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            model.eval()
            with torch.inference_mode():
                les = model(X_tr_d[es_t], Z_tr_d[es_t])[0].cpu().numpy()
                lva = model(X_va_d, Z_va_d)[0].cpu().numpy()
            temp = fit_temperature(les, y_es_np)
            pva = 1.0 / (1.0 + np.exp(-np.clip(lva / temp, -30, 30)))
            per_sub["Overall"].append(eval_metrics(y_va, pva))
            for sk, sm in sub_masks.items():
                if sm.sum() >= 50 and len(np.unique(y_va[sm])) > 1:
                    per_sub[sk].append(eval_metrics(y_va[sm], pva[sm]))

        out["subgroups"][method] = {
            sk: {
                "auroc": round(float(np.mean([x["auroc"] for x in vals])), 4),
                "auprc": round(float(np.mean([x["auprc"] for x in vals])), 4),
                "ece": round(float(np.mean([x["ece"] for x in vals])), 4),
            }
            for sk, vals in per_sub.items() if vals
        }
    return out


def main() -> None:
    norm = Path("data/extracted/full_v1/normalized")
    gg = Path("data/extracted/full_v1/guidelines/guideline_consensus_graph.json")
    r1 = eval_subgroups_for_task(
        "MIMIC_NSURG_to_Other_CrossDept",
        norm / "mimic_train_norm.jsonl",
        norm / "mimic_val_norm.jsonl",
        Path("data/extracted/full_v1/experiments/gamcd_text_baseline_mimic_only/gamcd_matrices.npz"),
        gg,
        train_stratum="NSURG_SERVICE",
        val_stratum="NEURO_DX_OTHER_SERVICE",
    )
    r2 = eval_subgroups_for_task(
        "Strict_MIMIC_to_eICU_CrossSystem",
        norm / "mimic_train_norm.jsonl",
        norm / "eicu_val_norm.jsonl",
        Path("data/extracted/full_v1/experiments/gamcd_text_baseline_mimic_only/gamcd_matrices.npz"),
        gg,
    )
    res = {"tasks": [r1, r2]}
    Path("results/subgroup_fairness_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
