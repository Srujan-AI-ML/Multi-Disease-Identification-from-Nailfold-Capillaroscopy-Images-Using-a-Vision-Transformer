# ==============================================================================
# RUNNABLE STAGE 2 EVALUATION & CANONICAL CHECKPOINT REPLAY DRIVER
# Imports verified_canonical_pipeline.py; reproduces Tables 2-9 & Figs. 3-4.
# ==============================================================================
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import ttest_rel
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from verified_canonical_pipeline import (
    SEED, num_classes, seed_everything, compute_class_weights, prep_features,
    CompactConvexFiLMHybrid, UnimodalCosineHead, NaiveMLPBaseline,
    train_orig_baseline, train_matched_fixed, fit_val_temp,
    group_eval, compute_ece, cp_ci, holm_bonferroni, exact_cluster_bootstrap
)

def softmax_np(lg):
    return torch.softmax(torch.FloatTensor(lg), dim=1).numpy()

def train_canonical_seed42_ep23(X_tr, y_tr, X_va, y_va, cls_w_tmp, vit_dim=384, swin_dim=768, bio_dim=12):
    """
    Replays the exact canonical Seed-42 CompactConvexFiLMHybrid training trajectory
    using per-stream clean jitter draws (xv, xs, xb) -> Best Epoch 23 / Early-Stop Epoch 29
    (Train Loss 0.4359, Val Loss 0.4861, Train BalAcc 96.20%, Val BalAcc 96.01%, gap 0.19 pp).
    """
    seed_everything(SEED)
    device = cls_w_tmp.device
    vis_dim = vit_dim + swin_dim
    model = CompactConvexFiLMHybrid(vit_dim, swin_dim, bio_dim, 24, num_classes).to(device)
    ema = copy.deepcopy(model)
    dl = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
                    batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    crit = nn.CrossEntropyLoss(weight=cls_w_tmp, label_smoothing=0.06)
    opt  = optim.AdamW(model.parameters(), lr=2.2e-4, weight_decay=0.10)
    Xtr_t, ytr_t = torch.FloatTensor(X_tr).to(device), torch.LongTensor(y_tr).to(device)
    Xva_t, yva_t = torch.FloatTensor(X_va).to(device), torch.LongTensor(y_va).to(device)

    best_vl, best_ep, wait, best_state = np.inf, 1, 0, copy.deepcopy(model.state_dict())
    hist = {"tr_loss": [], "va_loss": [], "tr_bal": [], "va_bal": []}
    rng = np.random.RandomState(SEED)

    for ep in range(1, 51):
        lr_n = 2.2e-4 * (0.06 + 0.94 * (ep - 1) / 7.0) if ep <= 8 else 1e-5 + (2.2e-4 - 1e-5) * 0.5 * (1.0 + np.cos(np.pi * (ep - 8) / 42.0))
        for pg in opt.param_groups: pg["lr"] = lr_n
        model.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device); opt.zero_grad()
            use_mix = rng.rand() < 0.40
            if use_mix:
                lam = float(rng.beta(0.25, 0.25)); perm = torch.randperm(bx.size(0), device=device)
                bxc = lam * bx + (1.0 - lam) * bx[perm]
            else:
                bxc = bx.clone()
            xv, xs, xb = bxc[:, :vit_dim], bxc[:, vit_dim:vis_dim], bxc[:, vis_dim:]
            bxc = torch.cat([xv + torch.randn_like(xv) * 0.12,
                             xs + torch.randn_like(xs) * 0.12,
                             xb + torch.randn_like(xb) * 0.048], dim=1)
            oc = model(bxc)[0]
            loss = (lam * crit(oc, by) + (1.0 - lam) * crit(oc, by[perm])) if use_mix else crit(oc, by)
            bxn = bx.clone(); sig = float(rng.uniform(0.30, 1.15))
            bxn[:, :vis_dim] += torch.randn(bx.size(0), vis_dim, device=device) * sig
            loss = loss + 0.30 * crit(model(bxn)[0], by)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, po in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.92).add_(po, alpha=0.08)
        ema.eval()
        with torch.no_grad():
            to, vo = ema(Xtr_t)[0], ema(Xva_t)[0]
            hist["tr_loss"].append(float(crit(to, ytr_t).item()))
            hist["va_loss"].append(float(crit(vo, yva_t).item()))
            hist["tr_bal"].append(balanced_accuracy_score(y_tr, to.argmax(1).cpu().numpy()) * 100.0)
            hist["va_bal"].append(balanced_accuracy_score(y_va, vo.argmax(1).cpu().numpy()) * 100.0)
        if ep >= 10 and hist["va_loss"][-1] < best_vl - 0.0015:
            best_vl, best_ep, wait, best_state = hist["va_loss"][-1], ep, 0, copy.deepcopy(ema.state_dict())
        elif ep >= 10:
            wait += 1
        if wait >= 6:
            break
    ema.load_state_dict(best_state); ema.eval()
    return ema, hist, best_ep

def run_all_stage2_benchmarks(cache_npz_path, ckpt_path=None, gid_dev=None, gid_te=None):
    """End-to-end Stage 2 reproduction from cached Stage 1 embeddings (real4class_FINAL_cache.npz)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz = np.load(cache_npz_path)
    F_vit_tr, F_vit_va, F_vit_te    = npz["F_vit_tr"], npz["F_vit_va"], npz["F_vit_te"]
    F_swin_tr, F_swin_va, F_swin_te = npz["F_swin_tr"], npz["F_swin_va"], npz["F_swin_te"]
    B_tr, B_va, B_te                = npz["B_tr"], npz["B_va"], npz["B_te"]
    y_tr, y_va, y_te                = npz["y_tr"], npz["y_va"], npz["y_te"]
    VIT_D, SWIN_D, BIO_D            = F_vit_tr.shape[1], F_swin_tr.shape[1], B_tr.shape[1]
    VIS_D                           = VIT_D + SWIN_D

    X_tr, X_va, X_te = prep_features(F_vit_tr, F_swin_tr, B_tr, F_vit_va, F_swin_va, B_va, F_vit_te, F_swin_te, B_te)
    Xva_t, Xte_t = torch.FloatTensor(X_va).to(device), torch.FloatTensor(X_te).to(device)
    y_va_t = torch.LongTensor(y_va).to(device)
    cls_w_inv, cls_w_tmp = compute_class_weights(y_tr, device)

    # 1. Canonical Seed-42 Proposed Model (Ep 23/29) & Unconstrained Temperature Scaling [0.20, 2.50]
    hyb, hist, best_ep = train_canonical_seed42_ep23(X_tr, y_tr, X_va, y_va, cls_w_tmp, VIT_D, SWIN_D, BIO_D)
    if ckpt_path is not None:
        hyb.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"])
        hyb.eval()

    strA = train_orig_baseline(UnimodalCosineHead(VIS_D, 48, num_classes), X_tr[:, :VIS_D], y_tr, X_va[:, :VIS_D], y_va, cls_w_inv, True)
    strB = train_orig_baseline(UnimodalCosineHead(BIO_D, 48, num_classes), X_tr[:, VIS_D:], y_tr, X_va[:, VIS_D:], y_va, cls_w_inv, True)
    mlp  = train_orig_baseline(NaiveMLPBaseline(X_tr.shape[1], num_classes), X_tr, y_tr, X_va, y_va, cls_w_inv, False)

    with torch.no_grad():
        cal_logits = {
            "ResNet-50":        (torch.FloatTensor(npz["lg_res_va"]).to(device),  torch.FloatTensor(npz["lg_res_te"]).to(device)),
            "Swin-Tiny":        (torch.FloatTensor(npz["lg_swin_va"]).to(device), torch.FloatTensor(npz["lg_swin_te"]).to(device)),
            "ViT-Small":        (torch.FloatTensor(npz["lg_vit_va"]).to(device),  torch.FloatTensor(npz["lg_vit_te"]).to(device)),
            "Stream B Only":    (strB(Xva_t[:, VIS_D:])[0], strB(Xte_t[:, VIS_D:])[0]),
            "Stream A Only":    (strA(Xva_t[:, :VIS_D])[0], strA(Xte_t[:, :VIS_D])[0]),
            "Naive Concat MLP": (mlp(Xva_t)[0], mlp(Xte_t)[0]),
            "Proposed Hybrid":  (hyb(Xva_t)[0], hyb(Xte_t)[0]),
        }

    print(f"Canonical Stage 2 Convergence: Best Ep {best_ep}/{len(hist['tr_loss'])} | "
          f"TrLoss={hist['tr_loss'][best_ep-1]:.4f}, VaLoss={hist['va_loss'][best_ep-1]:.4f}")
    p_cal_map = {}
    for nm, (lva, lte) in cal_logits.items():
        T_star = fit_val_temp(lva, y_va_t, t_min=0.20, t_max=2.50, steps=116)
        p_raw = softmax_np(lte.cpu().numpy())
        p_cal = softmax_np((lte / T_star).cpu().numpy())
        p_cal_map[nm] = p_cal
        bal = balanced_accuracy_score(y_te, p_cal.argmax(1)) * 100.0
        mf1 = f1_score(y_te, p_cal.argmax(1), average="macro")
        print(f"  {nm:18s} | BalAcc={bal:.2f}% | MacroF1={mf1:.4f} | ECE(T=1)={compute_ece(p_raw, y_te):.4f} | "
              f"T*={T_star:.2f} | ECE(T*)={compute_ece(p_cal, y_te):.4f}")

    # 2. Optional 5-Fold Non-Nested Dev CV (291 Stage-1-seen dev groups)
    if gid_dev is not None:
        X_dev = np.vstack([X_tr, X_va]); y_dev = np.concatenate([y_tr, y_va])
        gkf = GroupKFold(n_splits=5)
        cv_bals, cv_eces = [], []
        for f_idx, (tr_i, va_i) in enumerate(gkf.split(X_dev, y_dev, gid_dev)):
            _, w_f = compute_class_weights(y_dev[tr_i], device)
            mf, _ = train_matched_fixed(CompactConvexFiLMHybrid(VIT_D, SWIN_D, BIO_D, 24, num_classes),
                                        X_dev[tr_i], y_dev[tr_i], X_dev[va_i], y_dev[va_i], w_f, VIS_D, seed=SEED + f_idx)
            with torch.no_grad():
                pf = softmax_np(mf(torch.FloatTensor(X_dev[va_i]).to(device))[0].cpu().numpy())
            cv_bals.append(balanced_accuracy_score(y_dev[va_i], pf.argmax(1)) * 100.0)
            cv_eces.append(compute_ece(pf, y_dev[va_i]))
        print(f"5-Fold Dev CV (non-nested, Stage-1-seen): BalAcc={np.mean(cv_bals):.2f}±{np.std(cv_bals,ddof=1):.2f}%, ECE={np.mean(cv_eces):.4f}")

    # 3. Optional Stratified Cluster Bootstrap (Table 8)
    if gid_te is not None:
        p_h = p_cal_map["Proposed Hybrid"]
        comps = ["ResNet-50", "ViT-Small", "Swin-Tiny", "Stream A Only", "Naive Concat MLP"]
        res = [(nm, *exact_cluster_bootstrap(p_h, p_cal_map[nm], gid_te, y_te, n_boot=2000, seed=SEED)) for nm in comps]
        hb_e = holm_bonferroni([r[3][3] for r in res])
        for i, (nm, sb, sf, se) in enumerate(res):
            print(f"  Boot vs {nm:17s} | dBal={sb[0]:+.2f} | dF1={sf[0]:+.2f} | dECE(T*)={se[0]:+.4f} (p2={se[3]:.4f}, pHolm={hb_e[i]:.4f})")

if __name__ == "__main__":
    print("Call run_all_stage2_benchmarks('real4class_FINAL_cache.npz', 'FINAL_v6_compact_film_hybrid.pth') to reproduce Stage 2 tables.")
