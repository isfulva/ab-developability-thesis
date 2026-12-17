"""Unit and CUDA smoke tests for Phase 1 FiLM-MPNN v2, AntiBERTy, DataLoader, and trainer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from abdev.data.dataset import (
    AntibodyComplexDataset,
    collate_complex_batch,
    compute_interface_cdr_mask,
    crop_antigen_indices,
    load_antiberty_caches,
)
from abdev.eval.metrics import load_model_for_eval
from abdev.models.antiberty_encoder import RawAntiBERTyEncoder
from abdev.models.film_mpnn import BoundedResidualFiLM, FiLMProteinMPNN
from abdev.models.protein_mpnn import (
    UNK_AA_IDX,
    ProteinMPNN,
    _build_backward_masks,
    build_decoding_order,
    cat_neighbors_nodes,
)
from abdev.train.trainer import _build_schedulers, compute_per_complex_cdr_nll, train_phase1

VANILLA_CKPT = "/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/vanilla_model_weights/v_48_020.pt"
ABMPNN_CKPT = "/mnt/data4T/ZhangXuanZhe/AbMPNN/abmpnn.pt"
PAIRED_DIR = "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/data/paired_hl_6cdr"
VHH_DIR = "/mnt/data4T_2/ZhangXuanZhe/ab_developability_thesis/data/vhh_3cdr"


def _naive_reference_sample(
    model: FiLMProteinMPNN,
    X: torch.Tensor,
    S_true: torch.Tensor,
    mask: torch.Tensor,
    chain_M: torch.Tensor,
    residue_idx: torch.Tensor,
    chain_encoding_all: torch.Tensor,
    bert_features: torch.Tensor,
    ab_mask: torch.Tensor,
    randn: torch.Tensor,
    greedy: bool = True,
) -> dict[str, torch.Tensor]:
    """Reference unoptimized step-by-step sampling from step 0 to N_nodes - 1."""
    film_params = model._compute_film_params(bert_features, ab_mask)
    h_V, h_E, E_idx = model.encode(X, mask, residue_idx, chain_encoding_all, film_params=film_params)
    chain_mask = chain_M * mask
    decoding_order = build_decoding_order(chain_mask, randn=randn, mode="random")
    mask_bw, mask_fw = _build_backward_masks(decoding_order, E_idx, mask)

    B, N_nodes, H = h_V.shape
    h_S = torch.zeros_like(h_V)
    S = torch.zeros((B, N_nodes), dtype=torch.long, device=X.device)
    h_V_stack = [h_V] + [torch.zeros_like(h_V) for _ in model.decoder_layers]

    h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)
    h_EXV_encoder_fw = mask_fw * h_EXV_encoder
    all_probs = torch.zeros((B, N_nodes, model.num_letters), device=X.device)

    K = E_idx.shape[-1]
    h_E_dim = h_E.shape[-1]
    h_EXV_dim = h_EXV_encoder_fw.shape[-1]

    for t_ in range(N_nodes):
        t = decoding_order[:, t_]
        cm_g = torch.gather(chain_mask, 1, t[:, None])
        m_g = torch.gather(mask, 1, t[:, None])
        if (m_g > 0.5).any():
            idx_e = t[:, None, None].expand(-1, 1, K)
            idx_he = t[:, None, None, None].expand(-1, 1, K, h_E_dim)
            idx_exv = t[:, None, None, None].expand(-1, 1, K, h_EXV_dim)
            idx_h = t[:, None, None].expand(-1, 1, H)

            E_idx_t = torch.gather(E_idx, 1, idx_e)
            h_E_t = torch.gather(h_E, 1, idx_he)
            h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
            h_EXV_t = torch.gather(h_EXV_encoder_fw, 1, idx_exv)
            mask_bw_t = torch.gather(mask_bw, 1, t[:, None, None, None].expand(-1, 1, K, 1))

            for l_idx, layer in enumerate(model.decoder_layers):
                h_ESV_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
                h_V_t = torch.gather(h_V_stack[l_idx], 1, idx_h)
                h_ESV_t = mask_bw_t * h_ESV_dec_t + h_EXV_t
                gamma, beta = (film_params.get(f"dec{l_idx}", (None, None)) if film_params else (None, None))
                gamma_t = torch.gather(gamma, 1, idx_h) if gamma is not None else None
                beta_t = torch.gather(beta, 1, idx_h) if beta is not None else None
                h_V_stack[l_idx + 1].scatter_(
                    1, idx_h, layer(h_V_t, h_ESV_t, mask_V=m_g, gamma=gamma_t, beta=beta_t)
                )

            h_V_final = torch.gather(h_V_stack[-1], 1, idx_h)[:, 0, :]
            logits = model.W_out(h_V_final).clone()
            logits[:, UNK_AA_IDX] = -1e9
            probs = F.softmax(logits, dim=-1)
            S_pred = logits.argmax(dim=-1, keepdim=True)
            all_probs.scatter_(1, t[:, None, None].expand(-1, 1, model.num_letters), (cm_g.unsqueeze(-1) * probs.unsqueeze(1)))
        else:
            S_pred = torch.gather(S_true, 1, t[:, None])

        S_true_g = torch.gather(S_true, 1, t[:, None])
        S_t = torch.where(cm_g > 0.5, S_pred, S_true_g).long()
        h_S.scatter_(1, t[:, None, None].expand(-1, 1, H), model.W_s(S_t))
        S.scatter_(1, t[:, None], S_t)
    return {"S": S, "probs": all_probs}


class TestPhase1Models(unittest.TestCase):
    def test_1_checkpoint_loading_strict(self) -> None:
        for path in (VANILLA_CKPT, ABMPNN_CKPT):
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            base = ProteinMPNN(k_neighbors=48, dropout=0.0, augment_eps=0.0)
            base.load_state_dict(ckpt["model_state_dict"], strict=True)

            film = FiLMProteinMPNN(k_neighbors=48, dropout=0.0, film_layers=("enc0", "enc1", "enc2", "dec0"))
            film.load_pretrained_mpnn(path)

    def test_2_augment_eps_train_vs_eval(self) -> None:
        torch.manual_seed(0)
        m = ProteinMPNN(k_neighbors=48, dropout=0.0, augment_eps=0.5)
        X = torch.randn(1, 20, 4, 3)
        mask = torch.ones(1, 20)
        ridx = torch.arange(20).unsqueeze(0)
        cenc = torch.ones(1, 20, dtype=torch.long)

        m.eval()
        e1, _ = m.features(X, mask, ridx, cenc)
        e2, _ = m.features(X, mask, ridx, cenc)
        self.assertEqual((e1 - e2).abs().max().item(), 0.0)

        m.train()
        e3, _ = m.features(X, mask, ridx, cenc)
        e4, _ = m.features(X, mask, ridx, cenc)
        self.assertGreater((e3 - e4).abs().max().item(), 1e-3)

    def test_3_zero_init_identity_antigen_guard_and_gradients(self) -> None:
        torch.manual_seed(7)
        B, L = 2, 48
        X = torch.randn(B, L, 4, 3) * 5.0
        S = torch.randint(0, 20, (B, L))
        mask = torch.ones(B, L)
        chain_labels = torch.tensor([[0] * 16 + [1] * 16 + [2] * 16] * B)
        cenc = torch.tensor([[1] * 16 + [2] * 16 + [3] * 16] * B)
        ridx = torch.arange(L).unsqueeze(0).expand(B, -1)
        chain_M = torch.zeros(B, L)
        chain_M[:, 5:12] = 1.0
        ab_mask = chain_labels < 2
        bert_feats = torch.randn(B, L, 512)
        randn = torch.randn(B, L)

        base = ProteinMPNN(k_neighbors=16, dropout=0.0, augment_eps=0.0)
        ckpt = torch.load(VANILLA_CKPT, map_location="cpu", weights_only=False)
        base.load_state_dict(ckpt["model_state_dict"], strict=True)
        base.eval()

        for layers in (("enc0",), ("enc0", "enc1", "enc2"), ("enc0", "enc1", "enc2", "dec0")):
            film = FiLMProteinMPNN(
                k_neighbors=16, dropout=0.0, augment_eps=0.0,
                film_layers=layers, freeze_mpnn=False,
            )
            film.load_pretrained_mpnn(VANILLA_CKPT)
            film.eval()

            for name, gen in film.film_generators.items():
                gamma, beta = gen(bert_feats, ab_mask=ab_mask)
                self.assertEqual((gamma[:, 32:] - 1.0).abs().max().item(), 0.0, msg=name)
                self.assertEqual(beta[:, 32:].abs().max().item(), 0.0, msg=name)

            lp_base = base(X, S, mask, chain_M, ridx, cenc, randn=randn)
            lp_film = film(X, S, mask, chain_M, ridx, cenc, bert_features=bert_feats, ab_mask=ab_mask, randn=randn)
            self.assertLess((lp_base - lp_film).abs().max().item(), 1e-6, msg=str(layers))

            # Verify non-zero gradients reach every FiLM layer (proving no zero-init h_V dead path)
            film.train()
            lp_grad = film(X, S, mask, chain_M, ridx, cenc, bert_features=bert_feats, ab_mask=ab_mask, randn=randn)
            loss = compute_per_complex_cdr_nll(lp_grad, S, chain_M)
            loss.backward()
            for name, gen in film.film_generators.items():
                grad_norm = float(gen.fc2.weight.grad.abs().sum().item())
                self.assertGreater(grad_norm, 0.0, msg=f"Zero gradient on {name}.fc2.weight")

    def test_4_vectorized_sample_matches_naive_and_handles_dec_film(self) -> None:
        torch.manual_seed(11)
        B, L = 2, 36
        X = torch.randn(B, L, 4, 3) * 4.0
        S_true = torch.randint(0, 20, (B, L))
        mask = torch.ones(B, L)
        mask[0, -4:] = 0.0  # Simulate padding/missing residues
        chain_M = torch.zeros(B, L)
        chain_M[0, 6:12] = 1.0
        chain_M[1, 10:15] = 1.0
        ridx = torch.arange(L).unsqueeze(0).expand(B, -1)
        cenc = torch.ones(B, L, dtype=torch.long)
        ab_mask = torch.ones(B, L, dtype=torch.bool)
        bert_feats = torch.randn(B, L, 512)
        randn = torch.randn(B, L)

        film = FiLMProteinMPNN(
            k_neighbors=16, dropout=0.0, augment_eps=0.0,
            film_layers=("enc0", "enc1", "dec0", "dec1", "dec2"),
        )
        # Perturb fc2 away from 0 to exercise non-trivial multi-layer encoder+decoder FiLM
        with torch.no_grad():
            for gen in film.film_generators.values():
                gen.fc2.weight.normal_(std=0.1)
                gen.fc2.bias.normal_(std=0.05)
        film.eval()

        fast = film.sample(
            X, S_true, mask, chain_M, ridx, cenc,
            bert_features=bert_feats, ab_mask=ab_mask, randn=randn, greedy=True, omit_unk=True,
        )
        naive = _naive_reference_sample(
            film, X, S_true, mask, chain_M, ridx, cenc,
            bert_features=bert_feats, ab_mask=ab_mask, randn=randn, greedy=True,
        )

        self.assertTrue(torch.equal(fast["S"], naive["S"]))
        self.assertLess((fast["probs"] - naive["probs"]).abs().max().item(), 1e-5)
        self.assertEqual(int((fast["S"][chain_M > 0.5] == UNK_AA_IDX).sum()), 0)
        # Fixed positions must keep ground truth exactly
        self.assertTrue(torch.equal(fast["S"][chain_M < 0.5], S_true[chain_M < 0.5]))

    def test_5_dynamic_cropping_and_mixed_batch_dataset(self) -> None:
        paired_ds = AntibodyComplexDataset(PAIRED_DIR, split="test", crop_radius=25.0, max_ag_residues=512, max_samples=6)
        vhh_ds = AntibodyComplexDataset(VHH_DIR, split="test", crop_radius=25.0, max_ag_residues=512, max_samples=4)
        mixed_ds = AntibodyComplexDataset([PAIRED_DIR, VHH_DIR], split="test", crop_radius=25.0, max_ag_residues=512)

        # Verify dynamic cropping preserves residue_idx & chain_encoding and drop_antigen preserves interface_cdr_mask
        item_p = paired_ds[0]
        raw_p = torch.load(paired_ds.entries[0]["pt_path"], map_location="cpu", weights_only=False)
        keep_idx = crop_antigen_indices(
            raw_p["coords"], raw_p["mask"], raw_p["chain_labels"], crop_radius=25.0, max_ag_residues=512
        )
        self.assertTrue(torch.equal(item_p["residue_idx"], raw_p["residue_idx"][keep_idx]))
        self.assertTrue(torch.equal(item_p["chain_encoding"], raw_p["chain_encoding"][keep_idx]))

        paired_no_ag = AntibodyComplexDataset(PAIRED_DIR, split="test", crop_radius=25.0, drop_antigen=True, max_samples=6)
        item_no_ag = paired_no_ag[0]
        ab_len = int((raw_p["chain_labels"] < 2).sum())
        self.assertEqual(int(item_no_ag["coords"].shape[0]), ab_len)
        self.assertTrue(torch.equal(item_no_ag["interface_cdr_mask"], item_p["interface_cdr_mask"][:ab_len]))

        # Mixed batch auto-detects paired_hl + vhh
        batch = collate_complex_batch([paired_ds[0], vhh_ds[0]])
        self.assertEqual(batch["has_light_chain"], [True, False])
        self.assertEqual(batch["modality"], ["paired_hl", "vhh"])
        self.assertGreater(len(mixed_ds), len(paired_ds))

    def test_6_cuda_smoke_train_16_samples(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        device = torch.device("cuda")
        ds = AntibodyComplexDataset(PAIRED_DIR, split="train", crop_radius=25.0, max_ag_residues=512, max_samples=16)
        dl = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_complex_batch)
        encoder = RawAntiBERTyEncoder(use_bf16=True).to(device)

        model = FiLMProteinMPNN(
            k_neighbors=48, dropout=0.1, augment_eps=0.1,
            film_layers=("enc0", "enc1", "enc2"), freeze_mpnn=False,
        )
        model.load_pretrained_mpnn(VANILLA_CKPT)
        model.to(device)
        opt = torch.optim.AdamW(model.get_param_groups(film_lr=2e-3, mpnn_lr=2e-4))

        losses = []
        model.train()
        for _ in range(3):
            step_loss = 0.0
            for raw_batch in dl:
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in raw_batch.items()}
                bert_feats = encoder.encode_complex_batch(
                    batch["h_masked_seq"], batch["l_masked_seq"], batch["has_light_chain"], batch["lengths"], device=device
                )
                opt.zero_grad(set_to_none=True)
                lp = model(
                    X=batch["coords"],
                    S=batch["seq_labels"],
                    mask=batch["mask"],
                    chain_M=batch["design_mask"],
                    residue_idx=batch["residue_idx"],
                    chain_encoding_all=batch["chain_encoding"],
                    bert_features=bert_feats,
                    ab_mask=batch["ab_mask"],
                )
                loss = compute_per_complex_cdr_nll(lp, batch["seq_labels"], batch["design_mask"])
                loss.backward()
                opt.step()
                step_loss += float(loss.item())
            losses.append(step_loss / len(dl))

        self.assertLess(losses[-1], losses[0], msg=f"Smoke loss failed to drop: {losses}")

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "smoke.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {"film_layers": ["enc0", "enc1", "enc2"], "k_neighbors": 48},
                },
                ckpt_p,
            )
            reloaded, _ = load_model_for_eval("film_mpnn", ckpt_p, device)
            self.assertEqual(tuple(reloaded.film_layers), ("enc0", "enc1", "enc2"))


    def test_7_preload_exact_match(self) -> None:
        caches = load_antiberty_caches(PAIRED_DIR)
        ds_lazy = AntibodyComplexDataset(
            PAIRED_DIR, split="val", crop_radius=25.0, max_ag_residues=512,
            antiberty_caches=caches, max_samples=6, preload=False,
        )
        ds_pre = AntibodyComplexDataset(
            PAIRED_DIR, split="val", crop_radius=25.0, max_ag_residues=512,
            antiberty_caches=caches, max_samples=6, preload=True,
        )
        self.assertEqual(len(ds_lazy), len(ds_pre))
        for i in range(len(ds_lazy)):
            a, b = ds_lazy[i], ds_pre[i]
            for key in ("coords", "mask", "chain_labels", "chain_encoding", "residue_idx", "seq_labels", "cdr_region_id", "cdr_mask", "interface_cdr_mask", "bert_features"):
                self.assertTrue(torch.equal(a[key], b[key]), msg=f"Mismatch on {key} idx={i}")


    def test_8_trainer_grad_accum_steps(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ds_tr = AntibodyComplexDataset(PAIRED_DIR, split="train", crop_radius=25.0, max_ag_residues=512, max_samples=10, preload=True)
        ds_va = AntibodyComplexDataset(PAIRED_DIR, split="val", crop_radius=25.0, max_ag_residues=512, max_samples=4, preload=True)
        tr_dl = DataLoader(ds_tr, batch_size=4, shuffle=False, collate_fn=collate_complex_batch)
        va_dl = DataLoader(ds_va, batch_size=4, shuffle=False, collate_fn=collate_complex_batch)

        model = FiLMProteinMPNN(k_neighbors=48, dropout=0.1, augment_eps=0.1, film_layers=(), freeze_mpnn=False)
        model.load_pretrained_mpnn(VANILLA_CKPT)
        model.to(device)

        cfg = {
            "exp_name": "test_grad_accum",
            "epochs": 2,
            "warmup_epochs": 1,
            "early_stopping_patience": 5,
            "grad_accum_steps": 2,
            "film_lr": 1e-3,
            "mpnn_lr": 1e-4,
            "weight_decay": 1e-2,
            "val_seeds": 1,
            "seed": 42,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_accum"
            summary = train_phase1(model, tr_dl, va_dl, out_dir, cfg, device=device, repo_dir=Path(__file__).resolve().parent.parent)
            for fname in ("best.pt", "last.pt", "train_log.csv", "train_summary.json", "run_meta.json"):
                self.assertTrue((out_dir / fname).exists(), msg=f"Missing {fname}")
            self.assertEqual(summary["epochs_completed"], 2)


    def test_9_backward_mask_exact_equivalence(self) -> None:
        torch.manual_seed(123)
        B, L, K = 3, 64, 16
        decoding_order = torch.stack([torch.randperm(L) for _ in range(B)], dim=0)
        E_idx = torch.randint(0, L, (B, L, K))
        mask = (torch.rand(B, L) > 0.15).float()

        bw_fast, fw_fast = _build_backward_masks(decoding_order, E_idx, mask)

        perm_rev = F.one_hot(decoding_order, num_classes=L).float()
        tri = 1.0 - torch.triu(torch.ones((L, L)))
        order_mask_bw = torch.einsum("ij,biq,bjp->bqp", tri, perm_rev, perm_rev)
        mask_attend = torch.gather(order_mask_bw, 2, E_idx).unsqueeze(-1)
        mask_1D = mask.view(B, L, 1, 1)
        bw_ref = mask_1D * mask_attend
        fw_ref = mask_1D * (1.0 - mask_attend)

        self.assertTrue(torch.equal(bw_fast, bw_ref))
        self.assertTrue(torch.equal(fw_fast, fw_ref))



    def test_10_plateau_scheduler_and_cosine_compat(self) -> None:
        p1 = torch.nn.Parameter(torch.zeros(2))
        p2 = torch.nn.Parameter(torch.zeros(2))
        opt_cos = torch.optim.AdamW([{"params": [p1], "lr": 1e-3}, {"params": [p2], "lr": 1e-4}])
        mode_c, step_c, plat_c = _build_schedulers(opt_cos, {"epochs": 10, "warmup_epochs": 2, "lr_scheduler": "cosine"}, optim_steps_per_epoch=2)
        self.assertEqual(mode_c, "cosine")
        self.assertIsNone(plat_c)
        self.assertAlmostEqual(opt_cos.param_groups[0]["lr"], 2.5e-4, places=8)
        for _ in range(4):
            opt_cos.step()
            step_c.step()
        self.assertAlmostEqual(opt_cos.param_groups[0]["lr"], 1e-3, places=7)

        q1 = torch.nn.Parameter(torch.zeros(2))
        q2 = torch.nn.Parameter(torch.zeros(2))
        opt_p = torch.optim.AdamW([{"params": [q1], "lr": 1e-3}, {"params": [q2], "lr": 1e-4}])
        cfg_p = {"epochs": 20, "warmup_epochs": 1, "lr_scheduler": "plateau", "plateau_factor": 0.2, "plateau_patience": 2, "min_lr_ratio": 0.01}
        mode_p, step_p, plat_p = _build_schedulers(opt_p, cfg_p, optim_steps_per_epoch=2)
        self.assertEqual(mode_p, "plateau")
        self.assertIsNotNone(plat_p)
        for _ in range(2):
            opt_p.step()
            step_p.step()
        self.assertAlmostEqual(opt_p.param_groups[0]["lr"], 1e-3, places=8)
        self.assertAlmostEqual(opt_p.param_groups[1]["lr"], 1e-4, places=8)

        plat_p.step(1.00)
        self.assertAlmostEqual(opt_p.param_groups[0]["lr"], 1e-3, places=8)
        for _ in range(3):
            plat_p.step(1.00)
        self.assertAlmostEqual(opt_p.param_groups[0]["lr"], 2e-4, places=8)
        self.assertAlmostEqual(opt_p.param_groups[1]["lr"], 2e-5, places=8)
        for _ in range(10):
            plat_p.step(1.00)
        self.assertAlmostEqual(opt_p.param_groups[0]["lr"], 1e-5, places=8)
        self.assertAlmostEqual(opt_p.param_groups[1]["lr"], 1e-6, places=9)


if __name__ == "__main__":
    unittest.main()
