"""Multi-layer zero-init bounded-residual FiLM conditioning for ProteinMPNN."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from abdev.models.protein_mpnn import ProteinMPNN

VALID_FILM_LAYERS = ("enc0", "enc1", "enc2", "dec0", "dec1", "dec2")


class BoundedResidualFiLM(nn.Module):
    """Maps sequence embeddings to identity-initialized bounded (gamma, beta) with antigen guard."""

    def __init__(
        self,
        bert_dim: int = 512,
        mpnn_dim: int = 128,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        scale_gamma: float = 0.5,
        scale_beta: float = 0.5,
    ) -> None:
        super().__init__()
        self.bert_dim = bert_dim
        self.mpnn_dim = mpnn_dim
        self.hidden_dim = hidden_dim
        self.scale_gamma = float(scale_gamma)
        self.scale_beta = float(scale_beta)

        self.fc1 = nn.Linear(bert_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, mpnn_dim * 2)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        # Strict zero-init on output projection ensures gamma=1, beta=0 at initialization
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        bert_features: torch.Tensor,
        ab_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.drop(self.act(self.norm(self.fc1(bert_features))))
        raw = self.fc2(h)
        dg, db = torch.chunk(raw, 2, dim=-1)
        gamma = 1.0 + self.scale_gamma * torch.tanh(dg)
        beta = self.scale_beta * torch.tanh(db)

        if ab_mask is not None:
            mask_3d = ab_mask.unsqueeze(-1).bool()
            gamma = torch.where(mask_3d, gamma, torch.ones_like(gamma))
            beta = torch.where(mask_3d, beta, torch.zeros_like(beta))
        return gamma, beta


class FiLMProteinMPNN(ProteinMPNN):
    """ProteinMPNN conditioned via multi-layer post-norm1 BoundedResidualFiLM adapters."""

    def __init__(
        self,
        num_letters: int = 21,
        node_features: int = 128,
        edge_features: int = 128,
        hidden_dim: int = 128,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        vocab: int = 21,
        k_neighbors: int = 48,
        augment_eps: float = 0.0,
        dropout: float = 0.1,
        bert_dim: int = 512,
        film_hidden_dim: int = 64,
        film_scale_gamma: float = 0.5,
        film_scale_beta: float = 0.5,
        film_layers: Iterable[str] = ("enc0",),
        freeze_mpnn: bool = False,
        decoding_mode: str = "random",
    ) -> None:
        super().__init__(
            num_letters=num_letters,
            node_features=node_features,
            edge_features=edge_features,
            hidden_dim=hidden_dim,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            vocab=vocab,
            k_neighbors=k_neighbors,
            augment_eps=augment_eps,
            dropout=dropout,
        )
        film_layers_list = list(film_layers)
        for name in film_layers_list:
            if name not in VALID_FILM_LAYERS:
                raise ValueError(f"Invalid FiLM layer name '{name}'; valid: {VALID_FILM_LAYERS}")

        self.bert_dim = bert_dim
        self.film_layers = tuple(film_layers_list)
        self.freeze_mpnn = bool(freeze_mpnn)
        self.decoding_mode = str(decoding_mode)

        self.film_generators = nn.ModuleDict({
            name: BoundedResidualFiLM(
                bert_dim=bert_dim,
                mpnn_dim=hidden_dim,
                hidden_dim=film_hidden_dim,
                dropout=dropout,
                scale_gamma=film_scale_gamma,
                scale_beta=film_scale_beta,
            )
            for name in self.film_layers
        })

        self._apply_freeze_policy()

    def _mpnn_modules(self) -> list[nn.Module]:
        return [
            self.features,
            self.W_e,
            self.encoder_layers,
            self.W_s,
            self.decoder_layers,
            self.W_out,
        ]

    def _apply_freeze_policy(self) -> None:
        for mod in self._mpnn_modules():
            for p in mod.parameters():
                p.requires_grad = not self.freeze_mpnn
        for p in self.film_generators.parameters():
            p.requires_grad = True

    def load_pretrained_mpnn(self, checkpoint_path: str | Path) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt)
        incompat = self.load_state_dict(sd, strict=False)
        if incompat.unexpected_keys:
            raise RuntimeError(f"Unexpected keys loading MPNN checkpoint: {incompat.unexpected_keys}")
        expected_missing = {
            k for k in self.state_dict().keys() if k.startswith("film_generators.")
        }
        if set(incompat.missing_keys) != expected_missing:
            raise RuntimeError(
                f"Missing key mismatch loading MPNN checkpoint: got {incompat.missing_keys}, "
                f"expected {sorted(expected_missing)}"
            )

    def get_param_groups(
        self,
        film_lr: float = 1e-3,
        mpnn_lr: float = 1e-4,
        weight_decay: float = 1e-2,
    ) -> list[dict]:
        groups: list[dict] = []
        film_params = [p for p in self.film_generators.parameters() if p.requires_grad]
        if film_params:
            groups.append({"params": film_params, "lr": float(film_lr), "weight_decay": float(weight_decay)})
        if not self.freeze_mpnn:
            mpnn_params = [p for m in self._mpnn_modules() for p in m.parameters() if p.requires_grad]
            if mpnn_params:
                groups.append({"params": mpnn_params, "lr": float(mpnn_lr), "weight_decay": float(weight_decay)})
        return groups

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _compute_film_params(
        self,
        bert_features: torch.Tensor | None,
        ab_mask: torch.Tensor | None,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]] | None:
        if not self.film_generators or bert_features is None:
            return None
        return {
            name: gen(bert_features, ab_mask=ab_mask)
            for name, gen in self.film_generators.items()
        }

    def forward(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        bert_features: torch.Tensor | None = None,
        ab_mask: torch.Tensor | None = None,
        randn: torch.Tensor | None = None,
        use_input_decoding_order: bool = False,
        decoding_order: torch.Tensor | None = None,
        decoding_mode: str | None = None,
    ) -> torch.Tensor:
        film_params = self._compute_film_params(bert_features, ab_mask)
        return self._forward_with_film(
            X=X,
            S=S,
            mask=mask,
            chain_M=chain_M,
            residue_idx=residue_idx,
            chain_encoding_all=chain_encoding_all,
            randn=randn,
            use_input_decoding_order=use_input_decoding_order,
            decoding_order=decoding_order,
            decoding_mode=decoding_mode or self.decoding_mode,
            film_params=film_params,
        )

    @torch.no_grad()
    def sample(
        self,
        X: torch.Tensor,
        S_true: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        bert_features: torch.Tensor | None = None,
        ab_mask: torch.Tensor | None = None,
        randn: torch.Tensor | None = None,
        temperature: float = 0.1,
        greedy: bool = False,
        omit_unk: bool = True,
        decoding_mode: str | None = None,
    ) -> dict[str, torch.Tensor]:
        film_params = self._compute_film_params(bert_features, ab_mask)
        return self._sample_with_film(
            X=X,
            S_true=S_true,
            mask=mask,
            chain_M=chain_M,
            residue_idx=residue_idx,
            chain_encoding_all=chain_encoding_all,
            randn=randn,
            temperature=temperature,
            greedy=greedy,
            omit_unk=omit_unk,
            decoding_mode=decoding_mode or self.decoding_mode,
            film_params=film_params,
        )
