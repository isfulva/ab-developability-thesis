"""Clean ProteinMPNN backbone implementation compatible with v_48_020.pt and abmpnn.pt."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
UNK_AA_IDX = 20


def gather_edges(edges: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    """Gather edge features [B, L, K, C] from full pairwise tensor [B, L, L, C]."""
    neighbors = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    return torch.gather(edges, 2, neighbors)


def gather_nodes(nodes: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    """Gather neighbor node features [B, L, K, C] from node tensor [B, L, C]."""
    neighbors_flat = neighbor_idx.view(neighbor_idx.shape[0], -1)
    neighbors_flat = neighbors_flat.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    neighbor_features = torch.gather(nodes, 1, neighbors_flat)
    return neighbor_features.view(list(neighbor_idx.shape)[:3] + [-1])


def cat_neighbors_nodes(
    h_nodes: torch.Tensor,
    h_neighbors: torch.Tensor,
    E_idx: torch.Tensor,
) -> torch.Tensor:
    """Concatenate neighbor edge features and gathered neighbor node features."""
    gathered = gather_nodes(h_nodes, E_idx)
    return torch.cat([h_neighbors, gathered], dim=-1)


class PositionalEncodings(nn.Module):
    """Relative sequence offset encoding matching official ProteinMPNN."""

    def __init__(self, num_embeddings: int, max_relative_feature: int = 32) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 1 + 1, num_embeddings)

    def forward(self, offset: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        d = torch.clip(
            offset + self.max_relative_feature,
            0,
            2 * self.max_relative_feature,
        ) * mask + (1 - mask) * (2 * self.max_relative_feature + 1)
        d_onehot = F.one_hot(d, 2 * self.max_relative_feature + 1 + 1)
        return self.linear(d_onehot.float())


class PositionWiseFeedForward(nn.Module):
    """Two-layer GELU FFN matching official ProteinMPNN."""

    def __init__(self, num_hidden: int, num_ff: int) -> None:
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)
        self.act = torch.nn.GELU()

    def forward(self, h_V: torch.Tensor) -> torch.Tensor:
        return self.W_out(self.act(self.W_in(h_V)))


class ProteinFeatures(nn.Module):
    """Backbone geometric featurizer compatible with v_48_020.pt and abmpnn.pt."""

    def __init__(
        self,
        edge_features: int,
        node_features: int,
        num_positional_embeddings: int = 16,
        num_rbf: int = 16,
        top_k: int = 30,
        augment_eps: float = 0.0,
        num_chain_embeddings: int = 16,
    ) -> None:
        super().__init__()
        self.edge_features = edge_features
        self.node_features = node_features
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings

        self.embeddings = PositionalEncodings(num_positional_embeddings)
        edge_in = num_positional_embeddings + num_rbf * 25
        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, X: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
        mask_2D = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        dX = torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)
        D = mask_2D * torch.sqrt(torch.sum(dX**2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1.0 - mask_2D) * D_max
        k = min(self.top_k, X.shape[1])
        D_neighbors, E_idx = torch.topk(D_adjust, k, dim=-1, largest=False)
        return D_neighbors, E_idx

    def _rbf(self, D: torch.Tensor) -> torch.Tensor:
        d_min, d_max, d_count = 2.0, 22.0, self.num_rbf
        d_mu = torch.linspace(d_min, d_max, d_count, device=D.device).view(1, 1, 1, -1)
        d_sigma = (d_max - d_min) / d_count
        return torch.exp(-(((D.unsqueeze(-1)) - d_mu) / d_sigma) ** 2)

    def _get_rbf(self, A: torch.Tensor, B: torch.Tensor, E_idx: torch.Tensor) -> torch.Tensor:
        d_ab = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)
        d_ab_neighbors = gather_edges(d_ab[:, :, :, None], E_idx)[:, :, :, 0]
        return self._rbf(d_ab_neighbors)

    def forward(
        self,
        X: torch.Tensor,
        mask: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Apply backbone noise strictly during training so evaluation is clean and deterministic
        if self.training and self.augment_eps > 0:
            X = X + self.augment_eps * torch.randn_like(X)

        N = X[:, :, 0, :]
        Ca = X[:, :, 1, :]
        C = X[:, :, 2, :]
        O = X[:, :, 3, :]

        b = Ca - N
        c = C - Ca
        a = torch.cross(b, c, dim=-1)
        Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca

        D_neighbors, E_idx = self._dist(Ca, mask)

        rbf_all = [
            self._rbf(D_neighbors),
            self._get_rbf(N, N, E_idx),
            self._get_rbf(C, C, E_idx),
            self._get_rbf(O, O, E_idx),
            self._get_rbf(Cb, Cb, E_idx),
            self._get_rbf(Ca, N, E_idx),
            self._get_rbf(Ca, C, E_idx),
            self._get_rbf(Ca, O, E_idx),
            self._get_rbf(Ca, Cb, E_idx),
            self._get_rbf(N, C, E_idx),
            self._get_rbf(N, O, E_idx),
            self._get_rbf(N, Cb, E_idx),
            self._get_rbf(Cb, C, E_idx),
            self._get_rbf(Cb, O, E_idx),
            self._get_rbf(O, C, E_idx),
            self._get_rbf(N, Ca, E_idx),
            self._get_rbf(C, Ca, E_idx),
            self._get_rbf(O, Ca, E_idx),
            self._get_rbf(Cb, Ca, E_idx),
            self._get_rbf(C, N, E_idx),
            self._get_rbf(O, N, E_idx),
            self._get_rbf(Cb, N, E_idx),
            self._get_rbf(C, Cb, E_idx),
            self._get_rbf(O, Cb, E_idx),
            self._get_rbf(C, O, E_idx),
        ]
        rbf_cat = torch.cat(tuple(rbf_all), dim=-1)

        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = gather_edges(offset[:, :, :, None], E_idx)[:, :, :, 0]

        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        e_chains = gather_edges(d_chains[:, :, :, None], E_idx)[:, :, :, 0]
        e_pos = self.embeddings(offset.long(), e_chains)

        E = torch.cat((e_pos, rbf_cat), dim=-1)
        E = self.norm_edges(self.edge_embedding(E))
        return E, E_idx


class EncLayer(nn.Module):
    """ProteinMPNN encoder layer with post-norm1 FiLM injection point."""

    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.1, scale: int = 30) -> None:
        super().__init__()
        self.num_hidden = num_hidden
        self.num_in = num_in
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)

        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W13 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = torch.nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(
        self,
        h_V: torch.Tensor,
        h_E: torch.Tensor,
        E_idx: torch.Tensor,
        mask_V: torch.Tensor | None = None,
        mask_attend: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], dim=-1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, dim=-2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))

        # Apply FiLM only after norm1 so zero-initialized enc0 inputs are never modulated before message aggregation
        if gamma is not None and beta is not None:
            h_V = gamma * h_V + beta

        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V

        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], dim=-1)
        h_message = self.W13(self.act(self.W12(self.act(self.W11(h_EV)))))
        h_E = self.norm3(h_E + self.dropout3(h_message))
        return h_V, h_E


class DecLayer(nn.Module):
    """ProteinMPNN decoder layer with post-norm1 FiLM injection point."""

    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.1, scale: int = 30) -> None:
        super().__init__()
        self.num_hidden = num_hidden
        self.num_in = num_in
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)

        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = torch.nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(
        self,
        h_V: torch.Tensor,
        h_E: torch.Tensor,
        mask_V: torch.Tensor | None = None,
        mask_attend: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_E.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_E], dim=-1)

        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, dim=-2) / self.scale

        h_V = self.norm1(h_V + self.dropout1(dh))
        if gamma is not None and beta is not None:
            h_V = gamma * h_V + beta

        dh = self.dense(h_V)
        h_V = self.norm2(h_V + self.dropout2(dh))

        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V
        return h_V


def build_decoding_order(
    chain_mask: torch.Tensor,
    randn: torch.Tensor | None = None,
    mode: str = "random",
) -> torch.Tensor:
    """Build autoregressive decoding order ensuring all fixed (chain_mask=0) positions precede design positions."""
    if mode == "random":
        if randn is None:
            u = torch.rand_like(chain_mask, dtype=torch.float32) * 0.99
        else:
            abs_r = torch.abs(randn).float()
            denom = abs_r.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
            u = (abs_r / (denom + 1e-4)) * 0.99
        order_key = chain_mask.float() * (1.0 + u) + (1.0 - chain_mask.float()) * u
        return torch.argsort(order_key, dim=-1)

    if mode == "bidirectional":
        B, L = chain_mask.shape
        device = chain_mask.device
        decoding_order = torch.zeros((B, L), dtype=torch.long, device=device)
        for b in range(B):
            cdr_bool = chain_mask[b] > 0.5
            non_cdr_pos = torch.where(~cdr_bool)[0]
            cdr_pos = torch.where(cdr_bool)[0]
            cur = 0
            if len(non_cdr_pos) > 0:
                decoding_order[b, :len(non_cdr_pos)] = non_cdr_pos
                cur = len(non_cdr_pos)
            if len(cdr_pos) == 0:
                continue
            cdr_list = cdr_pos.tolist()
            segments: list[tuple[int, int]] = []
            seg_start = cdr_list[0]
            prev = seg_start
            for p in cdr_list[1:]:
                if p == prev + 1:
                    prev = p
                else:
                    segments.append((seg_start, prev))
                    seg_start = p
                    prev = p
            segments.append((seg_start, prev))

            ordered_cdr: list[int] = []
            for s, e in segments:
                left, right = s, e
                while left <= right:
                    ordered_cdr.append(left)
                    if left != right:
                        ordered_cdr.append(right)
                    left += 1
                    right -= 1
            decoding_order[b, cur:cur + len(ordered_cdr)] = torch.tensor(ordered_cdr, dtype=torch.long, device=device)
        return decoding_order

    raise ValueError(f"Unsupported decoding_mode: {mode}")


def _build_backward_masks(
    decoding_order: torch.Tensor,
    E_idx: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute backward (already decoded) and forward (encoder-only) edge attention masks."""
    device = E_idx.device
    mask_size = E_idx.shape[1]
    perm_rev = F.one_hot(decoding_order, num_classes=mask_size).float()
    tri = 1.0 - torch.triu(torch.ones((mask_size, mask_size), device=device))
    order_mask_bw = torch.einsum("ij,biq,bjp->bqp", tri, perm_rev, perm_rev)
    mask_attend = torch.gather(order_mask_bw, 2, E_idx).unsqueeze(-1)
    mask_1D = mask.view(mask.size(0), mask.size(1), 1, 1)
    mask_bw = mask_1D * mask_attend
    mask_fw = mask_1D * (1.0 - mask_attend)
    return mask_bw, mask_fw


class ProteinMPNN(nn.Module):
    """Standard ProteinMPNN with optional per-layer FiLM injection and fast vectorized-prefix sampling."""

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
    ) -> None:
        super().__init__()
        self.num_letters = num_letters
        self.node_features = node_features
        self.edge_features = edge_features
        self.hidden_dim = hidden_dim
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers

        self.features = ProteinFeatures(
            edge_features=node_features,
            node_features=edge_features,
            top_k=k_neighbors,
            augment_eps=augment_eps,
        )
        self.W_e = nn.Linear(edge_features, hidden_dim, bias=True)
        self.W_s = nn.Embedding(vocab, hidden_dim)

        self.encoder_layers = nn.ModuleList([
            EncLayer(hidden_dim, hidden_dim * 2, dropout=dropout)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecLayer(hidden_dim, hidden_dim * 3, dropout=dropout)
            for _ in range(num_decoder_layers)
        ])
        self.W_out = nn.Linear(hidden_dim, num_letters, bias=True)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(
        self,
        X: torch.Tensor,
        mask: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        film_params: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        E, E_idx = self.features(X, mask, residue_idx, chain_encoding_all)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device, dtype=E.dtype)
        h_E = self.W_e(E)

        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for idx, layer in enumerate(self.encoder_layers):
            gamma, beta = (film_params.get(f"enc{idx}", (None, None)) if film_params else (None, None))
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend, gamma=gamma, beta=beta)
        return h_V, h_E, E_idx

    def _forward_with_film(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        randn: torch.Tensor | None = None,
        use_input_decoding_order: bool = False,
        decoding_order: torch.Tensor | None = None,
        decoding_mode: str = "random",
        film_params: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        h_V, h_E, E_idx = self.encode(X, mask, residue_idx, chain_encoding_all, film_params=film_params)

        h_S = self.W_s(S)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)

        chain_mask = chain_M * mask
        if not use_input_decoding_order or decoding_order is None:
            decoding_order = build_decoding_order(chain_mask, randn=randn, mode=decoding_mode)

        mask_bw, mask_fw = _build_backward_masks(decoding_order, E_idx, mask)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        for idx, layer in enumerate(self.decoder_layers):
            gamma, beta = (film_params.get(f"dec{idx}", (None, None)) if film_params else (None, None))
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            h_V = layer(h_V, h_ESV, mask, gamma=gamma, beta=beta)

        logits = self.W_out(h_V)
        return F.log_softmax(logits, dim=-1)

    def forward(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        randn: torch.Tensor | None = None,
        use_input_decoding_order: bool = False,
        decoding_order: torch.Tensor | None = None,
        decoding_mode: str = "random",
    ) -> torch.Tensor:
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
            decoding_mode=decoding_mode,
            film_params=None,
        )

    @torch.no_grad()
    def _sample_with_film(
        self,
        X: torch.Tensor,
        S_true: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        randn: torch.Tensor | None = None,
        temperature: float = 0.1,
        greedy: bool = False,
        omit_unk: bool = True,
        decoding_mode: str = "random",
        film_params: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        device = X.device
        h_V, h_E, E_idx = self.encode(X, mask, residue_idx, chain_encoding_all, film_params=film_params)

        chain_mask = chain_M * mask
        decoding_order = build_decoding_order(chain_mask, randn=randn, mode=decoding_mode)
        mask_bw, mask_fw = _build_backward_masks(decoding_order, E_idx, mask)

        B, N_nodes, H = h_V.shape
        is_fixed = chain_mask < 0.5
        fixed_f = is_fixed.unsqueeze(-1).to(h_V.dtype)

        # Initialize sequence state with ground-truth fixed residues (masked at design positions)
        S = torch.where(is_fixed, S_true, torch.zeros_like(S_true))
        h_S = self.W_s(S) * fixed_f

        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        # Exact vectorized prefix pass for all fixed (non-design) positions that precede every design residue
        h_ES_prefix = cat_neighbors_nodes(h_S, h_E, E_idx)
        h_V_stack = [h_V]
        h_V_cur = h_V
        for idx, layer in enumerate(self.decoder_layers):
            gamma, beta = (film_params.get(f"dec{idx}", (None, None)) if film_params else (None, None))
            h_ESV_cur = mask_bw * cat_neighbors_nodes(h_V_cur, h_ES_prefix, E_idx) + h_EXV_encoder_fw
            h_V_next = layer(h_V_cur, h_ESV_cur, mask_V=mask, gamma=gamma, beta=beta)
            h_V_stack.append(h_V_next * fixed_f)
            h_V_cur = h_V_next

        all_probs = torch.zeros((B, N_nodes, self.num_letters), device=device, dtype=torch.float32)

        # Skip fixed prefix in autoregressive loop (start at minimum number of fixed positions across batch)
        n_fixed_min = int(is_fixed.sum(dim=1).min().item())
        K = E_idx.shape[-1]
        h_E_dim = h_E.shape[-1]
        h_EXV_dim = h_EXV_encoder_fw.shape[-1]

        for t_ in range(n_fixed_min, N_nodes):
            t = decoding_order[:, t_]
            chain_mask_g = torch.gather(chain_mask, 1, t[:, None])
            mask_g = torch.gather(mask, 1, t[:, None])
            design_here = (chain_mask_g > 0.5) & (mask_g > 0.5)
            if not design_here.any():
                continue

            idx_e = t[:, None, None].expand(-1, 1, K)
            idx_he = t[:, None, None, None].expand(-1, 1, K, h_E_dim)
            idx_exv = t[:, None, None, None].expand(-1, 1, K, h_EXV_dim)
            idx_h = t[:, None, None].expand(-1, 1, H)

            E_idx_t = torch.gather(E_idx, 1, idx_e)
            h_E_t = torch.gather(h_E, 1, idx_he)
            h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
            h_EXV_t = torch.gather(h_EXV_encoder_fw, 1, idx_exv)
            mask_bw_t = torch.gather(mask_bw, 1, t[:, None, None, None].expand(-1, 1, K, 1))

            for l_idx, layer in enumerate(self.decoder_layers):
                h_ESV_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
                h_V_t = torch.gather(h_V_stack[l_idx], 1, idx_h)
                h_ESV_t = mask_bw_t * h_ESV_dec_t + h_EXV_t

                gamma, beta = (film_params.get(f"dec{l_idx}", (None, None)) if film_params else (None, None))
                gamma_t = torch.gather(gamma, 1, idx_h) if gamma is not None else None
                beta_t = torch.gather(beta, 1, idx_h) if beta is not None else None
                updated_v = layer(h_V_t, h_ESV_t, mask_V=mask_g, gamma=gamma_t, beta=beta_t)

                prev_v = torch.gather(h_V_stack[l_idx + 1], 1, idx_h)
                chosen_v = torch.where(design_here.unsqueeze(-1), updated_v, prev_v)
                h_V_stack[l_idx + 1].scatter_(1, idx_h, chosen_v)

            h_V_final = torch.gather(h_V_stack[-1], 1, idx_h)[:, 0, :]
            logits = self.W_out(h_V_final)
            if omit_unk:
                logits = logits.clone()
                logits[:, UNK_AA_IDX] = -1e9

            if greedy or temperature <= 0.0:
                probs = F.softmax(logits, dim=-1)
                S_sampled = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / float(temperature), dim=-1)
                S_sampled = torch.multinomial(probs, 1)

            S_true_g = torch.gather(S_true, 1, t[:, None])
            S_t = torch.where(design_here, S_sampled, S_true_g)
            S.scatter_(1, t[:, None], S_t)

            w_s_t = self.W_s(S_t) * design_here.unsqueeze(-1).to(h_S.dtype)
            prev_s = torch.gather(h_S, 1, idx_h)
            h_S.scatter_(1, idx_h, torch.where(design_here.unsqueeze(-1), w_s_t, prev_s))

            probs_masked = (probs * design_here.float()).unsqueeze(1)
            all_probs.scatter_(1, t[:, None, None].expand(-1, 1, self.num_letters), probs_masked)

        return {"S": S, "probs": all_probs, "decoding_order": decoding_order}

    @torch.no_grad()
    def sample(
        self,
        X: torch.Tensor,
        S_true: torch.Tensor,
        mask: torch.Tensor,
        chain_M: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
        randn: torch.Tensor | None = None,
        temperature: float = 0.1,
        greedy: bool = False,
        omit_unk: bool = True,
        decoding_mode: str = "random",
    ) -> dict[str, torch.Tensor]:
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
            decoding_mode=decoding_mode,
            film_params=None,
        )
