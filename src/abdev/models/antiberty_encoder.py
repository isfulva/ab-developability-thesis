"""Frozen raw pretrained AntiBERTy encoder (no LoRA) for paired H+L and VHH chains."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, BertTokenizer

from abdev.data.build_sabdab2_dataset import space_sequence

DEFAULT_ANTIBERTY_DIR = "/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/AntiBERTy_md_smooth"
DEFAULT_VOCAB_FILE = "/mnt/data4T/ZhangXuanZhe/Nano_MPNN/Nanompnn/checkpoints/vocab.txt"


def _strip_seq_tokens_len(masked_seq: str) -> int:
    """Count token length when [MASK] is a single token and each AA is 1 token."""
    idx = 0
    count = 0
    n = len(masked_seq)
    while idx < n:
        if masked_seq.startswith("[MASK]", idx):
            count += 1
            idx += 6
        else:
            count += 1
            idx += 1
    return count


class RawAntiBERTyEncoder(nn.Module):
    """Strictly frozen vanilla AntiBERTy encoder supporting mixed paired_hl and vhh batches."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_ANTIBERTY_DIR,
        vocab_file: str | Path = DEFAULT_VOCAB_FILE,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.model_dir = str(model_dir)
        self.vocab_file = str(vocab_file)
        self.use_bf16 = bool(use_bf16)

        self.tokenizer = BertTokenizer(vocab_file=self.vocab_file, do_lower_case=False)
        self.model = AutoModel.from_pretrained(self.model_dir, local_files_only=True)
        self.hidden_size = int(self.model.config.hidden_size)

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    def train(self, mode: bool = True) -> "RawAntiBERTyEncoder":
        # Keep frozen backbone strictly deterministic in eval mode even when parent trainer calls model.train()
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def encode_single_chains(
        self,
        masked_seqs: list[str],
        device: torch.device | str | None = None,
    ) -> list[torch.Tensor]:
        """Encode variable chains individually and return residue-aligned [L_i, hidden_size] FP32 tensors."""
        if not masked_seqs:
            return []
        target_device = torch.device(device) if device is not None else next(self.model.parameters()).device
        spaced = [space_sequence(seq) for seq in masked_seqs]
        expected_lens = [_strip_seq_tokens_len(seq) for seq in masked_seqs]

        encoded = self.tokenizer(
            spaced,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = encoded["input_ids"].to(target_device)
        attention_mask = encoded["attention_mask"].to(target_device)

        use_amp = self.use_bf16 and target_device.type == "cuda"
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
        with ctx:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state.float()

        results: list[torch.Tensor] = []
        for idx, seq_len in enumerate(expected_lens):
            # Token layout is [CLS] + seq_tokens (len=seq_len) + [SEP] + [PAD]*
            if seq_len + 2 > hidden.shape[1]:
                raise ValueError(f"Chain token length {seq_len} exceeds AntiBERTy context window {hidden.shape[1] - 2}")
            results.append(hidden[idx, 1:1 + seq_len, :].contiguous())
        return results

    @torch.no_grad()
    def encode_complex_batch(
        self,
        h_masked_seqs: list[str],
        l_masked_seqs: list[str],
        has_light_chains: list[bool],
        total_lens: list[int],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Build [B, max_L, hidden_size] node embeddings with zeros on antigen and padding."""
        target_device = torch.device(device) if device is not None else next(self.model.parameters()).device
        batch_size = len(h_masked_seqs)
        max_len = max(total_lens) if total_lens else 0

        h_embs = self.encode_single_chains(h_masked_seqs, device=target_device)
        l_indices = [i for i, has_l in enumerate(has_light_chains) if has_l]
        l_seqs_subset = [l_masked_seqs[i] for i in l_indices]
        l_embs_subset = self.encode_single_chains(l_seqs_subset, device=target_device)
        l_embs_map = dict(zip(l_indices, l_embs_subset))

        out = torch.zeros((batch_size, max_len, self.hidden_size), device=target_device, dtype=torch.float32)
        for i in range(batch_size):
            lh = h_embs[i].shape[0]
            out[i, :lh] = h_embs[i]
            if has_light_chains[i]:
                l_emb = l_embs_map[i]
                ll = l_emb.shape[0]
                out[i, lh:lh + ll] = l_emb
        return out
