# src/transformers/concept_seq2seq.py
"""ConceptSeq2Seq — encoder-decoder transformer that emits DSL token sequences.

Replaces the multi-label ConceptTransformer with a true seq2seq model. The
encoder processes (screener profile + grid) as a sequence of row tokens; the
decoder autoregressively generates DSL tokens that describe the puzzle's
transformation rule. The LLM consumes the decoded sequence as a structured
hint for its own reasoning.

Input encoding:
  Encoder input = 1 profile token + 30 row tokens, each projected to d_model.
  Profile token: encoded screener one-hot vector → d_model
  Row token i:   30-cell row → d_model
  → 31-token sequence

Decoder generation:
  BOS → token1 → token2 → ... → EOS  (autoregressive, teacher-forced in training)
  Greedy decoding at inference.

This module is built for experimentation: every training run saves a record
to data/concept_experiments.jsonl with config, metrics, and model path so we
can sweep configurations and find the smallest viable model.
"""
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Vocabulary — extended for sequences
# ---------------------------------------------------------------------------

# Special tokens (must come first)
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SEP>", "<ARG>"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SEP_ID = 4
ARG_ID = 5

# Concept tokens (from existing ConceptTransformer vocab)
CONCEPT_TOKENS = [
    # Operations (15)
    "rotate", "reflect", "translate", "scale", "crop", "extract",
    "fill", "replace", "swap", "copy", "duplicate", "remove",
    "merge", "split", "count",
    # Spatial properties (10)
    "horizontal", "vertical", "diagonal", "symmetric", "periodic",
    "centered", "edge", "corner", "adjacent", "overlapping",
    # Object types (10)
    "rectangle", "square", "line", "point", "region", "shape",
    "cluster", "hole", "boundary", "background",
    # Colors (10)
    "black", "blue", "red", "green", "yellow", "gray",
    "magenta", "orange", "cyan", "brown",
    # Size relations (5)
    "same_size", "larger", "smaller", "scaled", "tiled",
    # Spatial relations (8)
    "above", "below", "left_of", "right_of", "inside", "outside",
    "between", "surrounds",
    # Quantity/structure (6)
    "single", "multiple", "unique", "dominant", "sparse", "dense",
]

# Argument tokens (small numeric set + rotation angles)
ARG_TOKENS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "90", "180", "270",
]

# Full vocabulary
VOCAB = SPECIAL_TOKENS + CONCEPT_TOKENS + ARG_TOKENS
VOCAB_SIZE = len(VOCAB)  # 6 + 64 + 13 = 83
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}


def encode_tokens(tokens: List[str]) -> List[int]:
    """Convert token strings to IDs, replacing unknowns with UNK_ID."""
    return [TOKEN_TO_ID.get(t, UNK_ID) for t in tokens]


def decode_ids(ids: List[int], stop_at_eos: bool = True) -> List[str]:
    """Convert IDs back to token strings."""
    out = []
    for i in ids:
        if 0 <= i < VOCAB_SIZE:
            tok = VOCAB[i]
            if stop_at_eos and tok == "<EOS>":
                break
            if tok in ("<BOS>", "<PAD>"):
                continue
            out.append(tok)
    return out


def dsl_program_to_concept_tokens(program: List[Dict[str, Any]]) -> List[str]:
    """Map a DSL program (see src/transformers/dsl.py) to concept tokens.

    Used to generate high-quality training examples for ConceptSeq2Seq
    from puzzles the symbolic rule executors have solved. Unlike the
    LLM-based bootstrap (which produces noisy labels and is slow),
    this mapping is deterministic and yields ground truth for every
    puzzle the executor layer catches.

    Only tokens already in the VOCAB are emitted — unknown mappings
    are silently dropped. Duplicates are removed while preserving
    first-occurrence order, so a program like [rot90, rot90] doesn't
    train the model to emit duplicate tokens.
    """
    tokens: List[str] = []

    def add(t: str) -> None:
        if t in TOKEN_TO_ID and t not in tokens:
            tokens.append(t)

    for op in program:
        name = op.get("op", "")
        params = op.get("params", {}) or {}
        if name == "flip_h":
            add("reflect"); add("horizontal")
        elif name == "flip_v":
            add("reflect"); add("vertical")
        elif name == "rot90":
            add("rotate"); add("90")
        elif name == "rot180":
            add("rotate"); add("180")
        elif name == "rot270":
            add("rotate"); add("270")
        elif name == "transpose" or name == "anti_transpose":
            add("reflect"); add("diagonal")
        elif name == "gravity":
            add("translate"); add(str(params.get("direction", "")))
        elif name == "color_map":
            add("swap")
        elif name == "crop_fixed":
            add("crop")
        elif name == "crop_bbox_nonzero":
            add("crop"); add("region")
        elif name == "crop_bbox_rarest":
            add("crop"); add("unique")
        elif name == "crop_bbox_color":
            add("crop")
        elif name == "tile_map":
            add("tiled")
        elif name == "split_merge":
            add("split"); add("merge")
            axis = params.get("axis")
            if axis == "h":
                add("horizontal")
            elif axis == "v":
                add("vertical")
        elif name == "periodic_fill":
            add("periodic"); add("fill")
        elif name == "keep_largest_component":
            add("extract"); add("dominant"); add("region")
        elif name == "crop_to_largest_component":
            add("crop"); add("dominant"); add("region")
    return tokens


def parse_dsl_text(text: str) -> List[str]:
    """Parse loose DSL text from the LLM into known tokens.

    Splits on whitespace/punctuation, lowercases, filters to known vocab,
    keeps order. Used when bootstrapping training data from LLM output.
    """
    if not text:
        return []
    # Split on common separators
    parts = re.split(r"[\s,;|()\[\]{}<>→\->]+", text.lower())
    tokens = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if p in TOKEN_TO_ID:
            tokens.append(p)
    return tokens


# ---------------------------------------------------------------------------
# Input encoder: (profile + grid) → row token sequence
# ---------------------------------------------------------------------------

PAD_SIZE = 30
PROFILE_DIM = 16  # SCREENER_PROFILE_DIM from screeners.py
N_GRID_ROWS = PAD_SIZE  # 30
ENC_SEQ_LEN = 1 + N_GRID_ROWS  # 31 (1 profile token + 30 row tokens)

# Cell-level encoder vocabulary (for encoder_type="cell2d"):
# 10 ARC colors (0-9) + a cell-pad sentinel for positions outside the grid.
CELL_PAD_ID = 10
NUM_CELL_VALUES = 11
CELL2D_SEQ_LEN = 1 + PAD_SIZE * PAD_SIZE  # 1 profile + 900 cell tokens
# Flat-array length for cell2d: profile vec packed up front, then cell ids.
CELL2D_FLAT_LEN = PROFILE_DIM + PAD_SIZE * PAD_SIZE


def build_encoder_input_row(profile_vec: np.ndarray,
                              grid: List[List[int]]) -> np.ndarray:
    """Row-tokenized encoder input. Shape: (ENC_SEQ_LEN, max_row_dim).

    - First row is profile vec padded to max_row_dim
    - Next 30 rows are grid rows padded to PAD_SIZE
    """
    max_dim = max(PROFILE_DIM, PAD_SIZE)
    seq = np.zeros((ENC_SEQ_LEN, max_dim), dtype=np.float32)
    seq[0, :len(profile_vec)] = profile_vec[:max_dim]
    grid_arr = np.array(grid, dtype=np.float32)
    h, w = grid_arr.shape
    for i in range(min(h, N_GRID_ROWS)):
        seq[1 + i, :min(w, PAD_SIZE)] = grid_arr[i, :min(w, PAD_SIZE)]
    return seq


def build_encoder_input_cell2d(profile_vec: np.ndarray,
                                 grid: List[List[int]]) -> np.ndarray:
    """Cell-tokenized encoder input, packed as a flat float array.

    Layout (length CELL2D_FLAT_LEN):
      [0 : PROFILE_DIM]           profile vec (float)
      [PROFILE_DIM : PROFILE_DIM + 900]  cell ids as floats (0-9 colors,
                                          CELL_PAD_ID for padded positions)

    The packed-float shape keeps the data loader and trainer batching
    code path identical to the row encoder; the model splits and
    re-interprets on the forward pass.
    """
    out = np.zeros(CELL2D_FLAT_LEN, dtype=np.float32)
    out[:PROFILE_DIM] = 0.0
    if profile_vec is not None and len(profile_vec) > 0:
        n = min(len(profile_vec), PROFILE_DIM)
        out[:n] = np.asarray(profile_vec, dtype=np.float32)[:n]

    cells = np.full(PAD_SIZE * PAD_SIZE, CELL_PAD_ID, dtype=np.float32)
    grid_arr = np.array(grid, dtype=np.int64)
    if grid_arr.ndim == 2 and grid_arr.size > 0:
        h, w = grid_arr.shape
        h_clip, w_clip = min(h, PAD_SIZE), min(w, PAD_SIZE)
        view = cells.reshape(PAD_SIZE, PAD_SIZE)
        view[:h_clip, :w_clip] = grid_arr[:h_clip, :w_clip].astype(np.float32)
    out[PROFILE_DIM:] = cells
    return out


def build_encoder_input(profile_vec: np.ndarray,
                         grid: List[List[int]],
                         encoder_type: str = "row") -> np.ndarray:
    """Build encoder input. Dispatches on encoder_type ("row" | "cell2d").

    Default "row" preserves the original API; callers that upgrade to
    "cell2d" get cell-level tokens with 2D positional encoding inside
    the model.
    """
    if encoder_type == "cell2d":
        return build_encoder_input_cell2d(profile_vec, grid)
    return build_encoder_input_row(profile_vec, grid)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class Seq2SeqConfig:
    """Hyperparameters for ConceptSeq2Seq experiments."""
    d_model: int = 32
    nhead: int = 2
    enc_layers: int = 1
    dec_layers: int = 1
    dim_ff: int = 64        # feedforward inner dim (default 4*d_model)
    dropout: float = 0.1
    max_seq_len: int = 16   # max DSL sequence length (incl. BOS/EOS)
    epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 1e-3
    label_smoothing: float = 0.0
    # Encoder type: "row" (default, legacy row-projection) or "cell2d"
    # (per-cell tokens with 2D sinusoidal positional encoding).
    # cell2d has ~30× the encoder sequence length (901 vs 31) so attention
    # cost grows accordingly — keep batch_size small when using it.
    encoder_type: str = "row"

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        """Stable short hash of the config for naming."""
        s = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha1(s.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Encoder-Decoder model (lazy torch)
# ---------------------------------------------------------------------------

_torch = None


def _ensure_torch():
    global _torch
    if _torch is None:
        import torch
        _torch = torch


def _build_2d_positional_encoding(height: int, width: int,
                                    d_model: int):
    """Sinusoidal 2D positional encoding. Returns (H*W, d_model) tensor.

    Row index is encoded in the first half of d_model, column in the
    second half — so a cell's vector carries both coordinates and
    attention can disentangle rows from columns.
    """
    _ensure_torch()
    import torch
    assert d_model % 2 == 0, "d_model must be even for 2D PE"
    d_half = d_model // 2
    # Ensure even subdivisions for sin/cos pairing
    assert d_half % 2 == 0, "d_model // 2 must be even for 2D PE"

    div = torch.exp(torch.arange(0, d_half, 2).float() *
                    (-math.log(10000.0) / d_half))  # (d_half/2,)

    rows = torch.arange(height).float().unsqueeze(1)  # (H, 1)
    cols = torch.arange(width).float().unsqueeze(1)   # (W, 1)

    row_pe = torch.zeros(height, d_half)
    row_pe[:, 0::2] = torch.sin(rows * div)
    row_pe[:, 1::2] = torch.cos(rows * div)

    col_pe = torch.zeros(width, d_half)
    col_pe[:, 0::2] = torch.sin(cols * div)
    col_pe[:, 1::2] = torch.cos(cols * div)

    # Broadcast to (H, W, d_model): [row_pe | col_pe]
    row_b = row_pe.unsqueeze(1).expand(height, width, d_half)
    col_b = col_pe.unsqueeze(0).expand(height, width, d_half)
    pe_2d = torch.cat([row_b, col_b], dim=-1)  # (H, W, d_model)
    return pe_2d.reshape(height * width, d_model)


def build_seq2seq_model(config: Seq2SeqConfig, max_row_dim: int = 30):
    """Construct the encoder-decoder nn.Module for given config."""
    _ensure_torch()
    import torch
    import torch.nn as nn

    d_model = config.d_model
    nhead = config.nhead
    if d_model % nhead != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

    encoder_type = getattr(config, "encoder_type", "row")
    if encoder_type not in ("row", "cell2d"):
        raise ValueError(f"Unknown encoder_type: {encoder_type!r}")
    if encoder_type == "cell2d" and (d_model % 4 != 0):
        raise ValueError(
            f"encoder_type='cell2d' requires d_model divisible by 4 "
            f"(2D PE splits d_model into row/col halves, each needing "
            f"sin/cos pairs); got d_model={d_model}")

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 512):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len).unsqueeze(1).float()
            div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                                 (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe)

        def forward(self, x):
            return x + self.pe[: x.size(1)].unsqueeze(0)

    class ConceptSeq2SeqModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.encoder_type = encoder_type

            if encoder_type == "row":
                # Encoder input projection: (max_row_dim) → d_model
                self.enc_input_proj = nn.Linear(max_row_dim, d_model)
                self.enc_pos = PositionalEncoding(
                    d_model, max_len=ENC_SEQ_LEN + 8)
            else:  # cell2d
                # Per-cell embedding (10 colors + cell-pad sentinel)
                self.cell_embed = nn.Embedding(
                    NUM_CELL_VALUES, d_model, padding_idx=CELL_PAD_ID)
                # Profile vec → single token via linear projection
                self.profile_proj = nn.Linear(PROFILE_DIM, d_model)
                # Fixed 2D positional encoding for the PAD_SIZE×PAD_SIZE grid
                pe_cells = _build_2d_positional_encoding(
                    PAD_SIZE, PAD_SIZE, d_model)
                self.register_buffer("pe_cells", pe_cells)
                # Learned positional embedding for the profile token
                self.profile_pos = nn.Parameter(torch.zeros(1, 1, d_model))

            # Decoder token embedding
            self.dec_embed = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD_ID)
            self.dec_pos = PositionalEncoding(d_model, max_len=config.max_seq_len + 8)

            # The transformer
            self.transformer = nn.Transformer(
                d_model=d_model,
                nhead=nhead,
                num_encoder_layers=config.enc_layers,
                num_decoder_layers=config.dec_layers,
                dim_feedforward=config.dim_ff,
                dropout=config.dropout,
                batch_first=True,
            )

            # Output projection: d_model → vocab
            self.out_proj = nn.Linear(d_model, VOCAB_SIZE)

        def encode(self, src_seq):
            """Encode the source.

            Row mode: src_seq is (B, ENC_SEQ_LEN, max_row_dim) float →
                      (B, ENC_SEQ_LEN, d_model).
            Cell2d mode: src_seq is (B, CELL2D_FLAT_LEN) float — first
                         PROFILE_DIM slots hold the profile vec, the rest
                         are cell ids coerced to float. Returned memory
                         shape is (B, 1 + PAD_SIZE*PAD_SIZE, d_model).
            """
            if self.encoder_type == "row":
                x = self.enc_input_proj(src_seq)
                x = self.enc_pos(x)
                return self.transformer.encoder(x)

            # cell2d
            profile = src_seq[:, :PROFILE_DIM]                         # (B, P)
            cell_ids = src_seq[:, PROFILE_DIM:].long()                 # (B, 900)
            cell_ids = cell_ids.clamp(0, NUM_CELL_VALUES - 1)
            cell_emb = self.cell_embed(cell_ids)                       # (B, 900, d)
            cell_emb = cell_emb + self.pe_cells.unsqueeze(0)           # + 2D PE
            prof_emb = self.profile_proj(profile).unsqueeze(1)         # (B, 1, d)
            prof_emb = prof_emb + self.profile_pos                     # learned PE
            x = torch.cat([prof_emb, cell_emb], dim=1)                 # (B, 901, d)
            return self.transformer.encoder(x)

        def decode_step(self, memory, tgt_ids):
            """memory: encoder output, tgt_ids: (B, T) → logits (B, T, VOCAB)"""
            y = self.dec_embed(tgt_ids)
            y = self.dec_pos(y)
            T = tgt_ids.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(T).to(
                tgt_ids.device)
            out = self.transformer.decoder(y, memory, tgt_mask=tgt_mask)
            return self.out_proj(out)

        def forward(self, src_seq, tgt_in_ids):
            """Training forward with teacher forcing.

            src_seq: (B, ENC_SEQ_LEN, max_row_dim)
            tgt_in_ids: (B, T)  (decoder input, e.g. <BOS> tok1 tok2 ...)
            returns: logits (B, T, VOCAB)
            """
            memory = self.encode(src_seq)
            return self.decode_step(memory, tgt_in_ids)

        def generate(self, src_seq, max_len: int = None):
            """Greedy decode. src_seq: (1, ENC_SEQ_LEN, max_row_dim)
            Returns list of token IDs (excluding BOS, including EOS if reached).
            """
            max_len = max_len or self.config.max_seq_len
            memory = self.encode(src_seq)
            ids = [BOS_ID]
            for _ in range(max_len - 1):
                tgt = torch.tensor([ids], dtype=torch.long, device=src_seq.device)
                logits = self.decode_step(memory, tgt)
                next_id = int(logits[0, -1].argmax().item())
                ids.append(next_id)
                if next_id == EOS_ID:
                    break
            return ids[1:]  # drop BOS

    return ConceptSeq2SeqModel()


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    train_loss_final: float = 0.0
    val_loss: float = 0.0
    token_accuracy: float = 0.0
    exact_match: float = 0.0
    epochs_run: int = 0
    train_time_s: float = 0.0
    n_params: int = 0


class Seq2SeqTrainer:
    """Trains ConceptSeq2Seq with teacher forcing and greedy eval."""

    def __init__(self, config: Seq2SeqConfig):
        _ensure_torch()
        import torch
        import torch.nn as nn

        self.config = config
        self.max_row_dim = max(PROFILE_DIM, PAD_SIZE)
        self.model = build_seq2seq_model(config, self.max_row_dim)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=PAD_ID,
            label_smoothing=config.label_smoothing,
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate)

    def _pad_sequence(self, ids: List[int]) -> List[int]:
        """Pad/truncate token sequence to max_seq_len."""
        ids = ids[: self.config.max_seq_len]
        return ids + [PAD_ID] * (self.config.max_seq_len - len(ids))

    def _prepare_targets(self, sequences: List[List[int]]
                          ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Build decoder input (BOS + seq) and target (seq + EOS) tensors."""
        import torch
        decoder_in = []
        decoder_target = []
        for seq in sequences:
            seq = seq[: self.config.max_seq_len - 1]
            d_in = [BOS_ID] + seq
            d_tgt = seq + [EOS_ID]
            decoder_in.append(self._pad_sequence(d_in))
            decoder_target.append(self._pad_sequence(d_tgt))
        return (torch.tensor(decoder_in, dtype=torch.long),
                torch.tensor(decoder_target, dtype=torch.long))

    def train(self, examples: List[Tuple[np.ndarray, List[int]]],
              val_split: float = 0.1, verbose: bool = True) -> TrainResult:
        """Train on (encoder_input, dsl_token_ids) examples."""
        import torch

        if not examples:
            return TrainResult()

        n_params = sum(p.numel() for p in self.model.parameters())
        if verbose:
            print(f"  🔨 ConceptSeq2Seq: d{self.config.d_model}/"
                  f"h{self.config.nhead}/enc{self.config.enc_layers}/"
                  f"dec{self.config.dec_layers}/ff{self.config.dim_ff}, "
                  f"{n_params:,} params, vocab={VOCAB_SIZE}")

        # Split
        n = len(examples)
        n_val = max(1, int(n * val_split)) if n > 10 else 0
        train_examples = examples[n_val:]
        val_examples = examples[:n_val] if n_val else []

        if verbose:
            print(f"  📊 train={len(train_examples)}, val={len(val_examples)}")

        # Prepare tensors
        train_src = torch.tensor(
            np.stack([e[0] for e in train_examples]), dtype=torch.float32)
        train_seqs = [e[1] for e in train_examples]
        train_in, train_tgt = self._prepare_targets(train_seqs)

        train_src = train_src.to(self.device)
        train_in = train_in.to(self.device)
        train_tgt = train_tgt.to(self.device)

        # Training loop
        start = time.time()
        self.model.train()
        last_loss = 0.0
        for epoch in range(self.config.epochs):
            # Mini-batch
            perm = torch.randperm(len(train_examples))
            total_loss = 0.0
            n_batches = 0
            for i in range(0, len(train_examples), self.config.batch_size):
                idx = perm[i:i + self.config.batch_size]
                src = train_src[idx]
                ti = train_in[idx]
                tt = train_tgt[idx]

                self.optimizer.zero_grad()
                logits = self.model(src, ti)  # (B, T, V)
                loss = self.criterion(
                    logits.reshape(-1, VOCAB_SIZE),
                    tt.reshape(-1),
                )
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            last_loss = total_loss / max(1, n_batches)
            if verbose and (epoch + 1) % max(1, self.config.epochs // 5) == 0:
                print(f"  Epoch {epoch + 1}/{self.config.epochs}: "
                      f"loss={last_loss:.4f}")

        train_time = time.time() - start

        # Validation metrics
        val_loss = 0.0
        token_acc = 0.0
        exact_match = 0.0
        if val_examples:
            val_loss, token_acc, exact_match = self.evaluate(val_examples)

        return TrainResult(
            train_loss_final=last_loss,
            val_loss=val_loss,
            token_accuracy=token_acc,
            exact_match=exact_match,
            epochs_run=self.config.epochs,
            train_time_s=round(train_time, 1),
            n_params=n_params,
        )

    def evaluate(self, examples: List[Tuple[np.ndarray, List[int]]]
                  ) -> Tuple[float, float, float]:
        """Compute val_loss, token-level accuracy, exact-match accuracy."""
        import torch

        if not examples:
            return 0.0, 0.0, 0.0

        self.model.eval()
        src_tensor = torch.tensor(
            np.stack([e[0] for e in examples]), dtype=torch.float32
        ).to(self.device)
        seqs = [e[1] for e in examples]
        d_in, d_tgt = self._prepare_targets(seqs)
        d_in = d_in.to(self.device)
        d_tgt = d_tgt.to(self.device)

        with torch.no_grad():
            logits = self.model(src_tensor, d_in)
            loss = self.criterion(
                logits.reshape(-1, VOCAB_SIZE),
                d_tgt.reshape(-1),
            ).item()

            # Token accuracy (ignoring pad)
            preds = logits.argmax(dim=-1)
            mask = (d_tgt != PAD_ID)
            correct = ((preds == d_tgt) & mask).sum().item()
            total = mask.sum().item()
            tok_acc = correct / max(1, total)

            # Exact-match: greedy decode each example, compare to truth
            exact = 0
            for i in range(len(examples)):
                src = src_tensor[i:i + 1]
                gen = self.model.generate(src, max_len=self.config.max_seq_len)
                # Strip EOS and beyond
                if EOS_ID in gen:
                    gen = gen[: gen.index(EOS_ID)]
                truth = seqs[i]
                if gen == truth:
                    exact += 1
            exact_match = exact / len(examples)

        return loss, tok_acc, exact_match

    def predict_sequence(self, encoder_input: np.ndarray) -> List[str]:
        """Greedy decode a single example. Returns list of token strings."""
        import torch
        self.model.eval()
        src = torch.tensor(encoder_input, dtype=torch.float32
                            ).unsqueeze(0).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(src, max_len=self.config.max_seq_len)
        return decode_ids(ids)

    def build_input(self, profile_vec: np.ndarray,
                    grid: List[List[int]]) -> np.ndarray:
        """Build encoder input matching this trainer's encoder_type.

        Consumers (e.g. solve_arc_iterative) should call this rather than
        hand-picking build_encoder_input_row/cell2d so the input shape
        always matches the loaded checkpoint.
        """
        return build_encoder_input(profile_vec, grid,
                                    encoder_type=self.config.encoder_type)

    def save(self, path: str) -> None:
        import torch
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.config.to_dict(),
            "state_dict": self.model.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        import torch
        data = torch.load(path, weights_only=False, map_location=self.device)
        self.model.load_state_dict(data["state_dict"])
        self.model.to(self.device)


# ---------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------

EXPERIMENTS_PATH = Path("data/concept_experiments.jsonl")
TRAINING_DATA_PATH = Path("data/concept_seq2seq_training.jsonl")

# Checkpoint for "latest/best" model — used by solve_arc_iterative for hints
LATEST_MODEL_PATH = Path("models/concept_seq2seq_latest.pth")


@dataclass
class ExperimentRecord:
    id: str
    timestamp: float
    config: dict
    n_params: int
    n_train_examples: int
    train_loss_final: float
    val_loss: float
    token_accuracy: float
    exact_match: float
    train_time_s: float
    model_path: str
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class ExperimentRegistry:
    """JSONL-backed log of all training runs for comparison."""

    def __init__(self, path: Path = EXPERIMENTS_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ExperimentRecord) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(record.to_dict()) + "\n")

    def all(self) -> List[ExperimentRecord]:
        if not self.path.exists():
            return []
        records = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    records.append(ExperimentRecord(**d))
                except Exception:
                    continue
        return records

    def best(self, by: str = "exact_match",
             min_examples: int = 0) -> Optional[ExperimentRecord]:
        records = [r for r in self.all() if r.n_train_examples >= min_examples]
        if not records:
            return None
        return max(records, key=lambda r: getattr(r, by, 0))

    def pareto(self) -> List[ExperimentRecord]:
        """Return Pareto-optimal records (small params, high exact_match)."""
        records = self.all()
        if not records:
            return []
        records.sort(key=lambda r: r.n_params)
        out = []
        best_acc = -1.0
        for r in records:
            if r.exact_match > best_acc:
                out.append(r)
                best_acc = r.exact_match
        return out


def run_experiment(config: Seq2SeqConfig,
                    examples: List[Tuple[np.ndarray, List[int]]],
                    notes: str = "",
                    verbose: bool = True,
                    save_latest: bool = True) -> ExperimentRecord:
    """Train one config, log the result, save the model.

    If save_latest=True, also saves a copy to concept_seq2seq_latest.pth
    when this experiment improves on (or matches) the best exact_match
    from prior experiments. This gives solve_arc_iterative a stable
    checkpoint to load.
    """
    trainer = Seq2SeqTrainer(config)
    result = trainer.train(examples, verbose=verbose)

    # Save model with experiment ID
    timestamp = int(time.time())
    config_hash = config.hash()
    exp_id = f"s2s_{timestamp}_{config_hash}"
    model_path = f"models/{exp_id}.pth"
    trainer.save(model_path)

    record = ExperimentRecord(
        id=exp_id,
        timestamp=time.time(),
        config=config.to_dict(),
        n_params=result.n_params,
        n_train_examples=len(examples),
        train_loss_final=result.train_loss_final,
        val_loss=result.val_loss,
        token_accuracy=result.token_accuracy,
        exact_match=result.exact_match,
        train_time_s=result.train_time_s,
        model_path=model_path,
        notes=notes,
    )

    registry = ExperimentRegistry()
    registry.append(record)

    # Checkpoint latest if this run is at least as good as the best prior
    if save_latest:
        prior = registry.best(by="exact_match")
        is_best = (prior is None or
                   result.exact_match >= prior.exact_match or
                   not LATEST_MODEL_PATH.exists())
        if is_best:
            trainer.save(str(LATEST_MODEL_PATH))
            if verbose:
                print(f"  💾 Saved to {LATEST_MODEL_PATH}")

    if verbose:
        print(f"\n  ✅ Experiment {exp_id} logged")
        print(f"     params={result.n_params:,}, "
              f"train_loss={result.train_loss_final:.4f}, "
              f"val_loss={result.val_loss:.4f}")
        print(f"     token_acc={result.token_accuracy:.1%}, "
              f"exact_match={result.exact_match:.1%}, "
              f"time={result.train_time_s}s")

    return record


# ---------------------------------------------------------------------------
# Singleton access for inference (used by solve_arc_iterative)
# ---------------------------------------------------------------------------

_latest_trainer: Optional[Seq2SeqTrainer] = None
_latest_config: Optional[Seq2SeqConfig] = None


def get_latest_seq2seq() -> Optional[Seq2SeqTrainer]:
    """Return the latest trained seq2seq trainer, or None if unavailable.

    Loads from LATEST_MODEL_PATH on first call, caches afterwards.
    """
    global _latest_trainer, _latest_config
    if _latest_trainer is not None:
        return _latest_trainer
    if not LATEST_MODEL_PATH.exists():
        return None

    import torch
    try:
        ckpt = torch.load(str(LATEST_MODEL_PATH), weights_only=False,
                          map_location="cpu")
        cfg_dict = ckpt.get("config", {})
        config = Seq2SeqConfig(**{
            k: v for k, v in cfg_dict.items()
            if k in Seq2SeqConfig.__dataclass_fields__
        })
        trainer = Seq2SeqTrainer(config)
        trainer.model.load_state_dict(ckpt["state_dict"])
        trainer.model.to(trainer.device)
        _latest_trainer = trainer
        _latest_config = config
        return trainer
    except Exception as e:
        print(f"⚠️ [seq2seq] Failed to load latest checkpoint: {e}")
        return None


def invalidate_latest_seq2seq() -> None:
    """Drop the cached trainer (call after retraining)."""
    global _latest_trainer, _latest_config
    _latest_trainer = None
    _latest_config = None


# ---------------------------------------------------------------------------
# Training data loader
# ---------------------------------------------------------------------------

def load_training_data(encoder_type: str = "row"
                        ) -> List[Tuple[np.ndarray, List[int]]]:
    """Load (encoder_input, dsl_token_ids) examples from JSONL.

    Encoder inputs are rebuilt at load time using the requested
    encoder_type, so the on-disk corpus stays encoder-agnostic and the
    same JSONL can feed both "row" and "cell2d" experiments.
    """
    if not TRAINING_DATA_PATH.exists():
        return []

    examples = []
    with open(TRAINING_DATA_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            profile_vec = np.array(rec.get("profile_vec", []), dtype=np.float32)
            if profile_vec.size == 0:
                profile_vec = np.zeros(PROFILE_DIM, dtype=np.float32)
            grid = rec.get("input_grid", [])
            tokens = rec.get("tokens", [])
            token_ids = encode_tokens(tokens)
            if not token_ids:
                continue
            enc_input = build_encoder_input(profile_vec, grid,
                                            encoder_type=encoder_type)
            examples.append((enc_input, token_ids))
    return examples


def append_training_example(profile_vec: np.ndarray,
                             input_grid: List[List[int]],
                             tokens: List[str],
                             source: str = "") -> None:
    """Append one training record to the JSONL dataset."""
    TRAINING_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": time.time(),
        "profile_vec": profile_vec.tolist() if hasattr(profile_vec, "tolist")
                       else list(profile_vec),
        "input_grid": input_grid,
        "tokens": tokens,
        "source": source[:300],
    }
    with open(TRAINING_DATA_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def training_data_count() -> int:
    if not TRAINING_DATA_PATH.exists():
        return 0
    with open(TRAINING_DATA_PATH) as f:
        return sum(1 for line in f if line.strip())
