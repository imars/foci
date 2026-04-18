"""Smoke tests for ConceptSeq2Seq encoder paths (row + cell2d).

Verifies that both encoders build input tensors of the expected shape,
that a tiny model trains for a couple of epochs without shape errors,
and that generate() produces token sequences on both paths.
"""
from __future__ import annotations

import numpy as np
import pytest


torch = pytest.importorskip("torch")

from src.transformers.concept_seq2seq import (  # noqa: E402
    BOS_ID,
    CELL2D_FLAT_LEN,
    CELL_PAD_ID,
    ENC_SEQ_LEN,
    NUM_CELL_VALUES,
    PAD_SIZE,
    PROFILE_DIM,
    Seq2SeqConfig,
    Seq2SeqTrainer,
    build_encoder_input,
    build_encoder_input_cell2d,
    build_encoder_input_row,
    _build_2d_positional_encoding,
    encode_tokens,
)


def _sample_grid():
    # 3x4 grid with a mix of colors (< 10)
    return [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 0, 1],
    ]


def _profile_vec():
    return np.arange(PROFILE_DIM, dtype=np.float32) / PROFILE_DIM


def test_build_encoder_input_row_shape():
    arr = build_encoder_input_row(_profile_vec(), _sample_grid())
    assert arr.shape == (ENC_SEQ_LEN, max(PROFILE_DIM, PAD_SIZE))
    # Profile vec packed in row 0
    np.testing.assert_allclose(
        arr[0, :PROFILE_DIM], _profile_vec(), rtol=1e-6)
    # Grid cells placed in rows 1..
    assert arr[1, 0] == 0
    assert arr[1, 1] == 1
    assert arr[2, 3] == 7  # row 1 col 3 in grid


def test_build_encoder_input_cell2d_shape_and_padding():
    arr = build_encoder_input_cell2d(_profile_vec(), _sample_grid())
    assert arr.shape == (CELL2D_FLAT_LEN,)
    # Profile packed up front
    np.testing.assert_allclose(
        arr[:PROFILE_DIM], _profile_vec(), rtol=1e-6)
    # Cell section: 30x30; first 3 rows × 4 cols carry the grid,
    # everything else is CELL_PAD_ID
    cells = arr[PROFILE_DIM:].reshape(PAD_SIZE, PAD_SIZE)
    assert cells[0, 0] == 0
    assert cells[0, 3] == 3
    assert cells[2, 2] == 0
    assert cells[2, 3] == 1
    # Outside the 3x4 region → pad sentinel
    assert cells[3, 0] == CELL_PAD_ID
    assert cells[0, 4] == CELL_PAD_ID
    assert cells[29, 29] == CELL_PAD_ID
    # All cell values inside vocabulary
    assert cells.min() >= 0
    assert cells.max() < NUM_CELL_VALUES


def test_build_encoder_input_dispatch():
    row_arr = build_encoder_input(_profile_vec(), _sample_grid(),
                                   encoder_type="row")
    cell_arr = build_encoder_input(_profile_vec(), _sample_grid(),
                                    encoder_type="cell2d")
    assert row_arr.shape == (ENC_SEQ_LEN, max(PROFILE_DIM, PAD_SIZE))
    assert cell_arr.shape == (CELL2D_FLAT_LEN,)


def test_2d_positional_encoding_shape():
    pe = _build_2d_positional_encoding(PAD_SIZE, PAD_SIZE, d_model=32)
    assert pe.shape == (PAD_SIZE * PAD_SIZE, 32)
    # Distinct cells have distinct embeddings
    assert not torch.allclose(pe[0], pe[1])
    assert not torch.allclose(pe[0], pe[PAD_SIZE])  # different row


@pytest.mark.parametrize("encoder_type", ["row", "cell2d"])
def test_trainer_end_to_end(encoder_type):
    """Tiny two-example training run — both encoders should fit a trivial
    mapping within a few epochs without shape errors, and generate() should
    return a token list."""
    d_model = 16 if encoder_type == "row" else 16  # div by 4 for cell2d
    config = Seq2SeqConfig(
        d_model=d_model,
        nhead=2,
        enc_layers=1,
        dec_layers=1,
        dim_ff=32,
        dropout=0.0,
        max_seq_len=6,
        epochs=3,
        batch_size=2,
        learning_rate=1e-2,
        encoder_type=encoder_type,
    )
    trainer = Seq2SeqTrainer(config)
    enc1 = trainer.build_input(_profile_vec(), _sample_grid())
    enc2 = trainer.build_input(_profile_vec(), [[1, 2], [3, 4]])
    examples = [
        (enc1, encode_tokens(["rotate", "90"])),
        (enc2, encode_tokens(["reflect", "horizontal"])),
    ]
    result = trainer.train(examples, val_split=0.0, verbose=False)
    assert result.n_params > 0
    assert result.epochs_run == 3

    # Generate for one example — just check we get a list and it doesn't crash
    preds = trainer.predict_sequence(enc1)
    assert isinstance(preds, list)


def test_cell2d_requires_d_model_divisible_by_4():
    with pytest.raises(ValueError, match="divisible by 4"):
        Seq2SeqTrainer(Seq2SeqConfig(
            d_model=6, nhead=2, encoder_type="cell2d",
        ))


def test_build_input_matches_config():
    """trainer.build_input returns shape that matches the declared encoder_type."""
    row = Seq2SeqTrainer(Seq2SeqConfig(
        d_model=16, nhead=2, encoder_type="row", epochs=1))
    cell = Seq2SeqTrainer(Seq2SeqConfig(
        d_model=16, nhead=2, encoder_type="cell2d", epochs=1))
    assert row.build_input(_profile_vec(), _sample_grid()).ndim == 2
    assert cell.build_input(_profile_vec(), _sample_grid()).ndim == 1
