"""PatchTST (Nie et al., ICLR 2023), manuscript Section 3.3.3.

Implementation: the PatchTST model of the Hugging Face `transformers` library
(PatchTSTForPrediction, contributed by IBM Research, the PatchTST authors'
institution). It reproduces the official architecture: channel-independent
patching, linear patch embedding, learnable positional encoding, a vanilla
Transformer encoder with BatchNorm, instance normalisation (RevIN-style
`scaling="std"`) and a flatten linear prediction head that forecasts the next
`prediction_length` values of the input series directly (no recursion).

Input series: the last W log-prices expressed relative to the most recent one
and divided by the training-window return s.d. (the same representation as
the LSTM). Because the input is relative to l[t], forecasting the continuation
of this series *is* forecasting the cumulative log-return: value i of the
output equals (l[t+i] - l[t]) / s. For horizon h the h-length path is
predicted directly and step h is used.

Patching: stride = patch length (non-overlapping). If W is not a multiple of
the patch length, transformers' PatchTSTPatchify drops the oldest W mod L
observations (truncation, no padding); this is recorded per run.
"""
from __future__ import annotations


def build(window: int, patch_length: int, horizon: int, cfg):
    from transformers import PatchTSTConfig, PatchTSTForPrediction
    conf = PatchTSTConfig(
        num_input_channels=1, context_length=window, patch_length=patch_length,
        patch_stride=patch_length, prediction_length=horizon,
        num_hidden_layers=cfg.num_layers, num_attention_heads=cfg.num_heads,
        d_model=cfg.d_model, ffn_dim=cfg.ffn_dim, dropout=cfg.dropout,
        attention_dropout=cfg.dropout, ff_dropout=cfg.dropout,
        head_dropout=cfg.head_dropout, norm_type=cfg.norm_type, scaling=cfg.scaling,
        loss="mse", do_mask_input=False, share_embedding=True,
        channel_attention=False, use_cls_token=False,
        positional_encoding_type="random",     # learnable PE, as in the official code
        pooling_type=None)                     # flatten head over all patches (official)
    return PatchTSTForPrediction(conf)


def forward(model, x):
    """x: (B, W, 1) -> (B, horizon) path forecast."""
    return model(past_values=x).prediction_outputs[..., 0]


def truncated_obs(window: int, patch_length: int) -> int:
    n_p = (max(window, patch_length) - patch_length) // patch_length + 1
    return window - (patch_length + patch_length * (n_p - 1))


def num_patches(window: int, patch_length: int) -> int:
    return (max(window, patch_length) - patch_length) // patch_length + 1
