import pytest


@pytest.fixture
def tiny(tmp_path):
    import torch
    from matrix_game.training.tiny import write_base
    from matrix_game.inference.loading import build_dit
    torch.manual_seed(42)
    path = write_base(tmp_path, dim=64, ffn_dim=128, num_heads=2, num_layers=2,
                      text_len=8, text_dim=32)
    return build_dit(str(tmp_path), path, is_causal=True, timestep_shift=5.)
