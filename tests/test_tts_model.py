from pathlib import Path

import torch

from canine_lang.config import get_tts_config
from canine_lang.models.tts_model import (
    BOS_TOKEN,
    CODEBOOK_SIZE,
    CanineCodecLM,
    ConditionVocab,
    EOS_TOKEN,
    NUM_CODEBOOKS,
    PAD_TOKEN,
    apply_delay_pattern,
    revert_delay_pattern,
)
from canine_lang.training.train_tts import train_tts


def test_delay_pattern_exact_roundtrip():
    codes = torch.randint(0, CODEBOOK_SIZE, (NUM_CODEBOOKS, 17), dtype=torch.long)
    delayed = apply_delay_pattern(codes)
    assert delayed.shape == (NUM_CODEBOOKS, 17 + NUM_CODEBOOKS + 1)
    assert delayed[0, 0].item() == BOS_TOKEN
    assert delayed[3, 3].item() == BOS_TOKEN
    assert delayed[0, 18].item() == EOS_TOKEN
    assert delayed[3, 21].item() == EOS_TOKEN
    assert delayed[0, 21].item() == PAD_TOKEN

    recovered = revert_delay_pattern(delayed)
    assert recovered.shape == codes.shape
    assert torch.equal(recovered, codes)


def test_condition_vocab_and_cfg_dropout():
    vocab = ConditionVocab()
    meta = {
        "breed": "husky",
        "age_group": "adult",
        "activity": "playing with human",
        "arousal": "high",
        "valence": "positive",
        "edbu_collapsed": "0 1 3",
    }
    ids = vocab.encode_condition(meta, drop_prob=0.0, full_uncond_prob=0.0)
    assert ids[-1] == vocab.sep_id
    uncond = vocab.unconditional_ids()
    assert uncond[-1] == vocab.sep_id
    assert ids != uncond


def test_codeclm_forward_loss_and_generate():
    vocab = ConditionVocab()
    model = CanineCodecLM(
        cond_vocab_size=vocab.size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_seq_len=96,
    )
    cond_ids = torch.tensor(vocab.encode_condition({"breed": "husky", "activity": "rest"}), dtype=torch.long).unsqueeze(0)
    codes = torch.randint(0, CODEBOOK_SIZE, (NUM_CODEBOOKS, 12), dtype=torch.long)
    delayed = apply_delay_pattern(codes).unsqueeze(0)

    loss, metrics = model.compute_loss(cond_ids, delayed)
    assert torch.isfinite(loss)
    loss.backward()
    assert "loss_cb0" in metrics

    uncond = torch.tensor(vocab.unconditional_ids(), dtype=torch.long).unsqueeze(0)
    gen_codes = model.generate(cond_ids, uncond_ids=uncond, max_new_tokens=20, min_new_tokens=6, cfg_scale=2.0)
    assert gen_codes.ndim == 2 and gen_codes.shape[0] == NUM_CODEBOOKS
    assert gen_codes.shape[1] > 0
    assert int(gen_codes.min().item()) >= 0
    assert int(gen_codes.max().item()) < CODEBOOK_SIZE


def test_tts_train_and_resume_smoke(tmp_path: Path):
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for i in range(6):
        recs.append(
            {
                "sample_id": f"r_{i}",
                "codes": torch.randint(0, CODEBOOK_SIZE, (NUM_CODEBOOKS, 15), dtype=torch.int16),
                "breed": "husky",
                "age_group": "adult",
                "activity": "playing with human",
                "arousal": "high",
                "valence": "positive",
                "edbu_collapsed": "0 1 3",
            }
        )
    torch.save(recs[:4], tokens_dir / "tts_tokens_train.pt")
    torch.save(recs[4:], tokens_dir / "tts_tokens_val.pt")

    out_dir = tmp_path / "tts_run"
    cfg = get_tts_config("smoke")
    cfg.epochs = 1
    train_tts(tokens_dir, out_dir, cfg, resume=False)
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best.pt").exists()

    cfg.epochs = 2
    train_tts(tokens_dir, out_dir, cfg, resume=True)
    ckpt = torch.load(out_dir / "latest.pt", weights_only=False)
    assert ckpt["epoch"] == 2
