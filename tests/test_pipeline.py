"""Smoke tests on tiny synthetic audio. No datasets, weights, GPU or microphone needed.

They check that the code runs end to end, not that the model is accurate.
Run from the repo root: python -m pytest tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import evaluate
import train
import tune_kws
from data.dataset import PCOVMultiTaskDataset, RAMCachedMUSAN
from frontend import PCENFrontend
from model import PCOVKWS
from stage_zero import check_stage_zero

SR = 16000


def write_wav(path, seconds=1.0, seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(seed).normal(0, 0.1, int(SR * seconds))
    sf.write(path, noise.astype(np.float32), SR)
    return str(path)


@pytest.fixture
def workspace(tmp_path):
    items = [
        {"path": write_wav(tmp_path / "clips" / f"{i}.wav", seed=i), "kws_label": i % 4, "spk_label": -1}
        for i in range(8)
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(items))
    write_wav(tmp_path / "musan" / "noise.wav", seconds=2, seed=99)
    write_wav(tmp_path / "rir" / "rir.wav", seconds=0.2, seed=98)
    return tmp_path


def test_model_shapes_and_parameter_count():
    frontend, model = PCENFrontend().eval(), PCOVKWS().eval()
    with torch.no_grad():
        embedding, logits = model(frontend(torch.randn(2, 1, SR)))
    assert embedding.shape == (2, 192)
    assert logits.shape == (2, 4)
    assert torch.allclose(embedding.norm(dim=1), torch.ones(2), atol=1e-5)
    total = sum(p.numel() for m in (frontend, model) for p in m.parameters())
    assert total == 2_362_952


def test_stage_zero_gates():
    tone = 0.3 * np.sin(np.linspace(0, 2000, SR))
    assert check_stage_zero(tone)
    assert not check_stage_zero(np.zeros(SR))
    assert not check_stage_zero(tone[: SR // 4])
    assert not check_stage_zero(np.clip(tone * 10, -1, 1))
    assert not check_stage_zero(np.where(np.arange(SR) == 5, np.nan, tone))


@pytest.mark.parametrize("seconds", [0.5, 1.0, 1.7])
def test_dataset_always_returns_one_normalised_second(tmp_path, seconds):
    item = {"path": write_wav(tmp_path / "a.wav", seconds), "kws_label": 2}
    waveform, label, speaker = PCOVMultiTaskDataset([item])[0]
    assert waveform.shape == (1, SR)
    assert waveform.abs().max().item() == pytest.approx(0.9, abs=1e-4)
    assert (label.item(), speaker.item()) == (2, -1)


def test_noise_is_mixed_at_requested_snr(workspace):
    clean = 0.01 * torch.randn(1, SR)
    noisy = RAMCachedMUSAN(str(workspace / "musan"))(clean, target_snr_db=5.0)
    snr = 10 * torch.log10(clean.pow(2).mean() / (noisy - clean).pow(2).mean())
    assert snr.item() == pytest.approx(5.0, abs=0.1)


def test_train_finetune_evaluate_end_to_end(workspace, monkeypatch):
    manifest = str(workspace / "manifest.json")
    checkpoints = workspace / "checkpoints"
    embeddings = workspace / "sv_embeddings.pt"
    torch.save({"train_count": 8, "embeddings": torch.randn(16, 192)}, embeddings)

    for module in (train, tune_kws):
        monkeypatch.setattr(module, "MUSAN_DIR", str(workspace / "musan"))
        monkeypatch.setattr(module, "RIR_DIR", str(workspace / "rir"))
        monkeypatch.setattr(module, "BATCH_SIZE", 4)

    monkeypatch.setattr(train, "TRAIN_MANIFEST", manifest)
    monkeypatch.setattr(train, "VAL_MANIFEST", manifest)
    monkeypatch.setattr(train, "EMBEDDINGS_PATH", str(embeddings))
    monkeypatch.setattr(train, "CHECKPOINT_DIR", str(checkpoints))
    monkeypatch.setattr(train, "RESUME_PATH", str(checkpoints / "last_checkpoint.pth"))
    monkeypatch.setattr(train, "BEST_PATH", str(checkpoints / "pcov_kws_best.pth"))
    monkeypatch.setattr(train, "NUM_EPOCHS", 1)
    train.main()

    best = torch.load(checkpoints / "pcov_kws_best.pth")
    last = torch.load(checkpoints / "last_checkpoint.pth")
    assert last["val_loss"] == best["val_loss"]  # else a resume overwrites the best model

    for name in ("FT_TRAIN", "FT_VAL", "HOLDOUT", "NEG_GATE"):
        monkeypatch.setattr(tune_kws, name, manifest)
    monkeypatch.setattr(tune_kws, "BASE_CKPT", str(checkpoints / "pcov_kws_best.pth"))
    monkeypatch.setattr(tune_kws, "FT_CKPT", str(checkpoints / "pcov_kws_finetuned.pth"))
    monkeypatch.setattr(tune_kws, "MAX_EPOCHS", 1)
    tune_kws.main()

    report = workspace / "results" / "kpi.md"
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py",
        "--checkpoint", str(checkpoints / "pcov_kws_best.pth"),
        "--val_manifest", manifest,
        "--musan_dir", str(workspace / "musan"),
        "--out_csv", str(workspace / "results" / "kpi.csv"),
        "--out_md", str(report),
    ])
    evaluate.main()
    text = report.read_text(encoding="utf-8")
    assert all(f"| KPI {n} |" in text for n in range(1, 9))
