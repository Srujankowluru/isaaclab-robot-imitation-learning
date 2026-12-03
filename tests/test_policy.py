import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dataset.process_dataset import ACTION, ENV_STATE, IMAGE_PREFIX, STATE, load_dataset_info, load_episodes
from policy.act_model import build_policy, load_checkpoint, save_checkpoint
from policy.inference import ACTInference, frames_to_batch
from policy.train import make_datasets

TINY = {
    "chunk_size": 10,
    "n_action_steps": 10,
    "dim_model": 64,
    "n_heads": 4,
    "dim_feedforward": 128,
    "n_encoder_layers": 1,
    "n_decoder_layers": 1,
    "n_vae_encoder_layers": 1,
    "latent_dim": 8,
    "vision_backbone": "resnet18",
    "pretrained_backbone_weights": None,
}


def _setup(prof):
    _, split = load_dataset_info(prof["root"])
    train_ds, _ = make_datasets(prof, split, TINY["chunk_size"])
    features = json.loads((Path(prof["root"]) / "meta" / "info.json").read_text())["features"]
    policy, pre, post = build_policy(TINY, features, train_ds.meta.stats, "cpu")
    batch = next(iter(torch.utils.data.DataLoader(train_ds, batch_size=4, shuffle=False)))
    return policy, pre, post, batch


@pytest.mark.parametrize("which", ["image_dataset", "state_dataset"])
def test_forward_loss_and_backward(which, request):
    policy, pre, post, batch = _setup(request.getfixturevalue(which))
    assert batch[ACTION].shape == (4, TINY["chunk_size"], 8)
    assert batch["action_is_pad"].shape == (4, TINY["chunk_size"])
    policy.train()
    loss, info = policy.forward(pre(batch))
    assert torch.isfinite(loss) and loss.item() > 0
    assert {"l1_loss", "kld_loss"} <= set(info)
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_action_chunk_shape_and_select_action(image_dataset):
    policy, pre, post, batch = _setup(image_dataset)
    policy.eval()
    with torch.no_grad():
        chunk = policy.predict_action_chunk(pre(batch))
        assert chunk.shape == (4, TINY["chunk_size"], 8)
        assert post(chunk).shape == (4, TINY["chunk_size"], 8)
        policy.reset()
        a = policy.select_action(pre(batch))
        assert a.shape == (4, 8)


def test_loss_masks_padded_actions(state_dataset):
    policy, pre, post, batch = _setup(state_dataset)
    policy.eval()
    b = pre(batch)

    def loss_with_padded_last_step(garbage: float) -> float:
        x = dict(b)
        x["action_is_pad"] = b["action_is_pad"].clone()
        x["action_is_pad"][:, -1] = True
        x["action"] = b["action"].clone()
        x["action"][:, -1] = garbage
        with torch.no_grad():
            return policy.forward(x)[1]["l1_loss"]

    assert np.isclose(loss_with_padded_last_step(0.0), loss_with_padded_last_step(1000.0))


def test_checkpoint_roundtrip(tmp_path, image_dataset):
    policy, pre, post, batch = _setup(image_dataset)
    policy.eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    prov, split = load_dataset_info(image_dataset["root"])
    meta = {"profile": image_dataset["name"], "dataset_root": image_dataset["root"], "provenance": prov, "task": image_dataset["task"]}
    save_checkpoint(tmp_path / "ckpt", policy, pre, post, opt, step=7, metadata=meta)
    assert (tmp_path / "ckpt" / "training_state.pt").exists()
    p2, pre2, post2, meta2 = load_checkpoint(tmp_path / "ckpt", device="cpu")
    assert meta2["step"] == 7
    with torch.no_grad():
        a = post(policy.predict_action_chunk(pre(dict(batch))))
        b = post2(p2.predict_action_chunk(pre2(dict(batch))))
    torch.testing.assert_close(a, b)

    inf = ACTInference(tmp_path / "ckpt", device="cpu")
    ep = load_episodes(image_dataset["root"])[0]
    frames = {k: ep[k][:3] for k in ep if k in (STATE, ENV_STATE) or k.startswith(IMAGE_PREFIX)}
    assert inf.predict_chunks(frames).shape == (3, TINY["chunk_size"], 8)
    raw_obs = {
        "joint_pos": ep[STATE][0, :9],
        "joint_vel": ep[STATE][0, 9:18],
        "eef_pos": ep[STATE][0, 18:21],
        "eef_quat": ep[STATE][0, 21:25],
        "object_pos": ep[ENV_STATE][0, :3],
        "target_pos": ep[ENV_STATE][0, 3:],
        "table_cam": ep["observation.images.table_cam"][0],
    }
    inf.reset()
    assert inf.act(raw_obs).shape == (8,)


def test_frames_to_batch_image_layout():
    b = frames_to_batch({STATE: np.zeros((2, 5)), IMAGE_PREFIX + "cam": np.full((2, 16, 16, 3), 255, np.uint8)}, "t")
    assert b[IMAGE_PREFIX + "cam"].shape == (2, 3, 16, 16)
    assert torch.allclose(b[IMAGE_PREFIX + "cam"], torch.ones(1))
    assert b["task"] == ["t", "t"]
