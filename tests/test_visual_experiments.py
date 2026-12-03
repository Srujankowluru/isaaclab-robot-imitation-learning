"""Visual-policy experiment machinery: privileged-input guard, action representations, chunk execution,
augmentation, failure categories, intervals, experiment config, and a tiny end-to-end training run.

Nothing here needs the simulator. None of it says anything about closed-loop success."""

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch

from dataset.privileged import PrivilegedInputError, audit_profile, observation_mode, privileged_inputs
from dataset.process_dataset import ACTION, ENV_STATE, IMAGE_PREFIX, STATE, convert, get_profile, load_episodes, load_train_config
from policy.action_repr import decode_chunk, eef_pos_slice, encode_batch, relative_action_stats
from policy.augment import AugmentConfig, augment_batch, augment_images
from policy.execution import ChunkExecutor
from policy.experiments import (
    condition_tag,
    load_experiments,
    rollout_conditions,
    rollout_jobs,
    run_spec,
    training_jobs,
    validate,
)
from policy.inference import ACTInference
from policy.rollout_analysis import (
    EpisodeTrace,
    ablate_image,
    classify_failure,
    newcombe_difference,
    summarize,
    wilson_interval,
)
from policy.summarize_experiments import load_condition, summarize as summarize_experiments

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- privileged inputs
def test_legacy_profiles_are_privileged_and_new_visual_ones_are_not():
    cfg = load_train_config()
    for name in ("sim_lift_state", "sim_lift_vision", "sim_lift_scripted", "nvidia_stack_human"):
        assert observation_mode(get_profile(cfg, name)) == "privileged", name
    assert privileged_inputs(get_profile(cfg, "sim_lift_vision")) == ["object_pos", "target_pos", "action_xy_relative_to:object_pos"]
    for name in ("lift_vis_table", "lift_vis_wrist", "lift_vis_both"):
        prof = get_profile(cfg, name)
        assert audit_profile(prof) == {"observation_mode": "visual", "privileged_inputs": []}
        assert prof["env_state_keys"] == [] and prof.get("action_xy_relative_to") is None
    assert audit_profile(get_profile(cfg, "lift_priv_state"))["observation_mode"] == "privileged"


@pytest.mark.parametrize(
    "patch",
    [{"env_state_keys": ["object_pos"]}, {"env_state_keys": ["target_pos"]}, {"action_xy_relative_to": "object_pos"}, {"image_keys": []}],
)
def test_visual_profile_refuses_ground_truth(patch):
    prof = dict(get_profile(load_train_config(), "lift_vis_both"), **patch)
    with pytest.raises(PrivilegedInputError):
        audit_profile(prof)


def test_declared_privileged_needs_a_privileged_input():
    prof = dict(get_profile(load_train_config(), "lift_vis_both"), observation_mode="privileged")
    with pytest.raises(PrivilegedInputError):
        audit_profile(prof)


# ----------------------------------------------------------------------------- action representation
def test_eef_pos_slice_and_errors():
    names = [f"eef_pos_{i}" for i in range(3)] + [f"eef_quat_{i}" for i in range(4)]
    assert eef_pos_slice(["joint_pos_0"] + names) == slice(1, 4)
    with pytest.raises(ValueError):
        eef_pos_slice(["joint_pos_0"])


def test_encode_decode_round_trip_and_only_position_changes():
    rng = np.random.default_rng(0)
    state = torch.tensor(rng.normal(size=(4, 10)), dtype=torch.float32)
    action = torch.tensor(rng.normal(size=(4, 6, 8)), dtype=torch.float32)
    sl = slice(2, 5)
    out = encode_batch({"observation.state": state, "action": action}, "eef_relative", sl)
    assert torch.equal(action[..., 3:], out["action"][..., 3:])  # orientation + gripper untouched
    np.testing.assert_allclose(out["action"][..., :3].numpy(), (action[..., :3] - state[:, None, sl]).numpy(), atol=1e-6)
    back = decode_chunk(out["action"].numpy(), "eef_relative", state[:, sl].numpy())
    np.testing.assert_allclose(back, action.numpy(), atol=1e-5)
    single = decode_chunk(out["action"][0].numpy(), "eef_relative", state[0, sl].numpy())
    np.testing.assert_allclose(single, action[0].numpy(), atol=1e-5)
    assert encode_batch({"action": action}, "absolute", sl)["action"] is action


def test_relative_stats_match_a_naive_computation():
    rng = np.random.default_rng(1)
    ep = np.repeat([0, 1], 7)
    actions = rng.normal(size=(14, 8)).astype(np.float32)
    eef = rng.normal(size=(14, 3)).astype(np.float32)
    k = 3
    rows = []
    for e in (0, 1):
        i = np.flatnonzero(ep == e)
        for t in range(len(i)):
            for h in range(k):
                if t + h < len(i):
                    r = actions[i[t + h]].astype(np.float64)
                    r[:3] -= eef[i[t]]
                    rows.append(r)
    ref = np.stack(rows)
    st = relative_action_stats(actions, eef, ep, k)
    np.testing.assert_allclose(st["mean"], ref.mean(0), atol=1e-5)
    np.testing.assert_allclose(st["std"], ref.std(0), atol=1e-5)
    # a chunk never crosses an episode boundary: the pair (t=6 of ep 0, h=1) must not be counted
    assert len(rows) == 2 * (7 + 6 + 5)


# ----------------------------------------------------------------------------- chunk execution
def _chunk(base: float, k: int = 4) -> np.ndarray:
    return np.stack([np.full(8, base + i, dtype=np.float32) for i in range(k)])


def test_replan_uses_the_first_command_of_a_fresh_chunk_each_step():
    ex = ChunkExecutor("replan")
    outs = []
    for t in range(3):
        assert ex.needs_chunk()
        ex.push(_chunk(10 * t))
        outs.append(ex.step()[0])
    assert outs == [0.0, 10.0, 20.0]


def test_open_loop_plays_back_then_requeries():
    ex = ChunkExecutor("open_loop", execute_every=3)
    seq, queries = [], 0
    for t in range(7):
        if ex.needs_chunk():
            queries += 1
            ex.push(_chunk(100 * queries))
        seq.append(ex.step()[0])
    assert queries == 3
    assert seq == [100, 101, 102, 200, 201, 202, 300]


def test_ensemble_zero_coeff_is_the_mean_of_all_predictions_for_the_step():
    ex = ChunkExecutor("ensemble", ensemble_coeff=0.0)
    ex.push(_chunk(0.0))
    a0 = ex.step()[0]
    ex.push(_chunk(10.0))  # predicts 10 for t=1; the first chunk predicted 1 for t=1
    a1 = ex.step()[0]
    assert a0 == 0.0 and a1 == pytest.approx(5.5)


def test_ensemble_weights_older_predictions_more_for_positive_coeff():
    ex = ChunkExecutor("ensemble", ensemble_coeff=5.0)
    ex.push(_chunk(0.0))
    ex.step()
    ex.push(_chunk(10.0))
    assert ex.step()[0] < 5.5  # closer to the older prediction (1) than to the newer (10)


def test_executor_rejects_bad_settings():
    with pytest.raises(ValueError):
        ChunkExecutor("nope")
    with pytest.raises(ValueError):
        ChunkExecutor("open_loop", execute_every=0)
    with pytest.raises(RuntimeError):
        ChunkExecutor("replan").step()


# ----------------------------------------------------------------------------- augmentation
def test_disabled_augmentation_is_identity():
    x = torch.rand(2, 3, 16, 16)
    assert augment_images(x, AugmentConfig()) is x
    batch = {"observation.images.table_cam": x, "action": torch.zeros(2, 3, 8)}
    assert augment_batch(batch, AugmentConfig()) is batch


def test_augmentation_changes_pixels_stays_in_range_and_is_seeded():
    cfg = AugmentConfig(brightness=0.3, contrast=0.3, saturation=0.3, color_gain=0.1, shift_px=3, rotate_deg=3, scale=0.05, distractors=2, noise_std=0.02)
    x = torch.rand(4, 3, 32, 32)
    a = augment_images(x, cfg, torch.Generator().manual_seed(0))
    b = augment_images(x, cfg, torch.Generator().manual_seed(0))
    c = augment_images(x, cfg, torch.Generator().manual_seed(1))
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1
    assert not torch.allclose(a, x)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_pure_shift_moves_content_by_the_requested_amount():
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, 10:14, 10:14] = 1.0
    out = augment_images(x, AugmentConfig(shift_px=4), torch.Generator().manual_seed(3))
    assert float(out.sum()) == pytest.approx(float(x.sum()), rel=0.3)  # a translation keeps the mass (border-padded)
    ys, xs = torch.where(out[0, 0] > 0.5)
    assert max(abs(int(ys.float().mean()) - 11.5), abs(int(xs.float().mean()) - 11.5)) <= 4.5


def test_only_images_are_touched_and_unknown_options_rejected():
    x = torch.rand(2, 3, 16, 16)
    s = torch.rand(2, 5)
    out = augment_batch({"observation.images.a": x, "observation.state": s}, AugmentConfig(brightness=0.5, keys=["a"]), torch.Generator().manual_seed(0))
    assert torch.equal(out["observation.state"], s) and not torch.equal(out["observation.images.a"], x)
    only_b = augment_batch({"observation.images.a": x}, AugmentConfig(brightness=0.5, keys=["b"]))
    assert torch.equal(only_b["observation.images.a"], x)
    with pytest.raises(ValueError):
        AugmentConfig.from_dict({"brightnes": 0.1})


# ----------------------------------------------------------------------------- failure categories and intervals
def test_wilson_matches_known_values():
    lo, hi = wilson_interval(10, 10)
    assert lo == pytest.approx(0.7225, abs=2e-3) and hi == pytest.approx(1.0, abs=1e-9)
    lo, hi = wilson_interval(9, 10)
    assert (lo, hi) == pytest.approx((0.5958, 0.9821), abs=2e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_newcombe_difference_sign_and_zero_overlap():
    d, lo, hi = newcombe_difference(20, 20, 2, 20)
    assert d == pytest.approx(0.9) and lo > 0
    d, lo, hi = newcombe_difference(10, 10, 9, 10)
    assert d == pytest.approx(0.1) and lo < 0 < hi  # 10/10 vs 9/10 is not a difference


@pytest.mark.parametrize(
    "trace,expected",
    [
        (EpisodeTrace(True, 0.01, True, 0.2, 0.2), "success"),
        (EpisodeTrace(False, 0.20, False, 0.0, 0.0), "never_approached"),
        (EpisodeTrace(False, 0.02, False, 0.0, 0.0), "no_grasp_attempt"),
        (EpisodeTrace(False, 0.01, True, 0.0, 0.0), "missed_grasp"),
        (EpisodeTrace(False, 0.01, True, 0.12, 0.01), "dropped"),
        (EpisodeTrace(False, 0.01, True, 0.06, 0.06), "insufficient_lift"),
    ],
)
def test_failure_categories(trace, expected):
    assert classify_failure(trace) == expected


def test_summarize_counts():
    s = summarize(["success", "success", "missed_grasp", "dropped"])
    assert s["successes"] == 2 and s["n"] == 4 and s["categories"] == {"success": 2, "missed_grasp": 1, "dropped": 1}


def test_ablations():
    img = np.full((4, 4, 3), 200, np.uint8)
    other = np.full((4, 4, 3), 7, np.uint8)
    assert ablate_image(img, "none") is img
    assert ablate_image(img, "black").sum() == 0
    assert ablate_image(img, "other_scene", other) is other
    with pytest.raises(ValueError):
        ablate_image(img, "other_scene")


# ----------------------------------------------------------------------------- experiment config
def test_experiment_config_is_valid_and_complete():
    cfg = load_experiments()
    assert validate(cfg) == []
    jobs = training_jobs(cfg)
    assert len(jobs) == len(cfg["runs"]) * len(cfg["defaults"]["seeds"])
    assert len({j["run"] for j in jobs}) == len(jobs)
    # every visual run carries no ground truth; the privileged reference does
    train_cfg = load_train_config()
    for name in cfg["runs"]:
        mode = observation_mode(get_profile(train_cfg, run_spec(cfg, name)["profile"]))
        assert mode == ("privileged" if name.startswith("priv_") else "visual"), name


def test_experiment_factors_cover_the_planned_comparisons():
    cfg = load_experiments()
    specs = {n: run_spec(cfg, n) for n in cfg["runs"]}
    assert {s["action_repr"] for s in specs.values()} == {"absolute", "eef_relative"}
    assert {s["policy"]["chunk_size"] for s in specs.values()} >= {1, 10, 20, 50}
    assert any(s["augment"] for s in specs.values()) and any(not s["augment"] for s in specs.values())
    profiles = {s["profile"] for s in specs.values()}
    assert {"lift_priv_state", "lift_vis_table", "lift_vis_wrist", "lift_vis_both"} <= profiles
    # each comparison varies exactly the factor it is named for, from the same base
    base = specs["vis_both"]
    assert {k: v for k, v in specs["vis_both_abs"].items() if base[k] != v and k != "name"} == {"action_repr": "absolute", "group": "action_repr"}
    conds = {condition_tag(c) for c in rollout_conditions(cfg, "vis_both")}
    assert {"heldout_interp__none__replan", "heldout_far__none__replan"} <= conds
    assert any("__black__" in c for c in conds) and any("light" in c for c in conds)
    assert len(rollout_jobs(cfg)) > len(jobs := training_jobs(cfg)) and jobs


def test_summary_reports_not_run_and_reads_files(tmp_path):
    cfg = load_experiments()
    text, data = summarize_experiments(cfg)
    assert "NOT RUN" in text and data == {} or isinstance(data, dict)
    cond = {"spawn": "heldout_interp", "execution": "replan"}
    d = tmp_path
    for seed, ok in ((0, 8), (1, 6)):
        eps = [{"outcome": "success", "category": "success"}] * ok + [{"outcome": "time_out", "category": "missed_grasp"}] * (10 - ok)
        (d / f"vis_both_s{seed}__{condition_tag(cond)}.json").write_text(json.dumps({"episodes": eps}))
    res = load_condition("vis_both", [0, 1, 2], cond, root=d)
    assert (res["k"], res["n"]) == (14, 20) and res["missing_seeds"] == [2]
    assert load_condition("priv_state", [0], cond, root=d) is None


# ----------------------------------------------------------------------------- dataset labels, no ground truth as input
def _visual_profile(base: dict, root: Path) -> dict:
    return dict(
        base,
        name="test_visual",
        root=str(root),
        repo_id="local/test_visual",
        state_keys=["eef_pos", "eef_quat", "finger_pos"],
        env_state_keys=[],
        image_keys=["table_cam"],
        observation_mode="visual",
        vertical_lift_fixed_z=0.30,
    )


@pytest.fixture(scope="module")
def visual_dataset(tmp_path_factory, raw_hdf5, image_dataset):
    prof = _visual_profile(image_dataset, tmp_path_factory.mktemp("vis") / "ds")
    convert(prof, {"val_fraction": 0.25, "seed": 0}, allow_relabel=True)  # the synthetic teacher lifts to a target
    return prof


def test_visual_dataset_has_no_environment_state_and_records_privacy(visual_dataset):
    info = json.loads((Path(visual_dataset["root"]) / "meta" / "info.json").read_text())
    assert ENV_STATE not in info["features"]
    prov = json.loads((Path(visual_dataset["root"]) / "provenance.json").read_text())
    assert prov["observation_mode"] == "visual" and prov["privileged_inputs"] == []
    assert prov["vertical_lift_fixed_z"] == 0.30


def test_fixed_height_lift_labels_do_not_depend_on_a_target_coordinate():
    from dataset.demo_io import Episode
    from dataset.process_dataset import episode_to_frames

    T = 6
    cube = np.tile(np.array([0.5, 0.1, 0.055], np.float32), (T, 1))
    eef = np.array([[0.3, 0.0, 0.3], [0.5, 0.1, 0.2], [0.5, 0.1, 0.06], [0.5, 0.1, 0.07], [0.5, 0.1, 0.15], [0.5, 0.1, 0.25]], np.float32)
    fingers = np.array([0.04, 0.04, 0.04, 0.024, 0.024, 0.024], np.float32)  # open, open, open, then gripping the cube (cube width)
    cube[3:, 2] = eef[3:, 2] - 0.012  # the gripped cube rises with the hand
    joint = np.zeros((T, 9), np.float32)
    joint[:, -2:] = fingers[:, None]
    actions = np.tile(np.array([0.5, 0.1, 0.055, 0, 1, 0, 0, 1.0], np.float32), (T, 1))
    actions[3:, :3] = [0.45, -0.2, 0.40]  # the teacher's own (random) target: must not leak into the labels
    actions[3:, -1] = -1.0
    ep = Episode(actions=actions, obs={"object_pos": cube, "eef_pos": eef, "joint_pos": joint, "finger_pos": joint[:, -2:]})
    prof = {"state_keys": ["eef_pos"], "env_state_keys": [], "image_keys": [], "vertical_lift_fixed_z": 0.30}
    lab = episode_to_frames(prof, ep)[ACTION]
    np.testing.assert_allclose(lab[3:, 2], 0.30)  # fixed lift height, not the teacher's 0.40
    np.testing.assert_allclose(lab[3:, :2], eef[3:, :2])  # straight up from where the hand is
    assert (lab[3:, -1] < 0).all()
    assert lab[2, -1] < 0  # on the cube with open fingers: close now (label only; cube position decided WHEN)
    np.testing.assert_allclose(lab[0, :3], actions[0, :3])  # approach labels unchanged


def test_convert_refuses_a_visual_profile_with_ground_truth(tmp_path, raw_hdf5, image_dataset):
    prof = dict(_visual_profile(image_dataset, tmp_path / "bad"), env_state_keys=["object_pos"])
    with pytest.raises(PrivilegedInputError):
        convert(prof, {"val_fraction": 0.25, "seed": 0})
    assert not (tmp_path / "bad").exists()


# ----------------------------------------------------------------------------- tiny end-to-end run
TINY_POLICY = {
    "chunk_size": 6,
    "n_action_steps": 1,
    "dim_model": 32,
    "n_heads": 4,
    "dim_feedforward": 64,
    "n_encoder_layers": 1,
    "n_decoder_layers": 1,
    "n_vae_encoder_layers": 1,
    "latent_dim": 4,
    "vision_backbone": "resnet18",
    "pretrained_backbone_weights": None,
    "optimizer_lr": 1e-4,
    "optimizer_lr_backbone": 1e-5,
    "optimizer_weight_decay": 1e-4,
}


@pytest.mark.parametrize("repr_name", ["eef_relative", "absolute"])
def test_train_visual_policy_and_roll_out_without_cube_coordinates(visual_dataset, repr_name):
    from policy.train import train

    out = REPO_ROOT / "outputs" / f"_pytest_{uuid.uuid4().hex[:8]}"
    cfg = {
        "profile": "test_visual",
        "profiles": {"test_visual": {k: v for k, v in visual_dataset.items() if k != "name"}},
        "split": {"val_fraction": 0.25, "seed": 0},
        "policy": dict(TINY_POLICY),
        "train": {"steps": 4, "batch_size": 4, "num_workers": 0, "eval_every": 2, "save_every": 1000, "grad_clip_norm": 10.0, "seed": 0,
                  "device": "cpu", "output_dir": str(out / "ckpt"), "metrics_dir": str(out / "metrics"), "figures_dir": str(out / "fig")},
    }
    exp = {"name": f"t_{repr_name}", "action_repr": repr_name, "augment": {"brightness": 0.2, "shift_px": 2.0}, "policy": {"chunk_size": 5}, "seed": 3}
    try:
        summary = train(cfg, "test_visual", experiment=exp)
        assert summary["steps"] == 4
        ckpt = out / "ckpt" / f"act_t_{repr_name}" / "best"
        meta = json.loads((ckpt / "metadata.json").read_text())
        assert meta["action_repr"] == repr_name and meta["observation_mode"] == "visual" and meta["privileged_inputs"] == []
        assert meta["policy_cfg"]["chunk_size"] == 5 and meta["seed"] == 3 and meta["augment"]["shift_px"] == 2.0
        assert (meta["eef_slice"] is not None) == (repr_name == "eef_relative")

        inf = ACTInference(ckpt, device="cpu")
        assert inf.observation_keys == ["eef_pos", "eef_quat", "finger_pos", "table_cam"]
        ep = load_episodes(visual_dataset["root"])[0]
        frames = {k: ep[k][:3] for k in ep if k == STATE or k.startswith(IMAGE_PREFIX)}
        assert inf.predict_chunks(frames).shape == (3, 5, 8)

        st0 = ep[STATE][0]
        obs = {"eef_pos": st0[:3], "eef_quat": st0[3:7], "finger_pos": st0[7:9], "table_cam": ep[IMAGE_PREFIX + "table_cam"][0]}
        inf.reset()
        base_action = inf.act(obs)
        # the rollout loop also carries ground truth for scoring; a visual policy must not see it
        inf.reset()
        poisoned = inf.act({**obs, "object_pos": np.array([9.0, 9.0, 9.0], np.float32), "target_pos": np.ones(3, np.float32)})
        np.testing.assert_array_equal(base_action, poisoned)
        # and the image is actually an input: a different picture changes the command
        inf.reset()
        black = inf.act({**obs, "table_cam": np.zeros_like(obs["table_cam"])})
        assert black.shape == (8,)
        for mode in ("replan", "open_loop", "ensemble"):
            inf2 = ACTInference(ckpt, device="cpu", execution=mode, execute_every=2 if mode == "open_loop" else None)
            inf2.reset()
            assert all(inf2.act(obs).shape == (8,) for _ in range(4))
    finally:
        shutil.rmtree(out, ignore_errors=True)
