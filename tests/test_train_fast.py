from policy.train import FAST_EVAL_EVERY, FAST_STEPS, FAST_TAG, fast_settings


def test_fast_caps_long_runs_and_tags_outputs():
    tcfg = {"steps": 3000, "eval_every": 250, "save_every": 1000}
    out, name = fast_settings(tcfg, "nvidia_stack_human")
    assert out["steps"] == FAST_STEPS
    assert out["eval_every"] == FAST_EVAL_EVERY
    assert out["save_every"] == FAST_STEPS
    assert name == "nvidia_stack_human" + FAST_TAG
    # the caller's config is not mutated
    assert tcfg["steps"] == 3000


def test_fast_keeps_short_runs_short():
    tcfg = {"steps": 30, "eval_every": 10, "save_every": 1000}
    out, _ = fast_settings(tcfg, "synthetic_lift")
    assert out["steps"] == 30
    assert out["eval_every"] == 10
