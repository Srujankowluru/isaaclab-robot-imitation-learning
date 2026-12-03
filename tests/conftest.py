import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Keep Hugging Face datasets' lock/cache files inside the repo (git-ignored). A shared ~/.cache copy
# with files owned by another user breaks LeRobot's file locks. Set before any LeRobot import.
os.environ.setdefault("HF_DATASETS_CACHE", str(REPO_ROOT / ".cache" / "huggingface" / "datasets"))

import pytest  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))

from dataset.process_dataset import convert, load_train_config  # noqa: E402
from dataset.synthetic_data import generate  # noqa: E402

IMAGE_SIZE = 32


def tiny_profile(tmp: Path, raw: Path, images: bool = True) -> dict:
    return {
        "name": "test_synthetic",
        "raw_hdf5": str(raw),
        "root": str(tmp / ("lerobot_img" if images else "lerobot_state")),
        "repo_id": "local/test_synthetic",
        "fps": 50,
        "task": "SYNTHETIC test",
        "state_keys": ["joint_pos", "joint_vel", "eef_pos", "eef_quat"],
        "env_state_keys": ["object_pos", "target_pos"],
        "image_keys": ["table_cam"] if images else [],
    }


@pytest.fixture(scope="session")
def raw_hdf5(tmp_path_factory) -> Path:
    return generate(tmp_path_factory.mktemp("raw") / "synthetic.hdf5", episodes=4, seed=1, image_size=IMAGE_SIZE)


@pytest.fixture(scope="session")
def image_dataset(tmp_path_factory, raw_hdf5) -> dict:
    prof = tiny_profile(tmp_path_factory.mktemp("ds"), raw_hdf5, images=True)
    convert(prof, {"val_fraction": 0.25, "seed": 0})
    return prof


@pytest.fixture(scope="session")
def state_dataset(tmp_path_factory, raw_hdf5) -> dict:
    prof = tiny_profile(tmp_path_factory.mktemp("ds"), raw_hdf5, images=False)
    convert(prof, {"val_fraction": 0.25, "seed": 0})
    return prof


@pytest.fixture(scope="session")
def train_cfg() -> dict:
    return load_train_config()
