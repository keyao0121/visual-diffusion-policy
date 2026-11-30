"""CPU integration check on a single Square PH demonstration."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from diffusion_policy.common.normalize_util import (
    get_identity_normalizer_from_stat,
    get_image_range_normalizer,
    get_range_normalizer_from_stat,
    robomimic_abs_action_only_normalizer_from_stat,
)
from diffusion_policy.model.common.normalizer import LinearNormalizer


def stats(array):
    return dict(min=array.min(0), max=array.max(0), mean=array.mean(0), std=array.std(0))


def read_batch(path, shape_meta):
    with h5py.File(path, "r") as dataset:
        data = dataset["data"]
        env = json.loads(data.attrs["env_args"])["env_name"]
        if env != "NutAssemblySquare":
            raise ValueError(f"expected NutAssemblySquare, got {env}")
        demo = data["demo_0"]
        normalizer = LinearNormalizer()
        obs = {}
        for key, meta in shape_meta.obs.items():
            values = demo["obs"][key]
            if meta.get("type") == "rgb":
                frames = np.moveaxis(values[:4], -1, 1).astype(np.float32) / 255
                normalizer[key] = get_image_range_normalizer()
            else:
                all_values = values[:].astype(np.float32)
                frames = all_values[:4]
                make_normalizer = get_identity_normalizer_from_stat if key.endswith("quat") else get_range_normalizer_from_stat
                normalizer[key] = make_normalizer(stats(all_values))
            obs[key] = torch.from_numpy(np.stack([frames[:2], frames[2:4]]))

        actions = demo["actions"][:]
        rotation = Rotation.from_rotvec(actions[:, 3:6]).as_matrix()[:, :2, :].reshape(-1, 6)
        actions = np.concatenate([actions[:, :3], rotation, actions[:, 6:7]], axis=1).astype(np.float32)
        normalizer["action"] = robomimic_abs_action_only_normalizer_from_stat(stats(actions))
        return {"obs": obs, "action": torch.from_numpy(np.stack([actions[:16], actions[2:18]]))}, normalizer


def run(dataset, output):
    file_hash = hashlib.sha256()
    with dataset.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            file_hash.update(chunk)
    report = dict(dataset_sha256=file_hash.hexdigest(), demonstration="demo_0", device="cpu",
                  torch_version=str(torch.__version__), seed=42, inference_steps=100,
                  unet_widths=[32, 64, 128], batch_size=2, normalization="demo_0", variants={})
    config_dir = Path(__file__).resolve().parents[1] / "diffusion_policy" / "config"
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    torch.set_num_threads(2)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        for variant in ["baseline", "memory"]:
            torch.manual_seed(42)
            cfg = hydra.compose(config_name="square_visual_" + variant,
                                overrides=["policy.down_dims=[32,64,128]", "policy.num_inference_steps=100"])
            batch, normalizer = read_batch(dataset, cfg.shape_meta)
            policy = hydra.utils.instantiate(cfg.policy)
            policy.set_normalizer(normalizer)
            optimizer = hydra.utils.instantiate(cfg.optimizer, params=policy.parameters())
            losses, gradients = [], []
            for _ in range(3):
                optimizer.zero_grad()
                loss = policy.compute_loss(batch)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite diffusion loss")
                loss.backward()
                losses.append(loss.item())
                if variant == "memory":
                    grad = policy.memory.in_proj.weight.grad.norm().item()
                    if not np.isfinite(grad) or grad <= 0:
                        raise ValueError("missing memory gradient")
                    gradients.append(grad)
                optimizer.step()
            policy.eval()
            with torch.no_grad():
                actions = policy.predict_action(batch["obs"])["action"]
            if actions.shape != (2, 8, 10) or not torch.isfinite(actions).all():
                raise ValueError("invalid sampled action chunk")
            report["variants"][variant] = dict(losses=losses, memory_gradient_norms=gradients,
                                               action_shape=list(actions.shape))
    with output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.output)
