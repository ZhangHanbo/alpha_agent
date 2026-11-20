"""Serve an RLinf LIBERO π0.5 checkpoint in the isolated RLinf runtime."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from openpi_client.base_policy import BasePolicy

from hive import upstream
from hive.data.spec import LIBERO
from hive.policies.deploy import ActionBounds, ActionChunkBroker, EpisodeReset


MODEL_HORIZON = 10
EXECUTE_HORIZON = 5
DENOISE_STEPS = 3


class LiberoPolicy(BasePolicy):
    """Bridge a single HIVE observation to a batched RLinf inference call."""

    def __init__(self, model, make_rng, seed):
        self.model, self.make_rng, self.seed = model, make_rng, seed
        self.rng = None

    def reset(self):
        self.rng = None

    def infer(self, obs):
        LIBERO.validate_observation(obs)
        if self.rng is None:
            # HIVE sends the case ID over the wire. Seed independently of evaluation order.
            key = f"{self.seed}:{obs.get('episode_id', '')}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
            self.rng = self.make_rng(seed)

        actions, _ = self.model.predict_action_batch(
            {
                "main_images": np.asarray(obs["image"])[None],
                "wrist_images": np.asarray(obs["wrist_image"])[None],
                "states": np.asarray(obs["state"], dtype=np.float32)[None],
                "task_descriptions": [obs["prompt"]],
            },
            mode="eval",
            rng=self.rng,
        )
        if hasattr(actions, "detach"):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        expected = (1, EXECUTE_HORIZON, LIBERO.action_dim)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"RLinf must produce a finite LIBERO action batch with shape {expected}, got {actions.shape}")
        return {"actions": actions[0]}


def compose_policy(model, make_rng, seed):
    policy = LiberoPolicy(model, make_rng, seed)
    bounded = ActionBounds(policy, [-1] * LIBERO.action_dim, [1] * LIBERO.action_dim)
    return EpisodeReset(ActionChunkBroker(bounded, EXECUTE_HORIZON))


def load_policy(checkpoint, norm_stats, *, seed):
    # Preserve the norm_stats.json filename when it is a Hugging Face cache symlink.
    checkpoint = Path(checkpoint).expanduser().absolute()
    norm_stats = Path(norm_stats).expanduser().absolute()
    if not checkpoint.exists():
        raise FileNotFoundError(f"RLinf checkpoint is missing: {checkpoint}")
    if norm_stats.name != "norm_stats.json" or not norm_stats.is_file():
        raise ValueError(f"Expected a norm_stats.json file: {norm_stats}")

    import torch
    from omegaconf import OmegaConf

    if not torch.cuda.is_available():
        raise RuntimeError("The RLinf serving runtime requires a visible CUDA device")

    device = torch.device("cuda:0")
    config = OmegaConf.create(
        {
            "model_path": str(checkpoint),
            "model_type": "openpi",
            "precision": None,
            "pi05": True,
            "num_action_chunks": EXECUTE_HORIZON,
            "num_steps": DENOISE_STEPS,
            "action_dim": LIBERO.action_dim,
            "openpi_data": {"norm_stats_path": str(norm_stats)},
            "openpi": {
                "task": "eval",
                "config_name": "pi05_libero",
                "action_horizon": MODEL_HORIZON,
                "model_action_dim": 32,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "max_token_len": 200,
            },
        }
    )
    from rlinf.models.embodiment.openpi import get_model

    model = get_model(config).to(device).eval()

    def make_rng(episode_seed):
        return torch.Generator(device=device).manual_seed(episode_seed)

    return compose_policy(model, make_rng, seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        policy = load_policy(args.checkpoint, args.norm_stats, seed=args.seed)
        upstream.websocket_server_class()(policy, host="127.0.0.1", port=args.port).serve_forever()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"alpha-agent RLinf serve: {error}\n")


if __name__ == "__main__":
    main()
