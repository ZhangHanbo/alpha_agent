import asyncio

import numpy as np
import pytest


pytestmark = pytest.mark.policy_wire


@pytest.fixture(scope="module")
def policy_module():
    pytest.importorskip("hive.upstream")
    return pytest.importorskip("alpha_agent.integrations.rlinf.serve")


class Model:
    def __init__(self):
        self.offsets = []
        self.invalid = False

    def predict_action_batch(self, batch, *, mode, rng):
        if self.invalid:
            return np.full((1, 5, 7), np.nan), {}
        assert mode == "eval"
        assert batch["task_descriptions"] == ["move the cube"]
        for key in ("main_images", "wrist_images"):
            image = batch[key]
            assert image.shape == (1, 256, 256, 3) and image.dtype == np.uint8
        assert batch["main_images"][0, 0, 0, 0] == 1
        assert batch["wrist_images"][0, 0, 0, 0] == 2
        assert batch["states"].dtype == np.float32
        np.testing.assert_array_equal(batch["states"], np.arange(8)[None])
        offset = rng.uniform(0.1, 0.2)
        self.offsets.append(offset)
        actions = np.tile(np.arange(5, dtype=np.float32)[None, :, None] / 4 + offset, (1, 1, 7))
        return actions, {}


def observation(episode, step):
    image = np.zeros((256, 256, 3), np.uint8)
    wrist_image = np.zeros_like(image)
    image[0, 0, 0] = 1
    wrist_image[0, 0, 0] = 2
    return {
        "image": image,
        "wrist_image": wrist_image,
        "state": np.arange(8, dtype=np.float64),
        "prompt": "move the cube",
        "episode_id": episode,
        "control_step": step,
    }


def test_rlinf_websocket_batches_observations_and_resets_the_chunk(policy_module):
    from hive.upstream import websocket_server_class
    from openpi_client import msgpack_numpy
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    model = Model()
    policy = policy_module.compose_policy(model, np.random.default_rng, 9)
    server = websocket_server_class()(policy)

    async def exercise():
        packer = msgpack_numpy.Packer()
        async with serve(server._handler, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as client:
                assert msgpack_numpy.unpackb(await client.recv()) == {}

                async def infer(episode, step):
                    await client.send(packer.pack(observation(episode, step)))
                    return msgpack_numpy.unpackb(await client.recv())

                first = await infer("a", 0)
                second = await infer("a", 1)
                assert len(model.offsets) == 1
                np.testing.assert_allclose(second["actions"], first["actions"] + 0.25)

                same_case = await infer("a", 0)
                np.testing.assert_array_equal(same_case["actions"], first["actions"])
                another_case = await infer("b", 0)
                assert not np.array_equal(another_case["actions"], first["actions"])
                for step in range(1, 5):
                    result = await infer("b", step)
                    np.testing.assert_allclose(result["raw_actions"], another_case["actions"] + step / 4)
                np.testing.assert_array_equal(result["actions"], np.ones(7))

                next_chunk = await infer("b", 5)
                assert len(model.offsets) == 4
                np.testing.assert_allclose(next_chunk["actions"], np.full(7, model.offsets[-1]))

                model.invalid = True
                await client.send(packer.pack(observation("invalid", 0)))
                response = await client.recv()
                assert isinstance(response, str) and "finite LIBERO action batch" in response

    asyncio.run(asyncio.wait_for(exercise(), timeout=10))


@pytest.mark.parametrize("actions", [np.zeros((1, 4, 7)), np.full((1, 5, 7), np.nan)])
def test_rlinf_rejects_invalid_action_chunks(actions, policy_module):
    class BadModel:
        def predict_action_batch(self, *_args, **_kwargs):
            return actions, {}

    policy = policy_module.compose_policy(BadModel(), np.random.default_rng, 0)
    with pytest.raises(ValueError, match="finite LIBERO action batch"):
        policy.infer(observation("a", 0))


def test_rlinf_serving_validates_assets_before_importing_the_runtime(tmp_path, policy_module):
    with pytest.raises(FileNotFoundError, match="checkpoint is missing"):
        policy_module.load_policy(tmp_path / "missing", tmp_path / "norm_stats.json", seed=0)
    with pytest.raises(ValueError, match="norm_stats.json file"):
        policy_module.load_policy(tmp_path, tmp_path / "norm_stats.json", seed=0)
