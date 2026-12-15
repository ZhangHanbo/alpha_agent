# Mac and Linux services

Keep the control plane, simulation worker and model service independently identifiable. Check the release platform before installing an offline wheelhouse.

## Mac controller

Install the matching host package, configure local paths and open the Console on loopback. Use the installed PyBullet example before introducing an external service. Keep model weights on the intended inference host.

## Linux inference host

Stage the chosen model revision separately. Record the checkpoint hash, preprocessing, runtime engine, dtype, available memory and control rate. An OpenAI-compatible endpoint can run on a GPU or a CPU. A transport label alone cannot identify the engine. Compare latency only under matched conditions.

For Rigo model serving, use `model_servers` and `model_profiles` with an expected model fingerprint. For a Chat Completions endpoint use `api_models`. HIVE requires a separately pinned binary policy handshake. Keep these services on loopback behind an authenticated private tunnel.

## Isolated plugin worker

Use the approved Linux Docker image with the configured gVisor runtime. Review the image identity, resource limits and teardown. Reserve SSH standard streams for the protocol. The controller sends the wheel and permitted inputs. Keep endpoint credentials on the controller.
