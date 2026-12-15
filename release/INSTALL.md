# Alpha Agent SDK 1.2.0 · Offline host

Use the CPython minor version, OS and CPU listed in `compatibility.json`. Start in a fresh extraction directory. Keep the release unchanged and store virtual environments, results and notes outside it.

Verify the digest of `SHA256SUMS` against a separately trusted value before running any bundled program. Use a trusted copy of the verifier when the package source is uncertain. File checks alone cannot authenticate a distributor.

```sh
python verify_release.py . --sha256 "$TRUSTED_SUMS_SHA256" --report ../rigo-verification.json
```

The verifier checks the entire inventory and component pins, installs from local wheels in a disposable environment, checks the installed package payloads and runs the quickstart simulation. To keep an environment for further use, run these commands from the extracted directory.

```sh
python -m venv ../rigo-venv
. ../rigo-venv/bin/activate
python -m pip install --no-index --find-links ./wheelhouse 'alpha-agent-sdk[host]==1.2.0'
python -m pip check
python examples/quickstart/smoke.py --output ../rigo-quickstart
python examples/evaluation/paired.py --output ../rigo-paired
```

Choose a fresh output directory on each run. Open [the offline documentation](documentation/index.html) for examples and API reference. Machine-readable schemas are in `schemas/`. The `host` profile targets a local PyBullet simulation and client-side policy interfaces. It contains no model weights, hardware drivers or deployed policy servers. Native benchmark runtimes require separate provisioning.

Check `MANIFEST.json` for the source revisions, release mode, wheel digests and file digests. Development packages include a digest of local changes and must stay separate from production runs. See [distribution notices](licenses/README.md).

CAP, HIVE, AlphaGym and the OpenPI client are built directly from the Git revisions in `release/components.toml`. Verification exercises both v1 and v2 in an isolated interpreter, including paired Franka evaluation and offline replay. The deterministic gripper diagnostic is expected to leave the block transfer incomplete.
