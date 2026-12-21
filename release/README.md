# Build and validate the offline host

Use a native CPython 3.11 or 3.12 interpreter on macOS arm64 or Linux x86_64. Build once per OS, architecture and minor version. The wheel tags determine the minimum OS and libc versions. The four CI targets use macOS 15 and Ubuntu 24.04. macOS needs Xcode Command Line Tools for PyBullet.

Place the sibling checkouts named in [components.toml](components.toml) together. Initialize the OpenPI submodule at its pinned revision in Alpha Policy. The checkout SHA supplied to the builder pins both the host and SDK. Check out the exact 40-character commit for each sibling. The builder archives only the selected files from those commits and rejects obsolete source patches.

1. Generate the documentation and schema reference following the site build instructions. Run from the root of the host checkout.
2. Build a production package with a full, independently selected host SHA.
3. Validate in a disposable virtual environment. Store the printed SHA-256 of the checksum inventory separately from the distribution.

```sh
python scripts/build_release.py --host-commit "$REVIEWED_HOST_SHA" --output outputs/native-release
python scripts/verify_release.py outputs/native-release
```

For internal development use `--development` in place of `--host-commit` to include a digest of local changes to the host and SDK sources. Packaging accepts an optional `--wheel-cache PATH` with all locked third-party runtime and build wheels. This disables the package index. A local macOS CPython 3.11 or 3.12 PyBullet build is admitted only in development if its exact wheel digest is listed in [development-pybullet.sha256](constraints/development-pybullet.sha256). On macOS, place the upstream `pybullet-3.2.7.tar.gz` archive in the offline directory alongside the wheels. Production compiles it with the local Apple toolchain after pip verifies its hash against [host.txt](locks/host.txt). All other third-party dependencies require wheels.

The runner builds both Python wheels and native dependencies in temporary directories. No model, policy server or device is required. The verification phase runs with a clean home directory, outside the checkout, without inherited Python paths and with pip indexes disabled. It checks inventory, component versions and installed payloads before running the v1 smoke episode and a v2 preparation, paired evaluation and offline replay of both scoring trials. Use `--checksums-only` for a non-executing integrity check. Each wheelhouse includes one compatible version per dependency.

## Compatibility

The lock in `components.toml` pins AlphaGym 0.6.0 and CAP commit `e4d98e7`. Its legacy smoke checks cover V1 and V2. The local CAP V3 route requires a CAP checkout exposing `cap_harness.integration.rigo.local.resolve` and a compatible V3 host and SDK. For this route, follow [the source integration example](../docs/rigo-harness-v3.md#local-cap-simulation). Updating a production lock requires reviewed, reproducible sibling SHAs and a new validation run.

## Updating dependency locks

Regenerate both locks intentionally and review version and hash changes. The lock contains the hashes of upstream artifacts. Local native builds have their own digests in the final manifest. Revalidate all four targets when a pin changes.

```sh
for profile in build host; do
  uv pip compile --universal --python-version 3.11 --generate-hashes --no-header --no-annotate --no-emit-index-url -c release/constraints/host.txt release/profiles/$profile.in -o release/locks/$profile.txt
done
```

The manual release workflow reads pinned repositories with read-only permissions. Configure a read-only `RIGO_COMPONENTS_READ_TOKEN` for private sibling repositories. It retains controlled CI artifacts for seven days. It has no package registry or deployment step.
