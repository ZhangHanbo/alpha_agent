# Install the offline host

Use a trusted release archive for the exact OS, architecture and CPython minor version in `compatibility.json`. The host includes a local PyBullet example and client interfaces. It contains no model weights or hardware drivers.

## Verify and install

Run from a fresh extraction. Obtain the expected SHA-256 of `SHA256SUMS` independently and use a trusted verifier. The verifier exercises an isolated installation and a simulation. The following commands create a separate environment for later work.

```bash
python verify_release.py . --sha256 "$TRUSTED_SUMS_SHA256"
python -m venv ../rigo-venv
. ../rigo-venv/bin/activate
python -m pip install --no-index --find-links ./wheelhouse 'alpha-agent-sdk[host]==1.2.0'
python -m pip check
```

Keep the release unchanged. Store outputs, local configuration and environments outside it. If pip cannot resolve a package offline, compare the interpreter and wheel tags with the release manifest before trying another archive.

## Discover installed components

```python
from alpha_agent_sdk import Rigo

registry = Rigo().registry
print(registry.harnesses())
print([tool.name for tool in registry.tools()])
```

This lists registered definitions. Only the active episode can tell you which tools it permits. The isolated plugin image includes its own SDK subset. Never add the host extra to a submitted plugin wheel.

[Run the first episode](first-episode.md)
