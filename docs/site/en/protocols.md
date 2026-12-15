# Public contracts

See [Harness v2 evaluation](experiments.md) for version boundaries.

The Python package version describes the distribution. Each wire or structural contract has its own version. Reject an unknown contract before interpreting its payload.

| Contract | Boundary | Check |
| --- | --- | --- |
| `rigo.contract/v1` | Session call and receipt | Request and observation IDs, phase, status and verification |
| `rigo.harness/v1` | Trusted hosted method | Episode, model and tool ports plus optional preparation |
| `rigo.harness/v2` | Experimental protocol | Explicit experience, budget, recovery and debugging scopes. Check runtime support separately. |
| `rigo.plugin/v1` | Isolated decision worker | Digest, permissions, seed, turn and proposal |
| `rigo.model/v1` | Rigo model service | Session, fingerprint and response identity |
| `hive.learned/v1` | Learned policy | Stream identity, metadata, action representation and horizon |
| `rigo.station/v1` | Read-only evidence | Pinned station and unchanged command count |
| `rigo.event/v1` / `rigo.bundle/v1` | Recorded evidence | Order, completeness and artifact integrity |

## Choose the correct call surface

A public SDK `Episode.call` returns a typed `TurnResult`. A hosted `EpisodePort` uses dictionary views. A plugin returns a single proposal and the host binds it to the pending observation. A MCP client discovers the session's current tool schemas. Do not forward raw worker messages across these interfaces.
