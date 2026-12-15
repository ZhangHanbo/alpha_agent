# Compatibility and glossary

Match the SDK, runtime, environment and policy versions independently. A shared major version string does not establish that two action spaces agree.

| Page badge | What to rely on |
| --- | --- |
| Stable | Documented public behavior for the stated release |
| Experimental | An evolving workflow. Pin both ends before comparing runs |
| Integration | Depends on another runtime, asset, service or hardware profile |
| Internal | Diagnostic implementation detail. Avoid importing it |
| Deprecated | Existing callers may still work. Follow the migration guide |

## Terms used throughout

**Run** groups case attempts. **Episode** owns one attempt and one set of limits. **Turn** binds a decision to its observation. **Control** counts a native step. **Skill call** identifies one policy stream inside an episode.

**Harness** decides how to use a model and tools. A **provider** implements a capability. A **tool** describes a bounded request. A **receipt** records what execution and verification established. A **bundle** collects durable evidence.

## Before combining releases

Check `release/components.toml` and the exact host wheel set. Match observation names, action shape, units, frame, frequency, controller mode and checkpoint preprocessing. Reject missing metadata rather than guessing a conversion. See [protocols](protocols.md) and [migration](migration.md).
