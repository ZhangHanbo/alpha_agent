# Worker and recording formats

Use these details to diagnose traces. Applications should depend on the SDK records and published schemas.

## Worker messages

The simulator RPC carries native requests under `rigo.rpc/v1`. The isolated plugin worker uses its own line-delimited protocol. Its initialization checks the contract and SHA-256 of the streamed wheel. Each decision binds ordinal, observation ID and a one-turn token. Unexpected output on stdout can corrupt the exchange.

## Evidence ownership

A run groups episodes. A bundle contains an indexed manifest, events, terminal result and optional turn images or video. Method artifacts describe decision logic. Keep evaluator-only state and private fields outside the public model view. If an event sequence ends early, inspect completeness before comparing scores.

Console routes and implementation modules can change without a Python SDK release. Use [published interfaces](protocols.md) in integrations.
