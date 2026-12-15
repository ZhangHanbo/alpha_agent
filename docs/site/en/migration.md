# Migration and changelog

## 1.2.0

v1 and plugin imports remain supported. Use `Rigo.evaluation` and fresh v2 factories for simulation research. The `agentic_libero` harness is retired. Choose a supported method explicitly and remove its RSI settings. Existing [RSI evidence](rsi.md) keeps the original method name. Historical costs without evidence stay unknown. [Migration example](experiments.md)

Follow the package version for Python changes and the [protocol table](protocols.md) for wire compatibility. Keep a known-good bundle before switching components.

## 1.1.0

The SDK adds typed contracts, a host client, a single-use episode context and explicit recording, environment and policy modules. Use `alpha_agent_sdk.plugins` for plugin authoring and `alpha_agent_sdk.Rigo` for applications. The host extra pins separate component packages.

## From 1.0.0

The original SDK served isolated decision plugins. Existing factory and proposal patterns remain available. Keep plugin wheels dependency-free. Do not import host clients into a worker.

## Moving application code

Replace direct runtime imports with SDK records. Pass the observation ID explicitly, call `finish` and check both execution status and native outcome. Regenerate the plan and compare cases, budgets and binding digests before rerunning. Retain previous manifests for rollback.
