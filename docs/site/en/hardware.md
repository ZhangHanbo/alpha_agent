# Real stations

The SDK borrows an existing CAP MCP session in observation mode. This interface cannot home, reset or dispatch a motion. A successful observation does not authorize deployment.

## Session versus episode

The station runtime ID identifies a continuing controller session. Each admitted observation has an independent episode ID, an observation budget of one and a control budget of zero. Closing that episode releases the client attachment. It does not imply a physical reset.

A manipulation trial would also need an operator-defined start state, a goal, stop authority and a verified task outcome. The current read-only path records an unscored result. Do not label it as a failed manipulation or include it in a success-rate denominator.

## Readiness evidence

Use the asynchronous `Rigo().stations.doctor` and `stations.observe` only against an already authorized endpoint. Keep the expected station identity and calibration in a reviewed local file. The latter can record one or two observations. Verify unchanged command counters. [Review the checklist](readiness.md).
