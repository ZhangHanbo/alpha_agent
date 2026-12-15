# CAP readiness and recovery

A readiness report applies to one station, one runtime and one observation window. It is not a permanent clearance.

## Review the pins

| Check | Stop and investigate when |
| --- | --- |
| Station identity | Kind, name, runtime version or configuration SHA-256 differs |
| Geometry | Base frame, calibration bundle or camera serials differ |
| Timing | Controller rate, command stream rate or maximum observation age fails |
| Authority | Observation mode is absent or command count changes |
| Evidence | A camera is missing, timestamps are stale or the session ID changes |

## Interpret doctor correctly

A simulator preset check inspects local requirements. A `real.yam` doctor attaches to an existing loopback MCP endpoint to acquire evidence. A simulated CAP station has `station_kind=sim`, even though it uses the station protocol.

## Recover without guessing

Stop the check on identity drift, lost connection or conflicting evidence. Preserve the report and last known counters. Re-establish the approved session, check its identity again and acquire a fresh observation in a new output directory. Never substitute a previous ready result.
