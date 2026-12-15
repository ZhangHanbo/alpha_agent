# Learned policy integrations

Treat a learned policy as a proposal source behind a tool. Look up its output type, embodiment, frame, training domain and execution owner before using any tensor.

| Example | Output and current boundary |
| --- | --- |
| ContactDiffusion FetchBench | Replay of optical-frame `GraspCandidates` with scores and paired contacts. Empty output means no candidate. Check feasibility separately. |
| Visibility-Awared Mobile Grasping | The replay bridge transforms optical poses to world coordinates with `world_from_camera`, preserving the candidate order. Verify calibration and controller bindings before live use. |
| UMI-Field PushT | A replayed `TargetPose` in world coordinates with xyzw orientation. Reobserve before the next target. |
| π0.5 LIBERO | `ActionChunk` of ten normalized 7D actions, 20 Hz, at most five per prefix. The diagnostic endpoint uses no learned weights. |
| NMX | The HIVE recipe uses right then left relative TCP, rotation columns and width at 30 Hz. A separately trained NMX VLA needs its own identity and timing adapter. |
| Noe0 / WAM | Treat unbound providers as unavailable. A placeholder cannot establish inference support. |

## Check a deployment

Start with `examples/policies/diagnostic.py`. Compare independently pinned metadata to the handshake, including the diagnostic flag and checkpoint digest. The diagnostic route tests the protocol only. Keep learned policy performance results separate from replay and diagnostic evidence.

## Isolate inference by trial

In [simulation evaluation](experiments.md), bind the skill with `policy.open(episode_id, skill_call_id, trial_id=trial_id)`. Pass the current observation and a monotonic control step to `policy.infer(observation, control_step=step, trial_id=trial_id)`. Repeating an identical request should return the original prediction. Never carry old observations or unused actions into a new trial.

`continue` preserves the trial and scene. On `restart`, close the previous stream, acquire fresh observations and target handles, and open a stream with the new trial ID. Call, control, time and revision budgets remain shared across the episode. When an older service omits `supports_trial_id` from its handshake, the SDK preserves the episode ID and encodes the trial in a unique skill call ID. The host selects the executed prefix of the predicted actions.
