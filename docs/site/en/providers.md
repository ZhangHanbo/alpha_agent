# Add a tool or provider

For an existing capability, start with the narrowest binding. This `tools` section maps integer `x` and `y` to `pixel: [x, y]` and preserves the target's verification contract.

```json
{
  "profile": "matched-arm",
  "bindings": {
    "pixel_to_position": {"tool": "project_target", "wrapper": "pixel_xy"}
  }
}
```

## Register new behavior

A provider is trusted host code. A submitted plugin cannot add native tools. Implement the provider in the integration layer and declare its identity, version, input schema, frames, units, effect class, dependencies and postconditions. Pin its revision in the run configuration.

## Test refusal as well as success

Test missing cameras, stale observation IDs, invalid shapes and unavailable providers. For a learned action also test out-of-distribution input, a shortened prefix and an uncertain terminal effect. Check that refused calls consume no controls and that the provider cannot reset the episode.
