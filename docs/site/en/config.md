# Configuration and errors

Keep a portable experiment separate from machine paths and credentials. Use `RunConfig.to_dict()` to emit the CLI representation. Validate against the <a href="../data/schemas/RigoConfig.json">run schema</a> or <a href="../data/schemas/PluginManifest.json">plugin manifest schema</a>.

## Configuration lookup

The CLI resolves `--local PATH` before the subcommand, then `RIGO_LOCAL_CONFIG`, the working directory's `rigo.local.json` and the user configuration directory. Prefer an explicit file for automation. `--plugin` replaces the policy in a preset, including its settings. Keep settings in the preset if they matter.

## Common failures

| Signal | What to do |
| --- | --- |
| `MissingDependencyError` | Check the host extra, Python version and optional worker installation |
| `ContractError` | Match field types, identity, frame and observation freshness |
| `PolicyError` | Check stream ownership and close acknowledgements |
| `FileExistsError` | Pick a new output path and preserve existing evidence |
| Unavailable tool | Compare the current episode's schemas, capabilities and provider pins |

Use <a href="reference/cli.html">the generated command list</a> for accepted flags. Never paste a credential value into a shared configuration.
