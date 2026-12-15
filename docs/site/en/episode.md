# Experiment Explorer

Choose v2 to explore the teaching experiment or import a redacted `report.json` up to 8 MiB. Select an episode and trial to inspect calls, program changes, recovery and private experience. Choose v1 for the original teaching trace. [Evaluation rules](experiments.md)

An episode starts from one admitted initial state, pursues one goal with one budget, and ends with a terminal reason. Recovery remains inside that attempt. Resetting to another initial state begins a different attempt.

<div data-lab="episode" class="lab"></div>

## Read the example

The third turn reports gripper execution but cannot establish an object grasp. The final illustrative score stays zero. Move backward to see when the evidence changed.

This local teaching format is **not a Rigo bundle**. Download the sample, change a value and re-import it. Only JSON up to 256 KiB and 100 turns is accepted. Remove images, instructions, identifiers and secrets before sharing. The page never sends the file anywhere.

## Real evidence

Use `Rigo.inspect` and `Rigo.validate` on a real bundle. `finish` persists the terminal result once. Abandoning an open context marks it incomplete. On an observation-only [station](hardware.md), the session may span multiple episodes with zero controls and no task score.
