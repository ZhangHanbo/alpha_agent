<section class="hero">
<img src="assets/arm.svg" alt="A gripper above a block. The tool center point and target are separate measurements.">
<span class="eyebrow">ALPHA AGENT · SDK 1.2.0</span>
<h1>Build a robot agent.<br>Verify each step.</h1>
<p>Start with a local simulation. Swap one component, inspect its decisions and compare the evidence from the same task.</p>
<a class="tile" href="install.html">Get started <span>→</span></a>
</section>

## Explore the system

<div class="cards">
<a class="tile" href="architecture.html"><b>Architecture Explorer</b><span>Follow a decision from model input to an environment receipt.</span></a>
<a class="tile" href="configure.html"><b>Agent Configurator</b><span>Combine a harness, model, tools and environment. Save a JSON draft.</span></a>
<a class="tile" href="tools.html"><b>Tool Catalog</b><span>Find arguments, units, providers and postconditions by capability.</span></a>
<a class="tile" href="episode.html"><b>Experiment Explorer</b><span>Inspect each observation, receipt and remaining budget.</span></a>
<a class="tile" href="policy.html"><b>Policy Explorer</b><span>Change how far a policy predicts and how much may execute.</span></a>
<a class="tile" href="reference/index.html"><b>Python SDK</b><span>Look up signatures, typed records, exceptions and contracts.</span></a>
</div>

## First local check

From the unpacked release with the [host extra installed](install.md), use a new directory.

```bash
python examples/quickstart/smoke.py --output ../runs/first
```

Read [the first episode](first-episode.md) to interpret the result. The offline example needs no API credentials, model weights or robot. This site runs entirely in your browser. A command you choose to run outside the site can have additional prerequisites.
