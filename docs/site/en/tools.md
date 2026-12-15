# Tool Catalog

Filter the installed registry by capability or example environment. The environment filter shows representative recipes. Check `ep.observe().tools` for the exact episode binding before making a call.

<div class="lab" data-lab="tools"></div>

## Interpret a schema

A required argument must be present and match the declared shape. A provider may also require a specific sensor or planner. Empty postconditions mean no extra named predicate is declared. Never infer task success from that absence.

See `examples/tools/catalog.py` and the <a href="reference/tools.html">complete input and receipt schemas</a>.
