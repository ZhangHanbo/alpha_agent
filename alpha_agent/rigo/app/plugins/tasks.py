"""Bind declarative task packages to existing host-owned reset and scoring definitions."""

from ..evaluation import available_partitions, select_cases


def task_config(package, base):
    spec = package.spec
    if spec.kind != "task" or base["backend"] not in spec.backends:
        raise ValueError("Incompatible base environment for task package")
    partitions = available_partitions(base)
    sources = {}
    cases = []
    for case in spec.cases:
        if case.partition not in partitions:
            raise ValueError(f"Unsupported base partition {case.partition}")
        if case.partition not in sources:
            sources[case.partition] = {row["id"]: row for row in select_cases(base, case.partition)}
        original = sources[case.partition].get(case.source_id)
        if original is None:
            raise ValueError(f"Unknown source case {case.source_id} in {case.partition}")
        row = {**original, "id": case.id, "source_case_id": case.source_id, "task_extension": package.identity}
        if case.instruction:
            row["extension_instruction"] = case.instruction
        cases.append(row)
    return {**base, "cases": cases, "extensions": {"task": spec.id, "digest": package.digest}}


def resolve_task(config, catalog, presets, *, preset=None):
    """Validate a copied launch against the same registered package and its host source cases."""
    extension = config.get("extensions", {})
    if not extension:
        return config
    if extension.keys() - {"task", "digest"} or not extension.get("task"):
        raise ValueError("Expected a task extension and optional digest")
    package = catalog.require(extension["task"], extension.get("digest"))
    base = package.spec.base_task
    if preset == base:
        return task_config(package, config)
    if base not in presets.configs:
        raise ValueError("Task extension needs a known simulator preset")
    reference = presets.load(presets.configs[base])
    if reference.get("backend") != config["backend"] or reference.get("simulator") != config.get("simulator"):
        raise ValueError("Task extension and simulator preset differ")
    resolved = task_config(package, reference)
    if "cases" in config:
        cases = {case["id"]: case for case in resolved["cases"]}
        if any(not isinstance(row.get("id"), str) or row != cases.get(row["id"]) for row in config["cases"]):
            raise ValueError("Exported cases differ from the task extension")
        resolved["cases"] = config["cases"]
    return {**config, "cases": resolved["cases"], "extensions": resolved["extensions"]}
