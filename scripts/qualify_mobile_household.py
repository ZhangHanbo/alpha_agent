"""Qualify one mobile household task through a recorded Rigo campaign."""

import argparse
from copy import deepcopy
import json
from math import hypot, isfinite
from pathlib import Path
import sys

from alpha_agent.rigo.app.campaign import run_campaign
from alpha_agent.rigo.app.config import load_config
from alpha_agent.rigo.app.harnesses import EpisodePort
from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent.rigo.core.jsonio import read_json, write_new_json
from alpha_agent.rigo.eval.catalog import select_cases
from alpha_agent.rigo.learn.teacher_evidence import GRASP_MISS
from alpha_agent.rigo.recording import validate_bundle
from alpha_agent.rigo.runtime.tools.bindings import ToolBindings


BENCHMARKS = {
    "benchmark.robocasa365": ("RestockBowls", "pretrain"),
    "benchmark.behavior_1k": ("bringing_water", "train"),
}
VARIANTS = ("nominal", "blocked-route", "stale-target", "missed-grasp")


class QualificationFailure(ValueError):
    """The completed tool evidence did not meet the qualification condition."""


def _qualify_case(config, case_id, variants):
    simulator = config.get("simulator", {})
    benchmark = BENCHMARKS.get(simulator.get("env_id"))
    profile = config.get("tools")
    if isinstance(profile, dict):
        profile = profile.get("profile")
    if config.get("backend") != "alphagym" or not benchmark or not simulator.get("mobile_household"):
        raise ValueError("Qualification requires an AlphaGym mobile household benchmark")
    if profile != "mobile-household":
        raise ValueError("Qualification requires the mobile-household tool profile")
    (case,) = select_cases(config, "development", selected=(case_id,))
    if (case.get("task_id"), case.get("native_split")) != benchmark or case.get("faults"):
        raise ValueError(
            f"Select a nominal development reset for native split {benchmark[1]!r} and task {benchmark[0]!r}"
        )
    if simulator["env_id"] == "benchmark.behavior_1k" and (case.get("instance"), case.get("seed")) != (0, 0):
        raise ValueError("BEHAVIOR qualification uses native train ordinal 0 and seed 0")
    return [
        {
            **case,
            "id": f"{case_id}-{variant}",
            "qualification_variant": variant,
            "faults": [deepcopy(GRASP_MISS)] if variant == "missed-grasp" else [],
        }
        for variant in variants
    ]


def _requests_preparation(value, name):
    if isinstance(value, dict):
        return name in value or any(_requests_preparation(item, name) for item in value.values())
    return isinstance(value, list) and any(_requests_preparation(item, name) for item in value)


class HouseholdTrial:
    """Use an operator-annotated RGB-D recipe through the public episode port."""

    def __init__(self, port, recipe):
        self.port = port
        self.recipe = recipe
        self.arm = recipe["arm"]
        self.checks = []
        self.terminal_close = False

    def _call(self, name, **args):
        receipt = self.port.call(name, args)["receipt"]
        self.checks.append(
            {
                "tool": name,
                "request_id": receipt.get("request_id"),
                "status": receipt["status"],
                "reason": receipt.get("reason"),
                "controls": receipt["execution"]["controls"],
                "verification": receipt["verification"],
            }
        )
        return receipt

    @staticmethod
    def _effect(receipt, *predicates):
        checks = {check["predicate"]: check["result"] for check in receipt["verification"]["checks"]}
        if receipt["status"] != "ok" or any(checks.get(predicate) != "met" for predicate in predicates):
            raise QualificationFailure(
                f"Required effect {predicates or 'ok'} missing: {receipt.get('reason') or checks}"
            )

    def _target(self, observation):
        camera = observation["camera"]
        if "pixel" in observation:
            args = {"pixel": observation["pixel"]}
        else:
            options = {key: observation[key] for key in ("prompt", "box") if key in observation}
            segmented = self._call("segment", camera=camera, **options)
            self._effect(segmented)
            detections = segmented["execution"]["evidence"]["detections"]
            if len(detections) != 1:
                raise QualificationFailure("The frozen segmentation recipe must identify one target")
            args = {"mask_id": detections[0]["mask_id"]}
        projected = self._call("project_target", camera=camera, **args)
        self._effect(projected)
        return projected["execution"]["evidence"]["target"]

    def _navigate(self, observation):
        target = self._target(observation)
        return target, self._call("navigate", landmark_ref=target, standoff_m=observation["standoff_m"])

    def _prepare_target(self, step, arm):
        if "torso_delta_m" in step:
            receipt = self._call("torso_move", delta_m=step["torso_delta_m"])
            self._effect(receipt)
            if receipt["execution"]["controls"] <= 0:
                raise QualificationFailure("A recipe torso preparation must execute a native control")
        if "wrist_rotation_rad" in step:
            pose = self.port.observe()["observation"]["robot"][arm]["ee_pose_wxyz"]
            offset = step.get("wrist_offset_m", (0, 0, 0))
            position = [coordinate + delta for coordinate, delta in zip(pose[:3], offset, strict=True)]
            receipt = self._call(
                "ee_move",
                arm=arm,
                position=position,
                rotation=step["wrist_rotation_rad"],
                frame="world",
                mode="absolute",
            )
            self._effect(receipt, "ee_at")

    def _actuate(self, operation):
        step = self.recipe[operation]
        self._prepare_target(step, self.arm)
        args = {"pivot_ref": self._target(step["pivot"])} if "pivot" in step else {}
        receipt = self._call(
            "actuate",
            arm=self.arm,
            fixture_ref=self._target(step),
            operation=operation,
            mechanism=step["mechanism"],
            direction=step["direction"],
            distance_m=step["distance_m"],
            **args,
        )
        checks = {check["predicate"]: check["result"] for check in receipt["verification"]["checks"]}
        delta = receipt["execution"].get("evidence", {}).get("observed_handle_delta_m", [])
        displacement = len(delta) == 3 and all(isfinite(v) for v in delta) and hypot(*delta) > 0.01
        measured_effect = checks.get("fixture_at") == "met" or displacement
        if (
            operation == "close"
            and self.port.finished
            and receipt["execution"]["controls"] > 0
            and checks.get("fixture_at") != "violated"
            and (receipt["status"] != "ok" or not measured_effect)
        ):
            self.terminal_close = True
            return
        self._effect(receipt)
        if checks.get("fixture_at") == "violated" or not measured_effect:
            raise QualificationFailure(f"No measured handle motion or verified fixture state for {operation}")

    def _transfer(self, step, *, missed_grasp=False):
        arm = step.get("arm", self.arm)
        self._prepare_target(step["object"], arm)
        grasp = self._call("grasp", arm=arm, target=self._target(step["object"]))
        if missed_grasp:
            held = any(
                check["predicate"] == "held" and check["result"] == "met" for check in grasp["verification"]["checks"]
            )
            if grasp.get("reason") != "forced_grasp_miss" or grasp["execution"]["controls"] <= 0 or held:
                raise QualificationFailure("The native missed grasp must execute the approach and report an empty hold")
            grasp = self._call("grasp", arm=arm, target=self._target(step["object"]))
        self._effect(grasp, "held")
        _, carried = self._navigate(step["carry"])
        self._effect(carried, "base_near")
        if carried["execution"]["controls"] <= 0:
            raise QualificationFailure("Carry must include actual native motion")
        destination = step["destination"]
        placement = self._call(
            "place_at", arm=arm, destination_ref=self._target(destination), relation=destination["relation"]
        )
        self._effect(placement, "released", "placement")
        if "return" in step:
            self._effect(self._navigate(step["return"])[1], "base_near")

    def run(self, variant):
        if variant == "blocked-route":
            _, blocked = self._navigate(self.recipe["blocked_route"])
            if blocked.get("reason") != "route_blocked" or blocked["execution"]["controls"] != 0:
                raise QualificationFailure("The occupied corridor must be detected before a native control is sent")
            return

        target, approached = self._navigate(self.recipe["approach"])
        self._effect(approached, "base_near")
        if variant == "stale-target":
            rejected = self._call("navigate", landmark_ref=target, standoff_m=self.recipe["approach"]["standoff_m"])
            if (
                approached["execution"]["controls"] <= 0
                or rejected.get("reason") != "stale_or_unknown_target"
                or rejected["execution"]["controls"] != 0
            ):
                raise QualificationFailure("A previously valid target must expire after actual motion")

        self._actuate("open")
        transfers = self.recipe.get("transfers", [self.recipe])
        if not isinstance(transfers, list) or not transfers:
            raise QualificationFailure("A household recipe requires one or more transfers")
        for index, step in enumerate(transfers):
            self._transfer(step, missed_grasp=index == 0 and variant == "missed-grasp")
        if "close_approach" in self.recipe:
            self._effect(self._navigate(self.recipe["close_approach"])[1], "base_near")
        self._actuate("close")


class HouseholdQualification:
    kind = "mobile-household-qualification"

    def __init__(self, recipe, variants):
        self.recipe = recipe
        self.variants = variants
        self.identity = {"kind": self.kind, "recipe_sha256": fingerprint(recipe)}

    def drive(self, episode):
        variant = self.variants[int(episode.bundle.directory.name)]
        session = episode.session
        bindings = ToolBindings(session.specs, profile_digest=session.tool_profile_sha256)
        port = EpisodePort(session, bindings, record_policy_view=True)
        trial = HouseholdTrial(port, self.recipe | self.recipe.get("variants", {}).get(variant, {}))
        error = None
        try:
            trial.run(variant)
        except (KeyError, QualificationFailure) as failure:
            error = str(failure)
        port.finish()
        return {
            "variant": variant,
            "checks": trial.checks,
            "error": error,
            "explicit_finish": port.explicit_finish,
            "terminal_close": trial.terminal_close,
        }


def _case_record(directory, case):
    variant = case["qualification_variant"]
    method_path = directory / "method.json"
    method = {}
    try:
        method = read_json(method_path) if method_path.is_file() else {}
        result = read_json(directory / "result.json")
        annex = read_json(directory / "evaluator-annex.json")
    except (OSError, ValueError) as failure:
        error = method.get("error")
        return {
            "case_id": case["id"],
            "variant": variant,
            "native_score": {},
            "controls": None,
            "checks": [],
            "errors": [error or f"Episode evidence unavailable: {failure}"],
        }
    validation = validate_bundle(directory)
    score = result.get("score") or {}
    errors = []
    if method.get("error"):
        errors.append(method["error"])
    if not validation["valid"] or not validation["complete"] or not method.get("explicit_finish"):
        errors.append("Bundle or explicit finish evidence is incomplete")
    if annex.get("native_score") != score:
        errors.append("Native score is unavailable or inconsistent")
    if variant == "blocked-route" and (score.get("success") is not False or result.get("controls") != 0):
        errors.append("Blocked-route test must leave the reset state unchanged")
    elif variant != "blocked-route" and (score.get("scored") is not True or score.get("success") is not True):
        errors.append("Native task success was not verified")
    if method.get("terminal_close") and (case["task_id"] != "RestockBowls" or score.get("terminated") is not True):
        errors.append("The native terminal outcome does not independently verify the fixture closed")
    if variant == "missed-grasp" and not any(
        fault.get("kind") == "grasp_miss" and fault.get("effect", {}).get("native_miss_injected") is True
        for turn in annex.get("turns", ())
        for fault in turn.get("injected_faults", ())
    ):
        errors.append("Evaluator annex lacks the executed native miss")
    return {
        "case_id": case["id"],
        "variant": variant,
        "native_score": score,
        "controls": result.get("controls"),
        "checks": method.get("checks", []),
        "terminal_close": bool(method.get("terminal_close")),
        "errors": errors,
    }


def qualify(config, recipe, output, case_id, variants=VARIANTS, *, argv=(), audit_startup=False):
    """Record one task across a nominal run and three controlled conditions."""
    if not variants or len(set(variants)) != len(variants) or any(variant not in VARIANTS for variant in variants):
        raise ValueError("Qualification conditions must be unique and supported")
    cases = _qualify_case(config, case_id, variants)
    method = HouseholdQualification(recipe, variants)
    config = {**config, "cases": cases, "recording": config.get("recording", "turns")}
    preparations = [
        tool
        for field, tool in (("torso_delta_m", "torso_move"), ("wrist_rotation_rad", "ee_move"))
        if _requests_preparation(recipe, field)
    ]
    if preparations:
        profile = config["tools"]
        profile = {"profile": profile} if isinstance(profile, str) else dict(profile)
        if unavailable := set(preparations) & set(profile.get("exclude", ())):
            raise ValueError(f"The recipe requires explicitly excluded tools {sorted(unavailable)}")
        profile["include"] = list(dict.fromkeys([*profile.get("include", ()), *preparations]))
        config["tools"] = profile
    startup_error = None
    try:
        _, status = run_campaign(config, cases, output, method=method, qualification=True, argv=argv)
    except (ImportError, OSError, RuntimeError, ValueError) as failure:
        if not audit_startup or isinstance(failure, FileExistsError):
            raise
        output.mkdir(parents=True, exist_ok=True)
        status, startup_error = 1, str(failure)
    protocol = output / "protocol.json"
    observed = read_json(protocol).get("profiles", {}) if protocol.is_file() else {}
    rows = [_case_record(output / "episodes" / f"{index:05d}", case) for index, case in enumerate(cases)]
    witnesses = {row["case_id"]: observed.get(row["case_id"], {}).get("realized_reset_sha256") for row in rows}
    same_reset = all(witnesses.values()) and len(set(witnesses.values())) == 1
    passed = status == 0 and same_reset and not any(row["errors"] for row in rows)
    report = {
        "task": cases[0]["task_id"],
        "env_id": config["simulator"]["env_id"],
        "reset_witnesses": witnesses,
        "same_reset": same_reset,
        "qualified": passed and set(variants) == set(VARIANTS),
        "requested_checks_passed": passed,
        "recipe_sha256": method.identity["recipe_sha256"],
        "cases": rows,
    }
    if startup_error:
        report["startup_error"] = startup_error
    write_new_json(output / "qualification.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    parser.add_argument("--audit-startup", action="store_true", help="Record missing native startup evidence")
    args = parser.parse_args(argv)
    config = load_config(args.config, local=args.local).to_dict()
    report = qualify(
        config,
        read_json(args.recipe),
        args.output.absolute(),
        args.case_id,
        args.variant or VARIANTS,
        argv=sys.argv,
        audit_startup=args.audit_startup,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["requested_checks_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
