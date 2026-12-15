from contextlib import ExitStack
from hashlib import sha256

import pytest

from alpha_agent.rigo.app.session import open_session
from alpha_agent.rigo.contracts.open_task import (
    MAX_OPEN_INSTRUCTION_LENGTH,
    OPEN_TABLETOP_SCENE,
    OPEN_TABLETOP_SEED,
    OPEN_TABLETOP_TASK,
    is_open_tabletop,
    make_open_case,
    parse_open_case,
)
from alpha_agent.rigo.core.errors import ConfigError
from alpha_agent.rigo.eval.annex import EvaluatorAnnex, summarize_evaluations
from alpha_agent.rigo.eval.catalog import select_cases
from alpha_agent.rigo.eval.protocol import freeze_evaluation
from alpha_agent.rigo.learn.prepare import prepare_data
from alpha_agent.rigo.recording import EpisodeBundle, validate_bundle
from tests.fakes import FakeBackend, make_case


OPEN_CONFIG = {"backend": "alphagym", "simulator": {"task": OPEN_TABLETOP_TASK}}


def test_open_case_preserves_instruction_and_binds_identity():
    instruction = "Move the blue block.\n把方块放在左边。"
    case = make_open_case(f"  {instruction}\n")
    assert case["instruction"] == instruction
    assert case["seed"] == OPEN_TABLETOP_SEED
    assert case["scene_id"] == OPEN_TABLETOP_SCENE
    assert case["instruction_sha256"] == sha256(instruction.encode()).hexdigest()
    assert parse_open_case(case) == case
    assert make_open_case("Move the red block.")["id"] != case["id"]
    assert is_open_tabletop(OPEN_CONFIG)
    assert not is_open_tabletop({"backend": "alphagym", "simulator": {"task": "relay"}})


@pytest.mark.parametrize("instruction", [None, " \n ", 7, "x" * (MAX_OPEN_INSTRUCTION_LENGTH + 1), "\ud800"])
def test_open_case_rejects_invalid_instruction(instruction):
    with pytest.raises(ConfigError, match="[Ii]nstruction"):
        make_open_case(instruction)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "supplied-id"),
        ("seed", float(OPEN_TABLETOP_SEED)),
        ("scene_id", "unknown"),
        ("instruction", "Replace the instruction."),
        ("instruction_sha256", "0" * 64),
        ("faults", []),
    ],
)
def test_saved_open_case_rejects_mutable_reset_or_goal_fields(field, value):
    case = make_open_case("Move the blue block.")
    with pytest.raises(ConfigError):
        parse_open_case({**case, field: value})


def test_open_case_never_enters_benchmark_selection(tmp_path):
    case = make_open_case("Move the blue block.")
    config = {**OPEN_CONFIG, "cases": [case]}
    with pytest.raises(ConfigError, match="unscored"):
        select_cases(config, "open", selected=[case["id"]])
    with pytest.raises(ConfigError, match="unscored"):
        freeze_evaluation(tmp_path, config, [case], partition="open", client="python", policy_identity={})
    assert not (tmp_path / "evaluation-plan.json").exists()


def test_open_session_does_not_apply_fault_wrapper():
    case = make_open_case("Move the blue block.")
    backend = FakeBackend(scores={0: {"scored": False}})
    with ExitStack() as stack:
        session = open_session(stack, backend, OPEN_CONFIG, case)
        with pytest.raises(ValueError, match="cannot accept faults"):
            session.inject_fault({"kind": "tool_timeout"})
        with pytest.raises(ConfigError, match="Fault schedules"):
            open_session(stack, backend, {**OPEN_CONFIG, "fault_matrix": True}, case)
    assert backend.last_case == case
    assert backend.reset_count == 1


def test_open_outcomes_are_excluded_from_benchmark_totals_and_training(tmp_path):
    case = make_open_case("Move the blue block.")
    score = {"success": False, "terminated": False, "truncated": False, "scored": False}
    annex = EvaluatorAnnex(case).result(score)
    benchmark = EvaluatorAnnex(make_case()).result({"success": True})
    assert summarize_evaluations([annex, benchmark])["native_success"] == {"count": 1, "rate": 1.0}
    assert summarize_evaluations([annex])["native_success"] == {"count": 0, "rate": None}

    directory = tmp_path / "episode"
    bundle = EpisodeBundle(directory, case, driver="manual", mode="supervised", recording="turns")
    bundle.emit("session.started")
    bundle.emit("session.finished")
    bundle.finalize(
        {"case_id": case["id"], "status": "completed", "history": [], "score": score, "evaluator_annex": annex}
    )
    assert validate_bundle(directory)["valid"]
    prepared = prepare_data(
        [directory],
        tmp_path / "prepare",
        train_cases=[make_case(split="train")],
        replay_bundle=lambda *_: pytest.fail("An open episode cannot enter replay admission"),
    )
    assert prepared["counts"]["admitted"] == 0
    assert prepared["counts"]["by_rejection"] == {"unscored_open_task": 1}
