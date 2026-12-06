"""Tests for the polling loops in action.py."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from action import (
    OperationState,
    generate_comparison_insight,
    wait_for_evaluation_runs,
)


class _TooManyPolls(Exception):
    """Raised by the patched sleep when a polling loop does not stop."""


@pytest.fixture(name="bounded_sleep")
def fixture_bounded_sleep(monkeypatch):
    """Replace time.sleep so a loop that never ends fails instead of hanging."""
    calls = []

    def _sleep(_seconds):
        calls.append(_seconds)
        if len(calls) > 3:
            raise _TooManyPolls()

    monkeypatch.setattr("action.time.sleep", _sleep)
    return calls


@pytest.mark.parametrize("final_status", ["completed", "failed", "canceled"])
def test_wait_for_evaluation_runs_stops_on_terminal_status(bounded_sleep, final_status):
    """A run in any terminal status ends the wait."""
    openai_client = Mock()
    openai_client.evals.runs.retrieve.return_value = SimpleNamespace(
        id="run_1", status=final_status
    )
    runs = {"agent:1": SimpleNamespace(id="run_1", status="in_progress")}

    wait_for_evaluation_runs(openai_client, SimpleNamespace(id="eval_1"), runs)

    assert runs["agent:1"].status == final_status
    assert not bounded_sleep


@pytest.mark.parametrize(
    "final_state",
    [OperationState.SUCCEEDED, OperationState.FAILED, OperationState.CANCELED],
)
def test_generate_comparison_insight_stops_on_terminal_state(
    bounded_sleep, final_state
):
    """An insight in any terminal state ends the wait."""
    project_client = Mock()
    project_client.beta.insights.generate.return_value = SimpleNamespace(
        insight_id="insight_1", state=OperationState.RUNNING
    )
    project_client.beta.insights.get.return_value = SimpleNamespace(
        insight_id="insight_1", state=final_state
    )

    result = generate_comparison_insight(
        project_client,
        SimpleNamespace(id="eval_1"),
        "run_1",
        ["run_2"],
        "agent:1",
        ["agent:2"],
    )

    if final_state == OperationState.SUCCEEDED:
        assert result is not None
    else:
        assert result is None
    assert len(bounded_sleep) == 1
