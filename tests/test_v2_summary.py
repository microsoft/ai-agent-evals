"""Regression tests for the Foundry classic (V2) agent summary."""

from types import SimpleNamespace

import pandas as pd
import pytest

from tasks.AIAgentEvaluation.V2.analysis import (
    EvaluationResult,
    EvaluationResultView,
    summarize,
)


@pytest.mark.parametrize("base_url", [None, ""], ids=["missing", "empty"])
def test_single_agent_without_base_url(base_url):
    agent = SimpleNamespace(id="agent1", name="Baseline")
    result = EvaluationResult(agent.name, pd.DataFrame({"inputs.id": [1]}))

    summary = summarize(
        {agent.id: result},
        {agent.id: agent},
        agent.id,
        [],
        base_url,
        EvaluationResultView.DEFAULT,
    )

    assert "| Baseline | agent1 |  |" in summary.splitlines()


@pytest.mark.parametrize("base_url", [None, "https://example.org/agents/"])
def test_agent_links_are_independent_of_result_links(base_url):
    baseline = SimpleNamespace(id="agent1", name="Baseline")
    variant = SimpleNamespace(id="agent2", name="Variant")
    agents = {variant.id: variant, baseline.id: baseline}
    data = pd.DataFrame({"inputs.id": [1]})
    results = {
        baseline.id: EvaluationResult(baseline.name, data, "https://example.org/run"),
        variant.id: EvaluationResult(variant.name, data),
    }

    summary = summarize(
        results, agents, baseline.id, [], base_url, EvaluationResultView.DEFAULT
    )

    baseline_id = "agent1"
    variant_id = "agent2"
    if base_url:
        baseline_id = '[agent1](https://example.org/agents/agent1 "")'
        variant_id = '[agent2](https://example.org/agents/agent2 "")'
    assert (
        f'| Baseline | {baseline_id} | [Click here](https://example.org/run "") |\n'
        f"| Variant | {variant_id} |  |"
    ) in summary
