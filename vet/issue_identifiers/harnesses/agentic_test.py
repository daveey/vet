"""A successful worker must not mask an incomplete parallel review."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vet.imbue_core.agents.agent_api.errors import AgentProcessError
from vet.imbue_core.async_monkey_patches_test import expect_exact_logged_errors
from vet.imbue_core.data_types import IssueCode
from vet.imbue_tools.types.vet_config import VetConfig
from vet.issue_identifiers.harnesses.agentic import _AgenticIssueIdentifier


@pytest.mark.parametrize("failing_code", [IssueCode.LOGIC_ERROR, IssueCode.ASYNC_CORRECTNESS])
def test_parallel_partial_failure_is_not_clean(tmp_path, failing_code):
    guides = tuple(SimpleNamespace(issue_code=code) for code in (IssueCode.LOGIC_ERROR, IssueCode.ASYNC_CORRECTNESS))
    identifier = _AgenticIssueIdentifier(guides)
    config = VetConfig(enable_parallel_agentic_issue_identification=True)

    def worker(code, prompt, options):
        if code == failing_code:
            raise AgentProcessError("incomplete worker")
        return code, '{"issues": []}', []

    with patch.object(_AgenticIssueIdentifier, "_get_prompt_for_issue_type", return_value="review"):
        with patch("vet.issue_identifiers.harnesses.agentic._generate_issues_worker", worker):
            with expect_exact_logged_errors(["Error processing issue type"]):
                with pytest.raises(AgentProcessError, match="incomplete worker"):
                    list(identifier.identify_issues(SimpleNamespace(), SimpleNamespace(repo_path=tmp_path), config))
