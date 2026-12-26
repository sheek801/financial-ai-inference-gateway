"""P0-05: nothing reachable from the HTTP API can turn a protection off."""

import subprocess
import sys

from gateway.contracts.http import ChatRequest


def test_starting_the_api_never_loads_eval_code():
    code = "import sys, gateway.api.app; print([m for m in sys.modules if m.split('.')[0] == 'evals'])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert result.stdout.strip() == "[]"


def test_a_request_can_only_carry_a_message_or_a_confirmation():
    assert set(ChatRequest.model_fields) == {"message", "session_id", "idempotency_key", "confirm_action_id"}
