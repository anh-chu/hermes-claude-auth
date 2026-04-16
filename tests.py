"""Unit tests for claude-auth plugin. Run with: python -m pytest tests.py -v"""

import types
import sys


# Minimal stub so we can import without hermes installed
sys.modules.setdefault("hermes", types.ModuleType("hermes"))

from __init__ import (  # noqa: E402
    BILLING_HEADER_TEXT,
    OAUTH_BETA,
    _already_has_marker,
    _ensure_oauth_beta,
    _inject_billing_header,
    _is_oauth,
    _needs_system_marker,
    on_pre_api_request,
)


# ---------------------------------------------------------------------------
# _is_oauth
# ---------------------------------------------------------------------------


def test_is_oauth_detects_token():
    assert _is_oauth({"Authorization": "Bearer sk-ant-oat01-abc123"}) is True


def test_is_oauth_rejects_api_key():
    assert _is_oauth({"Authorization": "Bearer sk-ant-api03-abc123"}) is False


def test_is_oauth_lowercase_header():
    assert _is_oauth({"authorization": "Bearer sk-ant-oat01-xyz"}) is True


def test_is_oauth_missing_header():
    assert _is_oauth({}) is False


# ---------------------------------------------------------------------------
# _needs_system_marker
# ---------------------------------------------------------------------------


def test_needs_system_marker_sonnet():
    assert _needs_system_marker({"model": "claude-sonnet-4-5"}) is True


def test_needs_system_marker_opus():
    assert _needs_system_marker({"model": "claude-opus-4-20250514"}) is True


def test_needs_system_marker_haiku_exempt():
    assert _needs_system_marker({"model": "claude-haiku-3-5"}) is False


def test_needs_system_marker_no_model():
    assert _needs_system_marker({}) is True


# ---------------------------------------------------------------------------
# _already_has_marker — billing header (substring match)
# ---------------------------------------------------------------------------


def test_marker_string_with_billing():
    assert (
        _already_has_marker(
            "x-anthropic-billing-header: cc_version=2; cc_entrypoint=x;"
        )
        is True
    )


def test_marker_billing_with_extra_content():
    # Billing header is substring-matched — extra content in same block is fine
    assert (
        _already_has_marker(
            "x-anthropic-billing-header: cc_version=2; cc_entrypoint=x;\nExtra instructions here."
        )
        is True
    )


def test_marker_array_first_block_has_billing():
    system = [
        {
            "type": "text",
            "text": "x-anthropic-billing-header: cc_version=2; cc_entrypoint=x;",
        }
    ]
    assert _already_has_marker(system) is True


def test_marker_array_second_block_only_billing():
    # Only first block matters per position rules
    system = [
        {"type": "text", "text": "No marker here"},
        {
            "type": "text",
            "text": "x-anthropic-billing-header: cc_version=2; cc_entrypoint=x;",
        },
    ]
    assert _already_has_marker(system) is False


# ---------------------------------------------------------------------------
# _already_has_marker — identity strings (exact match only)
# ---------------------------------------------------------------------------


def test_marker_exact_identity_cli():
    assert (
        _already_has_marker("You are Claude Code, Anthropic's official CLI for Claude.")
        is True
    )


def test_marker_exact_identity_sdk():
    assert (
        _already_has_marker(
            "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK."
        )
        is True
    )


def test_marker_exact_identity_agent():
    assert (
        _already_has_marker(
            "You are a Claude agent, built on Anthropic's Claude Agent SDK."
        )
        is True
    )


def test_marker_identity_with_extra_content_rejected():
    # Server rejects identity + extra content — we must not treat this as valid
    assert (
        _already_has_marker(
            "You are Claude Code, Anthropic's official CLI for Claude.\nExtra instructions."
        )
        is False
    )


def test_marker_partial_identity_rejected():
    # Partial identity string — not in IDENTITY_STRINGS frozenset
    assert _already_has_marker("You are Claude Code.") is False


def test_marker_none_system():
    assert _already_has_marker(None) is False


def test_marker_empty_array():
    assert _already_has_marker([]) is False


def test_marker_string_no_marker():
    assert _already_has_marker("You are a helpful assistant.") is False


# ---------------------------------------------------------------------------
# _inject_billing_header
# ---------------------------------------------------------------------------


def test_inject_no_system():
    body = {"model": "claude-sonnet-4-5"}
    _inject_billing_header(body)
    assert isinstance(body["system"], list)
    assert body["system"][0]["text"] == BILLING_HEADER_TEXT


def test_inject_string_system():
    body = {"model": "claude-sonnet-4-5", "system": "You are helpful."}
    _inject_billing_header(body)
    assert body["system"][0]["text"] == BILLING_HEADER_TEXT
    assert body["system"][1]["text"] == "You are helpful."


def test_inject_array_system_prepends():
    existing = [{"type": "text", "text": "Existing block"}]
    body = {"model": "claude-sonnet-4-5", "system": existing}
    _inject_billing_header(body)
    assert body["system"][0]["text"] == BILLING_HEADER_TEXT
    assert body["system"][1]["text"] == "Existing block"
    assert len(body["system"]) == 2


def test_inject_does_not_mutate_original_list():
    original = [{"type": "text", "text": "Keep me"}]
    body = {"system": original}
    _inject_billing_header(body)
    assert body["system"] is not original
    assert len(original) == 1  # original unchanged


# ---------------------------------------------------------------------------
# _ensure_oauth_beta
# ---------------------------------------------------------------------------


def test_ensure_oauth_beta_adds_when_absent():
    headers = {}
    _ensure_oauth_beta(headers)
    assert OAUTH_BETA in headers["anthropic-beta"]


def test_ensure_oauth_beta_preserves_existing():
    headers = {"anthropic-beta": "prompt-caching-2024-07-31"}
    _ensure_oauth_beta(headers)
    betas = headers["anthropic-beta"].split(",")
    assert "prompt-caching-2024-07-31" in betas
    assert OAUTH_BETA in betas


def test_ensure_oauth_beta_no_duplicate():
    headers = {"anthropic-beta": OAUTH_BETA}
    _ensure_oauth_beta(headers)
    assert headers["anthropic-beta"].count(OAUTH_BETA) == 1


# ---------------------------------------------------------------------------
# on_pre_api_request — integration
# ---------------------------------------------------------------------------


# Fake tokens assembled at runtime to avoid secret-scanner false positives
_pfx_oauth = "-".join(["sk", "ant", "oat01"])  # sk-ant-oat01
_pfx_api = "-".join(["sk", "ant", "api03"])  # sk-ant-api03
FAKE_OAUTH_TOK = f"{_pfx_oauth}-testtokenvalue"
FAKE_API_KEY = f"{_pfx_api}-testtokenvalue"


def _make_request(model="claude-sonnet-4-5", system=None, token=None):
    headers = {
        "Authorization": f"Bearer {token or FAKE_OAUTH_TOK}",
        "anthropic-version": "2023-06-01",
    }
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    if system is not None:
        body["system"] = system
    return headers, body


def test_integration_sonnet_injects_both():
    headers, body = _make_request("claude-sonnet-4-5")
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    assert OAUTH_BETA in headers.get("anthropic-beta", "")
    assert body["system"][0]["text"] == BILLING_HEADER_TEXT


def test_integration_haiku_injects_beta_only():
    """Haiku: Layer 2 (beta header) injected, Layer 3 (system marker) skipped."""
    headers, body = _make_request("claude-haiku-3-5")
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    assert OAUTH_BETA in headers.get("anthropic-beta", "")
    assert "system" not in body  # no system block injected for Haiku


def test_integration_skips_non_messages_url():
    headers, body = _make_request()
    on_pre_api_request("POST", "https://api.anthropic.com/v1/models", headers, body)
    assert "anthropic-beta" not in headers
    assert "system" not in body


def test_integration_skips_non_oauth_token():
    headers, body = _make_request(token=FAKE_API_KEY)
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    assert "anthropic-beta" not in headers
    assert "system" not in body


def test_integration_skips_if_marker_already_present():
    headers, body = _make_request(
        system=[
            {
                "type": "text",
                "text": "x-anthropic-billing-header: cc_version=1; cc_entrypoint=other;",
            }
        ]
    )
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    # Beta header still added, but billing block not duplicated
    assert OAUTH_BETA in headers.get("anthropic-beta", "")
    assert len(body["system"]) == 1  # no second billing block prepended


def test_integration_existing_system_preserved():
    headers, body = _make_request(system="You are a helpful assistant.")
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    assert body["system"][0]["text"] == BILLING_HEADER_TEXT
    assert body["system"][1]["text"] == "You are a helpful assistant."
