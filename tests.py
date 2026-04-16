"""Unit tests for claude-auth plugin. Run with: python -m pytest tests.py -v"""


# Minimal stub so we can import without hermes installed
import types
import sys

sys.modules.setdefault("hermes", types.ModuleType("hermes"))

from __init__ import (
    _is_oauth,
    _needs_entitlement,
    _already_has_marker,
    _inject_billing_header,
    _ensure_oauth_beta,
    BILLING_HEADER_TEXT,
    OAUTH_BETA,
)


# ---------------------------------------------------------------------------
# _is_oauth
# ---------------------------------------------------------------------------


def test_is_oauth_detects_token():
    h = {"Authorization": "Bearer sk-ant-oat01-abc123"}
    assert _is_oauth(h) is True


def test_is_oauth_rejects_api_key():
    h = {"Authorization": "Bearer sk-ant-api03-abc123"}
    assert _is_oauth(h) is False


def test_is_oauth_lowercase_header():
    h = {"authorization": "Bearer sk-ant-oat01-xyz"}
    assert _is_oauth(h) is True


def test_is_oauth_missing_header():
    assert _is_oauth({}) is False


# ---------------------------------------------------------------------------
# _needs_entitlement
# ---------------------------------------------------------------------------


def test_needs_entitlement_sonnet():
    assert _needs_entitlement({"model": "claude-sonnet-4-5"}) is True


def test_needs_entitlement_opus():
    assert _needs_entitlement({"model": "claude-opus-4-20250514"}) is True


def test_needs_entitlement_haiku_exempt():
    assert _needs_entitlement({"model": "claude-haiku-3-5"}) is False


def test_needs_entitlement_no_model():
    assert _needs_entitlement({}) is True


# ---------------------------------------------------------------------------
# _already_has_marker
# ---------------------------------------------------------------------------


def test_marker_none_system():
    assert _already_has_marker(None) is False


def test_marker_string_with_billing():
    assert _already_has_marker("x-anthropic-billing-header: cc_version=2;") is True


def test_marker_string_identity_prefix():
    assert (
        _already_has_marker("You are Claude Code, Anthropic's official CLI for Claude.")
        is True
    )


def test_marker_string_agent_prefix():
    assert (
        _already_has_marker(
            "You are a Claude agent, built on Anthropic's Claude Agent SDK."
        )
        is True
    )


def test_marker_string_no_marker():
    assert _already_has_marker("You are a helpful assistant.") is False


def test_marker_array_first_block_has_billing():
    system = [
        {
            "type": "text",
            "text": "x-anthropic-billing-header: cc_version=2; cc_entrypoint=x;",
        }
    ]
    assert _already_has_marker(system) is True


def test_marker_array_second_block_only():
    system = [
        {"type": "text", "text": "No marker here"},
        {
            "type": "text",
            "text": "x-anthropic-billing-header: cc_version=2; cc_entrypoint=x;",
        },
    ]
    # Only first block matters per position rules
    assert _already_has_marker(system) is False


def test_marker_empty_array():
    assert _already_has_marker([]) is False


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
    # body["system"] is a new list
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
