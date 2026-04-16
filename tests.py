"""Unit tests for claude-auth plugin. Run with: python -m pytest tests.py -v"""

import hashlib
import sys
import types

sys.modules.setdefault("hermes", types.ModuleType("hermes"))

from __init__ import (  # noqa: E402
    BILLING_PREFIX,
    BILLING_SALT,
    DEFAULT_CC_VERSION,
    IDENTITY_BLOCK,
    OAUTH_BETA,
    _build_billing_header,
    _ensure_oauth_beta,
    _extract_skills_section,
    _get_first_user_message_text,
    _is_oauth,
    _needs_system_marker,
    _normalize_system_blocks,
    _sha256,
    on_pre_api_request,
)

# ---------------------------------------------------------------------------
# Fake tokens (assembled at runtime to avoid secret-scanner false positives)
# ---------------------------------------------------------------------------
_pfx_oauth = "-".join(["sk", "ant", "oat01"])
_pfx_api = "-".join(["sk", "ant", "api03"])
FAKE_OAUTH_TOK = f"{_pfx_oauth}-testtokenvalue"
FAKE_API_KEY = f"{_pfx_api}-testtokenvalue"


def _make_request(model="claude-sonnet-4-5", system=None, token=None, messages=None):
    headers = {
        "Authorization": f"Bearer {token or FAKE_OAUTH_TOK}",
        "anthropic-version": "2023-06-01",
    }
    body: dict = {
        "model": model,
        "messages": messages or [{"role": "user", "content": "hello"}],
    }
    if system is not None:
        body["system"] = system
    return headers, body


# ---------------------------------------------------------------------------
# _sha256
# ---------------------------------------------------------------------------


def test_sha256_matches_hashlib():
    val = "test"
    assert _sha256(val) == hashlib.sha256(val.encode()).hexdigest()


# ---------------------------------------------------------------------------
# _get_first_user_message_text
# ---------------------------------------------------------------------------


def test_first_user_text_string_content():
    msgs = [{"role": "user", "content": "hello world"}]
    assert _get_first_user_message_text(msgs) == "hello world"


def test_first_user_text_array_content():
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "text", "text": "there"},
            ],
        }
    ]
    assert _get_first_user_message_text(msgs) == "hi\nthere"


def test_first_user_text_skips_assistant():
    msgs = [
        {"role": "assistant", "content": "nope"},
        {"role": "user", "content": "yes"},
    ]
    assert _get_first_user_message_text(msgs) == "yes"


def test_first_user_text_empty():
    assert _get_first_user_message_text([]) == ""


# ---------------------------------------------------------------------------
# _build_billing_header
# ---------------------------------------------------------------------------


def test_billing_header_format():
    msgs = [{"role": "user", "content": "hello world this is a test"}]
    header = _build_billing_header(msgs)
    assert header.startswith(BILLING_PREFIX)
    assert "cc_version=" in header
    assert "cc_entrypoint=" in header
    assert "cch=" in header


def test_billing_header_version_hash():
    """Verify hash computation matches reference: sha256(SALT + chars[4,7,20] + ver)[:3]."""
    text = "hello world this is test message"
    msgs = [{"role": "user", "content": text}]
    sampled = "".join(text[i] if i < len(text) else "0" for i in [4, 7, 20])
    expected_hash = _sha256(f"{BILLING_SALT}{sampled}{DEFAULT_CC_VERSION}")[:3]
    header = _build_billing_header(msgs)
    assert f"cc_version={DEFAULT_CC_VERSION}.{expected_hash}" in header


def test_billing_header_cch():
    """Verify cch = sha256(message_text)[:5]."""
    text = "hello world this is test message"
    msgs = [{"role": "user", "content": text}]
    expected_cch = _sha256(text)[:5]
    header = _build_billing_header(msgs)
    assert f"cch={expected_cch}" in header


def test_billing_header_empty_message():
    """Empty messages fall back to '0' chars and empty string hash."""
    header = _build_billing_header([])
    assert BILLING_PREFIX in header
    assert "cc_entrypoint=" in header


def test_billing_header_entrypoint():
    msgs = [{"role": "user", "content": "hi"}]
    header = _build_billing_header(msgs, entrypoint="my-app")
    assert "cc_entrypoint=my-app" in header


# ---------------------------------------------------------------------------
# _extract_skills_section
# ---------------------------------------------------------------------------

# Use actual Hermes skills markers in test data (not Pi-specific text)
SKILLS_START = "<available_skills>"
SKILLS_END = "</available_skills>"


def test_extract_docs_no_marker():
    assert _extract_skills_section("Just a regular system prompt.") is None


def test_extract_docs_found():
    text = (
        f"Preamble.\n\n{SKILLS_START}\n- skill-a\n{SKILLS_END}\n\nCurrent date: today"
    )
    result = _extract_skills_section(text)
    assert result is not None
    docs, stripped = result
    assert SKILLS_START in docs
    assert "Preamble." in stripped
    assert SKILLS_START not in stripped


def test_extract_docs_only():
    """Block contains only docs marker — stripped should be empty."""
    result = _extract_skills_section(f"{SKILLS_START}\n- skills only\n{SKILLS_END}")
    assert result is not None
    _, stripped = result
    assert stripped == ""


# ---------------------------------------------------------------------------
# _normalize_system_blocks
# ---------------------------------------------------------------------------


def test_normalize_adds_billing_when_missing():
    blocks = [{"type": "text", "text": "You are helpful."}]
    msgs = [{"role": "user", "content": "hi"}]
    new_blocks, billing_added = _normalize_system_blocks(blocks, msgs)
    assert billing_added is True
    assert new_blocks[0]["text"].startswith(BILLING_PREFIX)


def test_normalize_removes_identity_block():
    blocks = [
        {"type": "text", "text": IDENTITY_BLOCK},
        {"type": "text", "text": "Other instructions."},
    ]
    msgs = [{"role": "user", "content": "hi"}]
    new_blocks, _ = _normalize_system_blocks(blocks, msgs)
    texts = [b["text"] for b in new_blocks if isinstance(b, dict)]
    assert IDENTITY_BLOCK not in texts
    assert any("Other instructions" in t for t in texts)


def test_normalize_keeps_existing_billing():
    existing = f"{BILLING_PREFIX} cc_version=1.0.abc; cc_entrypoint=x; cch=12345;"
    blocks = [{"type": "text", "text": existing}]
    msgs = [{"role": "user", "content": "hi"}]
    new_blocks, billing_added = _normalize_system_blocks(blocks, msgs)
    assert billing_added is False
    assert new_blocks[0]["text"] == existing


def test_normalize_strips_docs_block():
    docs_block = f"Instructions.\n\n{SKILLS_START}\n- skill-a\n- skill-b\n{SKILLS_END}"
    blocks = [{"type": "text", "text": docs_block}]
    msgs = [{"role": "user", "content": "hi"}]
    new_blocks, _ = _normalize_system_blocks(blocks, msgs)
    # billing header prepended, stripped instructions kept
    texts = [b["text"] for b in new_blocks if isinstance(b, dict)]
    assert any(t.startswith(BILLING_PREFIX) for t in texts)
    assert not any(SKILLS_START in t for t in texts)
    assert any("Instructions" in t for t in texts)


def test_normalize_billing_first():
    """Billing header must be first block."""
    blocks = [{"type": "text", "text": "System instructions here."}]
    msgs = [{"role": "user", "content": "hi"}]
    new_blocks, billing_added = _normalize_system_blocks(blocks, msgs)
    assert billing_added
    assert new_blocks[0]["text"].startswith(BILLING_PREFIX)


# ---------------------------------------------------------------------------
# _is_oauth / _needs_system_marker / _ensure_oauth_beta
# ---------------------------------------------------------------------------


def test_is_oauth_detects():
    assert _is_oauth({"Authorization": f"Bearer {FAKE_OAUTH_TOK}"}) is True


def test_is_oauth_rejects_api_key():
    assert _is_oauth({"Authorization": f"Bearer {FAKE_API_KEY}"}) is False


def test_needs_marker_sonnet():
    assert _needs_system_marker({"model": "claude-sonnet-4-5"}) is True


def test_needs_marker_haiku_exempt():
    assert _needs_system_marker({"model": "claude-haiku-3-5"}) is False


def test_ensure_oauth_beta_adds():
    h = {}
    _ensure_oauth_beta(h)
    assert OAUTH_BETA in h["anthropic-beta"]


def test_ensure_oauth_beta_no_duplicate():
    h = {"anthropic-beta": OAUTH_BETA}
    _ensure_oauth_beta(h)
    assert h["anthropic-beta"].count(OAUTH_BETA) == 1


# ---------------------------------------------------------------------------
# on_pre_api_request integration
# ---------------------------------------------------------------------------


def test_integration_sonnet_injects_billing():
    headers, body = _make_request("claude-sonnet-4-5")
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    assert OAUTH_BETA in headers.get("anthropic-beta", "")
    assert isinstance(body.get("system"), list)
    assert body["system"][0]["text"].startswith(BILLING_PREFIX)


def test_integration_identity_block_removed():
    headers, body = _make_request(
        "claude-sonnet-4-5",
        system=[
            {"type": "text", "text": IDENTITY_BLOCK},
            {"type": "text", "text": "Extra instructions."},
        ],
    )
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    texts = [b["text"] for b in body["system"] if isinstance(b, dict)]
    assert IDENTITY_BLOCK not in texts
    assert any(t.startswith(BILLING_PREFIX) for t in texts)
    assert any("Extra instructions" in t for t in texts)


def test_integration_haiku_beta_only():
    headers, body = _make_request("claude-haiku-3-5")
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    assert OAUTH_BETA in headers.get("anthropic-beta", "")
    assert "system" not in body


def test_integration_skips_non_oauth():
    headers, body = _make_request(token=FAKE_API_KEY)
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    assert "anthropic-beta" not in headers
    assert "system" not in body


def test_integration_skips_non_messages_url():
    headers, body = _make_request()
    on_pre_api_request("POST", "https://api.anthropic.com/v1/models", headers, body)
    assert "anthropic-beta" not in headers


def test_integration_existing_system_preserved():
    headers, body = _make_request(system="You are helpful.")
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    # billing prepended, original text kept as second block
    assert body["system"][0]["text"].startswith(BILLING_PREFIX)
    assert body["system"][1]["text"] == "You are helpful."


def test_integration_billing_header_dynamic_from_messages():
    """Billing header cch/hash must reflect actual first user message."""
    msg_text = "What is the capital of France?"
    headers, body = _make_request(messages=[{"role": "user", "content": msg_text}])
    on_pre_api_request("POST", "https://api.anthropic.com/v1/messages", headers, body)
    billing = body["system"][0]["text"]
    expected_cch = _sha256(msg_text)[:5]
    assert f"cch={expected_cch}" in billing
