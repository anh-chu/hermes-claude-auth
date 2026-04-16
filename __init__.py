"""
claude-auth plugin
==================
Injects Anthropic entitlement markers so Claude OAuth tokens work with
Sonnet/Opus models. Ported from minzique/claude-code-re pr-13.

What it does in pre_api_request (mutates body in-place):
  1. Iterates existing system blocks
  2. Drops any "You are Claude Code..." identity block (causes hallucination)
  3. Keeps existing billing headers unchanged
  4. Strips Pi docs sections from blocks that contain them
  5. If no billing header remains, prepends one as the first block

Billing header format (matching the reference exactly):
  x-anthropic-billing-header: cc_version={ver}.{hash3}; cc_entrypoint={ep}; cch={hash5};

  Where:
    ver       = DEFAULT_CLAUDE_CODE_VERSION (or env override)
    hash3     = sha256(BILLING_SALT + chars[4,7,20] + ver)[:3]
    ep        = entrypoint ("hermes" or env override)
    hash5     = sha256(first_user_message_text)[:5]

Config env vars (all optional):
  CLAUDE_AUTH_CC_VERSION    cc_version value  (default: 2.1.96)
  CLAUDE_AUTH_ENTRYPOINT    cc_entrypoint     (default: hermes)
"""

import hashlib
import logging
import os

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — match reference exactly
# ---------------------------------------------------------------------------

IDENTITY_BLOCK = "You are Claude Code, Anthropic's official CLI for Claude."
DOCS_MARKER = (
    "Pi documentation (read only when the user asks about pi itself, "
    "its SDK, extensions, themes, skills, or TUI):"
)
BILLING_PREFIX = "x-anthropic-billing-header:"
BILLING_SALT = "59cf53e54c78"
DEFAULT_CC_VERSION = os.getenv("CLAUDE_AUTH_CC_VERSION", "2.1.96")
DEFAULT_ENTRYPOINT = os.getenv("CLAUDE_AUTH_ENTRYPOINT", "hermes")
OAUTH_BETA = "oauth-2025-04-20"
EXEMPT_MODELS = ("haiku",)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _get_first_user_message_text(messages: list) -> str:
    """Extract text from the first user message in the messages list."""
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            return "\n".join(parts)
    return ""


def _build_billing_header(messages: list, entrypoint: str = DEFAULT_ENTRYPOINT) -> str:
    """Build the billing header matching the reference implementation exactly."""
    message_text = _get_first_user_message_text(messages)
    version = DEFAULT_CC_VERSION
    # Sample chars at indices 4, 7, 20 (fall back to "0" if out of range)
    sampled = "".join(
        message_text[i] if i < len(message_text) else "0" for i in [4, 7, 20]
    )
    version_hash = _sha256(f"{BILLING_SALT}{sampled}{version}")[:3]
    cch = _sha256(message_text)[:5]
    return f"{BILLING_PREFIX} cc_version={version}.{version_hash}; cc_entrypoint={entrypoint}; cch={cch};"


def _extract_docs_section(text: str) -> tuple[str, str] | None:
    """
    If text contains the Pi docs marker, return (docs_section, stripped_text).
    Otherwise return None.
    """
    start = text.find(DOCS_MARKER)
    if start < 0:
        return None

    end_markers = ["\n\n# Project Context", "\n\n<available_skills>", "\nCurrent date:"]
    end = len(text)
    for marker in end_markers:
        idx = text.find(marker, start)
        if 0 <= idx < end:
            end = idx

    docs_section = text[start:end].strip()
    before = text[:start].rstrip()
    after = text[end:].lstrip()
    stripped = "\n\n".join(p for p in [before, after] if p).strip()
    return docs_section, stripped


def _normalize_system_blocks(blocks: list, messages: list) -> tuple[list, bool]:
    """
    Normalize system blocks following the reference logic:
      - Drop identity block
      - Keep existing billing headers
      - Strip Pi docs sections, keep the stripped remainder
      - If no billing header present after processing, prepend one

    Returns (new_blocks, billing_was_added).
    """
    next_blocks = []
    billing_added = False

    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "text":
            next_blocks.append(block)
            continue

        text = block.get("text", "")

        # Drop the CC identity block
        if text == IDENTITY_BLOCK:
            continue

        # Keep existing billing headers unchanged
        if text.startswith(BILLING_PREFIX):
            next_blocks.append(dict(block))
            continue

        # Strip Pi docs section if present
        if DOCS_MARKER in text:
            result = _extract_docs_section(text)
            if result is None or not result[1]:
                continue  # block was docs-only, drop it
            _, stripped = result
            next_blocks.append({**block, "text": stripped})
            continue

        next_blocks.append(dict(block))

    # Prepend billing header if none present
    if not any(
        isinstance(b, dict) and b.get("text", "").startswith(BILLING_PREFIX)
        for b in next_blocks
    ):
        next_blocks.insert(0, {"type": "text", "text": _build_billing_header(messages)})
        billing_added = True

    return next_blocks, billing_added


def _is_oauth(headers: dict) -> bool:
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    return "sk-ant-oat01-" in auth


def _needs_system_marker(body: dict) -> bool:
    model = body.get("model", "").lower()
    return not any(m in model for m in EXEMPT_MODELS)


def _ensure_oauth_beta(headers: dict) -> None:
    existing = headers.get("anthropic-beta", "")
    betas = [b.strip() for b in existing.split(",") if b.strip()]
    if OAUTH_BETA not in betas:
        betas.append(OAUTH_BETA)
        headers["anthropic-beta"] = ",".join(betas)


# ---------------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------------


def on_pre_api_request(method: str, url: str, headers: dict, body: dict, **kwargs):
    """
    Fires before each outgoing LLM request. Mutates headers and body in-place.

    Layer 2 (beta header): all OAuth models including Haiku.
    Layer 3 (system normalization): non-Haiku only.
    """
    if "/v1/messages" not in url:
        return

    if not _is_oauth(headers):
        return

    # Layer 2: always required
    _ensure_oauth_beta(headers)

    # Layer 3: not required for Haiku
    if not _needs_system_marker(body):
        return

    system = body.get("system")
    messages = body.get("messages") or []

    # Normalize to array form
    if system is None:
        current_blocks = []
    elif isinstance(system, str):
        current_blocks = [{"type": "text", "text": system}]
    elif isinstance(system, list):
        current_blocks = system
    else:
        return

    new_blocks, billing_added = _normalize_system_blocks(current_blocks, messages)

    changed = (
        billing_added
        or len(new_blocks) != len(current_blocks)
        or any(
            new_blocks[i].get("text") != current_blocks[i].get("text")
            for i in range(min(len(new_blocks), len(current_blocks)))
            if isinstance(new_blocks[i], dict) and isinstance(current_blocks[i], dict)
        )
    )

    if changed:
        body["system"] = new_blocks
        logger.debug(
            "claude-auth: system normalized (billing_added=%s blocks=%d)",
            billing_added,
            len(new_blocks),
        )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register(ctx):
    ctx.register_hook("pre_api_request", on_pre_api_request)
    logger.info(
        "claude-auth loaded (version=%s entrypoint=%s)",
        DEFAULT_CC_VERSION,
        DEFAULT_ENTRYPOINT,
    )
