"""
claude-auth plugin
==================
Injects Anthropic entitlement markers so Claude OAuth tokens work with
Sonnet/Opus models. Ported from minzique/claude-code-re pr-13.

What it does:

  pre_llm_call (before the tool loop each turn):
    - Extracts <available_skills>...</available_skills> from the conversation
      history system message (Hermes's large skills index)
    - Rejects it as user-message context so the model still has it

  pre_api_request (before each HTTP request):
    Layer 2 — adds anthropic-beta: oauth-2025-04-20 (all OAuth models)
    Layer 3 — normalizes system blocks (non-Haiku only):
      1. Drop "You are Claude Code..." identity block (Hermes already prepends
         this for OAuth, but identity must be sole text of first block;
         billing header is a better, safer entitlement path)
      2. Strip <available_skills>...</available_skills> from system blocks
         (large, stable index → reinjected via pre_llm_call instead)
      3. Prepend x-anthropic-billing-header as first block if not present

Billing header format (matches pi-claude-oauth-adapter reference exactly):
  x-anthropic-billing-header: cc_version={ver}.{hash3}; cc_entrypoint={ep}; cch={hash5};

Config env vars (all optional):
  CLAUDE_AUTH_CC_VERSION    cc_version base  (default: 2.1.96)
  CLAUDE_AUTH_ENTRYPOINT    cc_entrypoint    (default: hermes)
  CLAUDE_AUTH_REINJECT      skills context inject scope: always|never (default: always)
"""

import hashlib
import logging
import os

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Hermes identity block — prepended by Hermes's own OAuth adapter.
# We drop it and use billing header (Path A) instead:
# - billing header is more lenient (substring match, not exact sole text)
# - billing header avoids Claude Code persona leakage
IDENTITY_BLOCK = "You are Claude Code, Anthropic's official CLI for Claude."

# Hermes skills index — the large <available_skills>...</available_skills>
# block Hermes injects into the system prompt. We strip it from the system
# and reinject via pre_llm_call context so it stays out of the cached prefix.
SKILLS_START = "<available_skills>"
SKILLS_END = "</available_skills>"

BILLING_PREFIX = "x-anthropic-billing-header:"
BILLING_SALT = "59cf53e54c78"
DEFAULT_CC_VERSION = os.getenv("CLAUDE_AUTH_CC_VERSION", "2.1.96")
DEFAULT_ENTRYPOINT = os.getenv("CLAUDE_AUTH_ENTRYPOINT", "hermes")
OAUTH_BETA = "oauth-2025-04-20"
EXEMPT_MODELS = ("haiku",)

# skills reinject scope: "always" | "never"
REINJECT_SCOPE = os.getenv("CLAUDE_AUTH_REINJECT", "always")

CUSTOM_CONTEXT_LABEL = "hermes-skills-context"

# ---------------------------------------------------------------------------
# Billing header helpers (identical to reference implementation)
# ---------------------------------------------------------------------------


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _get_first_user_message_text(messages: list) -> str:
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )
    return ""


def _build_billing_header(messages: list, entrypoint: str = DEFAULT_ENTRYPOINT) -> str:
    message_text = _get_first_user_message_text(messages)
    version = DEFAULT_CC_VERSION
    sampled = "".join(
        message_text[i] if i < len(message_text) else "0" for i in [4, 7, 20]
    )
    version_hash = _sha256(f"{BILLING_SALT}{sampled}{version}")[:3]
    cch = _sha256(message_text)[:5]
    return f"{BILLING_PREFIX} cc_version={version}.{version_hash}; cc_entrypoint={entrypoint}; cch={cch};"


# ---------------------------------------------------------------------------
# Skills section extraction (Hermes equivalent of Pi's docs section)
# ---------------------------------------------------------------------------


def _extract_skills_section(text: str) -> tuple[str, str] | None:
    """
    If text contains <available_skills>...</available_skills>, return
    (skills_section, stripped_text). Otherwise return None.

    skills_section includes the tags; stripped_text has it removed.
    """
    start = text.find(SKILLS_START)
    if start < 0:
        return None

    end = text.find(SKILLS_END, start)
    if end < 0:
        # No closing tag — strip from start to end of string
        skills_section = text[start:].strip()
        before = text[:start].rstrip()
        return skills_section, before.strip()

    end += len(SKILLS_END)
    skills_section = text[start:end].strip()
    before = text[:start].rstrip()
    after = text[end:].lstrip()
    stripped = "\n\n".join(p for p in [before, after] if p).strip()
    return skills_section, stripped


def _extract_skills_from_history(conversation_history: list) -> str | None:
    """
    Find the system message in conversation_history and extract the
    <available_skills>...</available_skills> section from it.
    Returns the skills section text, or None if not found.
    """
    for msg in conversation_history:
        if not isinstance(msg, dict) or msg.get("role") != "system":
            continue
        content = msg.get("content", "")
        text = ""
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "\n".join(
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )
        if SKILLS_START in text:
            result = _extract_skills_section(text)
            return result[0] if result else None
    return None


def _wrap_skills_context(skills_section: str) -> str:
    return f"<hermes-skills-context>\n{skills_section}\n</hermes-skills-context>"


# ---------------------------------------------------------------------------
# System block normalization
# ---------------------------------------------------------------------------


def _normalize_system_blocks(blocks: list, messages: list) -> tuple[list, bool]:
    """
    Normalize system blocks:
      1. Drop CC identity block (Hermes adds it for OAuth; billing header is safer)
      2. Strip <available_skills>...</available_skills> (reinjected via pre_llm_call)
      3. Prepend billing header if none present

    Returns (new_blocks, billing_was_added).
    """
    next_blocks = []
    billing_added = False

    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "text":
            next_blocks.append(block)
            continue

        text = block.get("text", "")

        # Drop CC identity block
        if text == IDENTITY_BLOCK:
            continue

        # Keep existing billing headers unchanged
        if text.startswith(BILLING_PREFIX):
            next_blocks.append(dict(block))
            continue

        # Strip skills section if present
        if SKILLS_START in text:
            result = _extract_skills_section(text)
            if result is None or not result[1]:
                # Block is skills-only — drop it
                continue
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


# ---------------------------------------------------------------------------
# OAuth helpers
# ---------------------------------------------------------------------------


def _is_oauth(headers: dict) -> bool:
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    # Hermes also detects eyJ JWTs as OAuth tokens
    return "sk-ant-oat01-" in auth or (auth.startswith("Bearer eyJ"))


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
# Hooks
# ---------------------------------------------------------------------------


def on_pre_llm_call(
    session_id: str,
    user_message: str,
    conversation_history: list,
    is_first_turn: bool,
    model: str,
    platform: str,
    **kwargs,
) -> dict | None:
    """
    Fires before each LLM turn. Reinjects the skills section (stripped from
    the system prompt in pre_api_request) as user-message context.

    Returns {"context": ...} to inject, or None for no injection.
    """
    if REINJECT_SCOPE == "never":
        return None

    skills_section = _extract_skills_from_history(conversation_history)
    if not skills_section:
        return None

    return {"context": _wrap_skills_context(skills_section)}


def on_pre_api_request(method: str, url: str, headers: dict, body: dict, **kwargs):
    """
    Fires before each outgoing HTTP request. Mutates headers and body in-place.

    Layer 2 (beta header): all OAuth models including Haiku.
    Layer 3 (system normalization): non-Haiku only:
      - remove CC identity block
      - strip <available_skills> section (reinjected via pre_llm_call)
      - prepend billing header
    """
    if "/v1/messages" not in url:
        return

    if not _is_oauth(headers):
        return

    # Layer 2: always required for OAuth
    _ensure_oauth_beta(headers)

    # Layer 3: not required for Haiku
    if not _needs_system_marker(body):
        return

    system = body.get("system")
    messages = body.get("messages") or []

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
    ctx.register_hook("pre_llm_call", on_pre_llm_call)
    ctx.register_hook("pre_api_request", on_pre_api_request)
    logger.info(
        "claude-auth loaded (version=%s entrypoint=%s reinject=%s)",
        DEFAULT_CC_VERSION,
        DEFAULT_ENTRYPOINT,
        REINJECT_SCOPE,
    )
