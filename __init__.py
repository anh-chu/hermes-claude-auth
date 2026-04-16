"""
claude-auth plugin
==================
Injects Anthropic entitlement markers into outgoing API requests so that
Claude OAuth tokens (sk-ant-oat01-*) work with Sonnet/Opus models.

Source: minzique/claude-code-re reverse-engineering research.

Auth layers required by Anthropic:
  Layer 1  Authorization: Bearer <oauth-token>
  Layer 2  anthropic-beta: oauth-2025-04-20  (HTTP header — ALL models)
  Layer 3  First system block — non-Haiku models only. One of:
    Path A (recommended): billing header text
        x-anthropic-billing-header: cc_version=<ver>; cc_entrypoint=<name>;
    Path B (identity prefix — must be EXACT, SOLE text of the first block):
        "You are Claude Code, Anthropic's official CLI for Claude."
        "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK."
        "You are a Claude agent, built on Anthropic's Claude Agent SDK."

Notes from research:
  - Haiku: needs Layer 2 only. Layer 3 (system marker) not required.
  - Billing header is extracted server-side before tokenization — costs 0 tokens.
    The model never sees it; it has zero behavioral impact.
  - Billing header is matched as substring (lenient); identity strings require
    exact match as the complete sole text of the first block.
  - Path B identity prefix causes tool hallucination (Sonnet) or persona
    activation (Opus). Path A (billing header) keeps Claude vanilla — recommended.

Config env vars (all optional):
  CLAUDE_AUTH_CC_VERSION    cc_version value (default: 2.1.81)
  CLAUDE_AUTH_ENTRYPOINT    cc_entrypoint value (default: hermes)
"""

import logging
import os

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CC_VERSION = os.getenv("CLAUDE_AUTH_CC_VERSION", "2.1.81")
CC_ENTRYPOINT = os.getenv("CLAUDE_AUTH_ENTRYPOINT", "hermes")
OAUTH_BETA = "oauth-2025-04-20"

# Exact identity strings accepted by Anthropic server (Path B).
# Must be the COMPLETE and SOLE text of the first system block — no trailing
# newlines, no extra content. Anything extra causes server rejection.
IDENTITY_STRINGS = frozenset(
    {
        "You are Claude Code, Anthropic's official CLI for Claude.",
        "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.",
        "You are a Claude agent, built on Anthropic's Claude Agent SDK.",
    }
)

# Haiku does not require Layer 3 (system marker). All other models do.
EXEMPT_MODELS = ("haiku",)

BILLING_HEADER_TEXT = f"x-anthropic-billing-header: cc_version={CC_VERSION}; cc_entrypoint={CC_ENTRYPOINT};"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_oauth(headers: dict) -> bool:
    """True when request carries a Claude OAuth Bearer token."""
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    return "sk-ant-oat01-" in auth


def _needs_system_marker(body: dict) -> bool:
    """True when model requires Layer 3 (system marker). Haiku is exempt."""
    model = body.get("model", "").lower()
    return not any(m in model for m in EXEMPT_MODELS)


def _already_has_marker(system) -> bool:
    """
    True when the first system block already contains a valid entitlement marker.

    Billing header: substring match (server is lenient — billing text can coexist
    with other content in the same block).

    Identity strings: exact match only. The server requires the identity string to
    be the complete and sole text of the first block. Trailing newlines or any
    extra content causes server rejection, so we only treat them as valid markers
    when they match exactly.
    """
    if system is None:
        return False

    def _block_has_marker(text: str) -> bool:
        # Billing header: substring match
        if "x-anthropic-billing-header:" in text:
            return True
        # Identity strings: exact match only
        return text.strip() in IDENTITY_STRINGS

    if isinstance(system, str):
        return _block_has_marker(system)

    if isinstance(system, list) and system:
        first = system[0]
        text = first.get("text", "") if isinstance(first, dict) else str(first)
        return _block_has_marker(text)

    return False


def _inject_billing_header(body: dict) -> None:
    """
    Mutate body["system"] in-place: prepend billing header as first system block.

    Position rule: billing block MUST be the first element in the array.
    String system prompts are converted to array form to allow safe prepending.
    """
    billing_block = {"type": "text", "text": BILLING_HEADER_TEXT}
    system = body.get("system")

    if system is None:
        body["system"] = [billing_block]
    elif isinstance(system, str):
        body["system"] = [billing_block, {"type": "text", "text": system}]
    elif isinstance(system, list):
        body["system"] = [billing_block] + system

    logger.debug(
        "claude-auth: injected billing header (version=%s entrypoint=%s)",
        CC_VERSION,
        CC_ENTRYPOINT,
    )


def _ensure_oauth_beta(headers: dict) -> None:
    """Mutate headers in-place: append OAuth beta flag to anthropic-beta."""
    existing = headers.get("anthropic-beta", "")
    betas = [b.strip() for b in existing.split(",") if b.strip()]
    if OAUTH_BETA not in betas:
        betas.append(OAUTH_BETA)
        headers["anthropic-beta"] = ",".join(betas)
        logger.debug("claude-auth: added %s to anthropic-beta", OAUTH_BETA)


# ---------------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------------


def on_pre_api_request(method: str, url: str, headers: dict, body: dict, **kwargs):
    """
    pre_api_request hook — fires before each outgoing LLM HTTP request.

    Mutates headers and body in-place.

    Layer 2 (oauth beta header): all models, always when OAuth token detected.
    Layer 3 (system marker):     non-Haiku only, skipped if marker already present.
    """
    if "/v1/messages" not in url:
        return

    if not _is_oauth(headers):
        return

    # Layer 2: always required for OAuth, all models including Haiku
    _ensure_oauth_beta(headers)

    # Layer 3: system marker — Haiku exempt
    if not _needs_system_marker(body):
        return

    if _already_has_marker(body.get("system")):
        logger.debug("claude-auth: system marker already present, skipping")
        return

    _inject_billing_header(body)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register(ctx):
    ctx.register_hook("pre_api_request", on_pre_api_request)
    logger.info(
        "claude-auth loaded (version=%s entrypoint=%s)",
        CC_VERSION,
        CC_ENTRYPOINT,
    )
