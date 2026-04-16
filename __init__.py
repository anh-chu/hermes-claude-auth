"""
claude-auth plugin
==================
Injects Anthropic entitlement markers into outgoing API requests so that
Claude OAuth tokens (sk-ant-oat01-*) work with Sonnet/Opus models.

Source: minzique/claude-code-re reverse-engineering research.

Auth layers required by Anthropic:
  Layer 1  Authorization: Bearer <oauth-token>
  Layer 2  anthropic-beta: oauth-2025-04-20  (HTTP header — must be present)
  Layer 3  First system block — one of:
    Path A (recommended): billing header text
        x-anthropic-billing-header: cc_version=<ver>; cc_entrypoint=<name>;
    Path B (identity prefix, must be sole text of first block):
        "You are Claude Code, Anthropic's official CLI for Claude."
        "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK."
        "You are a Claude agent, built on Anthropic's Claude Agent SDK."

This plugin uses Path A (billing header) — lets you set your own entrypoint name
without impersonating Claude Code. Also injects the required OAuth beta header.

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

# Haiku does not require entitlement markers
EXEMPT_MODELS = ("haiku",)

BILLING_HEADER_TEXT = f"x-anthropic-billing-header: cc_version={CC_VERSION}; cc_entrypoint={CC_ENTRYPOINT};"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_oauth(headers: dict) -> bool:
    """True when request carries a Claude OAuth Bearer token."""
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    return "sk-ant-oat01-" in auth


def _needs_entitlement(body: dict) -> bool:
    """True when the requested model requires entitlement (non-Haiku)."""
    model = body.get("model", "").lower()
    return not any(m in model for m in EXEMPT_MODELS)


def _already_has_marker(system) -> bool:
    """True when a valid entitlement marker exists in the first system block."""
    if system is None:
        return False

    def _block_has_marker(text: str) -> bool:
        return (
            "x-anthropic-billing-header:" in text
            or text.strip().startswith("You are Claude")
            or text.strip().startswith("You are a Claude agent")
        )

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

    Position rule from research: the billing block MUST be the first element.
    String system prompts are converted to array form to allow prepending.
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

    Mutates headers and body in-place to add entitlement markers when:
      - URL is an Anthropic /v1/messages endpoint
      - Request carries an OAuth token
      - Model is not Haiku (Haiku skips Layer 2/3 checks)
      - No marker already present
    """
    if "/v1/messages" not in url:
        return

    if not _is_oauth(headers):
        return

    if not _needs_entitlement(body):
        return

    if _already_has_marker(body.get("system")):
        logger.debug("claude-auth: marker already present, skipping")
        return

    _ensure_oauth_beta(headers)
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
