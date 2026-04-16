# ⚠️⚠️⚠️ THIS IS NOT WORKING!!! POC based on Hermes plugins, but turns out their documentation was not correct and plugins/hooks cannot modify the system prompts fully. Please check out this working monkeypatch instead: [kristianvast/hermes-claude-auth](https://github.com/kristianvast/hermes-claude-auth)

# hermes-claude-auth

A [Hermes](https://hermes-agent.nousresearch.com/) plugin that injects Anthropic entitlement markers into outgoing API requests, enabling Claude OAuth tokens (`sk-ant-oat01-*`) to work with Sonnet/Opus models.

Based on reverse-engineering research by [minzique/claude-code-re](https://github.com/minzique/claude-code-re).

## Background

Anthropic enforces three auth layers when using OAuth tokens:

| Layer | Requirement |
|-------|-------------|
| 1 | `Authorization: Bearer <oauth-token>` |
| 2 | `anthropic-beta: oauth-2025-04-20` HTTP header |
| 3 | First system block must contain a billing header or exact identity string |

Without Layer 2 and 3, Sonnet/Opus calls return `{"error": {"type": "invalid_request_error", "message": "Error"}}`. Haiku is exempt.

This plugin handles Layer 2 and 3 automatically via the `pre_api_request` hook.

## How it works

Uses the **billing header** approach (Path A from the research — recommended over identity string impersonation):

```
x-anthropic-billing-header: cc_version=2.1.81; cc_entrypoint=hermes;
```

This is injected as the **first** system block (position is critical — second block onwards is rejected). The `anthropic-beta: oauth-2025-04-20` flag is appended to the existing beta header.

Only fires when:
- URL contains `/v1/messages`
- `Authorization` header contains `sk-ant-oat01-` (OAuth token)
- Model is not Haiku
- No entitlement marker already present

## Install

```bash
cp -r . ~/.hermes/plugins/claude-auth
```

Or clone directly:

```bash
git clone https://github.com/anh-chu/hermes-claude-auth ~/.hermes/plugins/claude-auth
```

## Configuration

| Env var | Default | Description |
|---------|---------|-------------|
| `ANTHROPIC_OAUTH_TOKEN` | — | Your Claude OAuth token |
| `CLAUDE_AUTH_CC_VERSION` | `2.1.81` | `cc_version` value in billing header |
| `CLAUDE_AUTH_ENTRYPOINT` | `hermes` | `cc_entrypoint` value — identifies your app |

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install pytest
.venv/bin/python -m pytest tests.py -v
```
