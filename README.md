# qq-chat-bot

Enhanced QQ Bot platform plugin for **Hermes Agent** built on Tencent's official QQ Bot API v2 (drop-in replacement for the official `qqbot` plugin, keeping platform name `qqbot`).

## Features
1. **Proactive Group Messaging**:
   - Sends proactive group messages without `msg_id` (`POST /v2/groups/{group_openid}/messages`).
   - Built-in `ReplyLimiter`: passive replies automatically fall back to proactive sending when `msg_id` expires (>60 min) or reaches QQ's passive reply cap.
   - Exposes agent tools: `qq_send_group_message`, `qq_get_group_window`, `qq_list_groups`.
2. **Lightweight Auxiliary Judge Model**:
   - Listens to full group stream `GROUP_MESSAGE_CREATE` and uses a fast model (default `opencode/deepseek-v4.1-flash`) to decide whether the current group context warrants a proactive reply; only hands off to Hermes's main model when warranted.
3. **Adjustable Heat (`0–100`) & On/Off Switch**:
   - Global and per-group `enabled` switch and `heat` (`0` = off, `30` = restrained, `50` = balanced, `80` = lively, `100` = maximally active).
   - Default `cooldown_seconds: 0` so natural back-and-forth group conversations with the bot flow without artificial blocking; protected by short burst debounce (`2s`), in-flight lock, and per-minute safety cap.
   - Runtime slash commands (default to current group when inside a QQ group; pass `<group_id>` or `--global` for specific/global scope):
     - `/qq-proactive [on|off|status] [group_id|--global]`
     - `/qq-heat <0-100> [group_id|--global]`
     - `/qq-window [status|clear|filter on|off] [group_id|--global]`
     - `/qq-alias [list | <@member|openid_or_last6> <nickname> | del <key>]`
     - `/qq-perm [status|members|mode <sandbox|strict-sandbox|none|host>|grant|revoke]`
4. **Anti-Duplication Sliding Window + Smart Context Filter + Speaker Attribution**:
   - Configurable `max_messages` and `ttl_seconds` with monotonic `seq` + per-seq `delivered_seqs` set tracking.
   - `smart_context_filter` (default `true`): the Judge LLM selects only unread messages directly relevant to the conversation being replied to (for both proactive and `@`-mention turns). Unselected messages stay unread so a later related turn can still pick them up, while already-delivered messages are **never** repeated.
   - Auto-extracts `member_nickname`/`username` from QQ group events, formats every speaker as `<nick>[<openid[-6:]>]`, and resolves inline `<@OPENID>` mentions so Judge, main model, and memory backends accurately track who is talking to whom.
5. **Group Docker Sandbox + RBAC (`/qq-perm`)**:
   - `super_admins` configured statically in `config.yaml`; only super admins may change group permission modes or grant/revoke admins via `/qq-perm`.
   - Default `sandbox` mode: super admins & granted admins run natively on host; ordinary group members have `terminal` transparently rewritten into an isolated `qq-sandbox` Docker container (internet enabled, `--cap-drop=ALL`, no host secrets/FS) and file tools jailed to `/tmp/qq-sandbox` (plus read-only skills), with `subagent_start` inheritance.
6. **Humanized Group Delivery (`chat` vs `task` intent routing)**:
   - Judge classifies each group turn as `chat` (casual conversation) or `task` (data lookup / technical help). On `@`-mention turns without unread prior context, intent classification runs in parallel with the main LLM for zero added latency.
   - Only `@`-mention + `task` quotes the source message (`message_reference`); casual `@` replies and proactive replies send cleanly without quoting.
   - Casual `chat` replies gently split into 1–3 short bubbles with natural 0.6–1.6s typing cadence (structured replies with code blocks, lists, URLs, or >260 chars are never split).

## Example `config.yaml`
```yaml
plugins:
  enabled:
    - qq-chat-bot

platforms:
  qqbot:
    extra:
      dm_policy: allowlist
      allow_from: ["<owner_openid>"]
      group_policy: allowlist
      group_allow_from: ["<group_openid>"]
      markdown_support: false
      super_admins:
        - "<owner_openid>"
      member_aliases:
        "<owner_openid>": "Owner"
      group_window:
        enabled: true
        max_messages: 20
        ttl_seconds: 1800
        persist: true
      proactive:
        enabled: false
        heat: 30
        smart_context_filter: true
        bot_names: ["小诗"]
        debounce_seconds: 2.0
        cooldown_seconds: 0
        max_proactive_per_minute: 6
        passive_reply_limit: 5
        judge_model:
          base_url: "https://opencode.ai/zen/go/v1"
          api_key_env: "OPENCODE_API_KEY"
          model: "deepseek-v4.1-flash"
          timeout: 15
```
