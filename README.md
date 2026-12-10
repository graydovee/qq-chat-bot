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
   - Runtime slash commands: `/qq-proactive [on|off|status] [group_id]`, `/qq-heat <0-100> [group_id]`, `/qq-window [status|clear] [group_id]`.
4. **Anti-Duplication Sliding Window**:
   - Configurable `max_messages` and `ttl_seconds` with monotonic `seq` + high-water mark `last_delivered_seq`.
   - Messages already delivered to the main model are **never** repeated in subsequent turns.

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
      group_window:
        enabled: true
        max_messages: 20
        ttl_seconds: 1800
        persist: true
      proactive:
        enabled: false
        heat: 30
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
