"""Live evaluation runner for qq-chat-bot ProactiveJudge + smart_context_filter.

Reads declarative test scenarios from ``tests/judge_eval_cases.json``, executes them
against the live Judge LLM (default: ``opencode/deepseek-v4.1-flash``), and writes:
- ``docs/judge_eval_results.json`` (structured machine-readable results for regression diffs)
- ``docs/judge_eval_report.md`` (human-readable Markdown report)

Usage:
    python tests/eval_judge_scenarios.py \
        [--cases tests/judge_eval_cases.json] \
        [--output-md docs/judge_eval_report.md] \
        [--output-json docs/judge_eval_results.json]
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
import time
import types
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent


def _load_pkg():
    pkg = "qq_chat_bot_eval"
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [str(ROOT)]
        sys.modules[pkg] = m
    for mod_name in ("group_window", "proactive_judge"):
        full = f"{pkg}.{mod_name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, ROOT / f"{mod_name}.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
    return sys.modules[f"{pkg}.group_window"], sys.modules[f"{pkg}.proactive_judge"]


gw_mod, pj_mod = _load_pkg()
GroupWindowStore = gw_mod.GroupWindowStore
ProactiveConfig = pj_mod.ProactiveConfig
ProactiveJudge = pj_mod.ProactiveJudge
heat_to_threshold = pj_mod.heat_to_threshold


@dataclass
class MsgSpec:
    role: str
    sender_id: str
    sender_name: str
    content: str
    offset_s: int
    delivered: bool = False


@dataclass
class Scenario:
    id: str
    title: str
    category: str
    expect_reply_at_50: Optional[bool]
    expect_relevant_seqs: Optional[list[int]] = None
    messages: list[MsgSpec] = field(default_factory=list)
    note: str = ""


def load_scenarios(cases_path: Path) -> list[Scenario]:
    raw = json.loads(cases_path.read_text(encoding="utf-8-sig"))
    out: list[Scenario] = []
    for item in raw.get("cases", []):
        msgs = [
            MsgSpec(
                role=str(m.get("role", "user")),
                sender_id=str(m.get("sender_id", "")),
                sender_name=str(m.get("sender_name", "")),
                content=str(m.get("content", "")),
                offset_s=int(m.get("offset_s", 0)),
                delivered=bool(m.get("delivered", False)),
            )
            for m in item.get("messages", [])
        ]
        out.append(
            Scenario(
                id=str(item["id"]),
                title=str(item["title"]),
                category=str(item.get("category", "")),
                expect_reply_at_50=item.get("expect_reply_at_50"),
                expect_relevant_seqs=item.get("expect_relevant_seqs"),
                messages=msgs,
                note=str(item.get("note", "")),
            )
        )
    return out


async def run_eval(cases_path: Path, output_md: Path, output_json: Path) -> None:
    scenarios = load_scenarios(cases_path)
    cfg = ProactiveConfig.from_dict({
        "enabled": True,
        "heat": 50,
        "smart_context_filter": True,
        "cooldown_seconds": 0,
        "max_proactive_per_minute": 100,
        "judge_model": {
            "base_url": "https://opencode.ai/zen/go/v1",
            "model": "deepseek-v4.1-flash",
            "api_key_env": "OPENCODE_API_KEY",
            "timeout": 20,
            "extra_headers": {"x-opencode-session": "hermes-qq-judge-eval"},
        },
    })
    judge = ProactiveJudge(cfg)
    now = time.time()

    results: list[dict[str, Any]] = []
    pass_count = 0
    checked_count = 0

    for sc in scenarios:
        store = GroupWindowStore(max_messages=20, ttl_seconds=1800)
        gid = f"eval_{sc.id}"
        last_msg_id = ""
        for i, m in enumerate(sc.messages, start=1):
            mid = f"{sc.id}_m{i}"
            entry = store.record_message(
                gid,
                m.sender_id,
                m.content,
                msg_id=mid,
                role=m.role,
                ts=now - m.offset_s,
                sender_name=m.sender_name,
            )
            if m.delivered and entry is not None:
                store.mark_delivered(gid, up_to_seq=entry.seq)
            last_msg_id = mid

        delivered, undelivered = store.get_judge_view(gid, now=now)
        t0 = time.monotonic()
        dec = await judge.evaluate(gid, delivered, undelivered, now=now)
        latency_ms = int((time.monotonic() - t0) * 1000)

        picked = store.consume_for_main(
            gid, exclude_msg_id=last_msg_id, selected_seqs=dec.relevant_seqs, now=now
        )
        picked_seqs = [e.seq for e in picked]

        reply_ok: Optional[bool] = None
        if sc.expect_reply_at_50 is not None:
            reply_ok = (dec.should_reply == sc.expect_reply_at_50)

        filter_ok: Optional[bool] = None
        if sc.expect_relevant_seqs is not None:
            filter_ok = (picked_seqs == sc.expect_relevant_seqs)

        overall_ok: Optional[bool] = None
        if reply_ok is not None or filter_ok is not None:
            checked_count += 1
            overall_ok = (reply_ok is not False) and (filter_ok is not False)
            if overall_ok:
                pass_count += 1

        rec = {
            "id": sc.id,
            "title": sc.title,
            "category": sc.category,
            "expect_reply_at_50": sc.expect_reply_at_50,
            "expect_relevant_seqs": sc.expect_relevant_seqs,
            "score": dec.score,
            "intent": dec.intent,
            "reply_at_30": dec.score >= heat_to_threshold(30),
            "reply_at_50": dec.should_reply,
            "reply_at_70": dec.score >= heat_to_threshold(70),
            "raw_relevant_seqs": dec.relevant_seqs,
            "picked_seqs": picked_seqs,
            "reason": dec.reason,
            "latency_ms": latency_ms,
            "passed": overall_ok,
        }
        results.append({"scenario": sc, "record": rec})
        status_tag = "PASS" if overall_ok is True else ("OBS" if overall_ok is None else "FAIL")
        print(
            f"[{status_tag}] {sc.id} {sc.title}: score={dec.score} intent={dec.intent} reply@50={dec.should_reply} "
            f"picked={picked_seqs} ({latency_ms}ms) reason={dec.reason}"
        )

    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Write structured JSON results
    output_json.parent.mkdir(parents=True, exist_ok=True)
    json_payload = {
        "evaluated_at": ts_str,
        "judge_model": f"opencode/{cfg.judge_model.model}",
        "cases_file": str(cases_path.name),
        "summary": {
            "total": len(scenarios),
            "checked": checked_count,
            "passed": pass_count,
            "observational": len(scenarios) - checked_count,
        },
        "results": [r["record"] for r in results],
    }
    output_json.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Write Markdown report
    lines = [
        "# `qq-chat-bot` Judge 模型多场景评测报告",
        "",
        f"- **评测时间**：`{ts_str}`",
        f"- **用例文件**：`tests/{cases_path.name}`（共 {len(scenarios)} 个场景）",
        f"- **结构化结果**：`docs/{output_json.name}`",
        f"- **Judge 模型**：`opencode/{cfg.judge_model.model}`（`max_tokens=512`，原则式社交直觉提示词）",
        f"- **评测结果**：明确预期用例 **{pass_count}/{checked_count}** 通过（另含 {len(scenarios) - checked_count} 个边界观察场景）",
        "- **热值阈值对照**：`heat=30 → 阈值70`｜`heat=50 → 阈值50`｜`heat=70 → 阈值30`",
        "",
        "## 一、汇总结果表",
        "",
        "| ID | 类别 | 场景 | 得分 | 意图 | heat=30 | heat=50 | heat=70 | 智能筛选 picked | 耗时 | 判定 | Judge 理由 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in results:
        rec = item["record"]
        h30 = "✅" if rec["reply_at_30"] else "—"
        h50 = "✅" if rec["reply_at_50"] else "—"
        h70 = "✅" if rec["reply_at_70"] else "—"
        verdict = "✅ PASS" if rec["passed"] is True else ("🔍 观察" if rec["passed"] is None else "❌ FAIL")
        lines.append(
            f"| {rec['id']} | {rec['category']} | {rec['title']} | **{rec['score']}** | `{rec['intent']}` | {h30} | {h50} | {h70} | "
            f"`{rec['picked_seqs']}` | {rec['latency_ms']}ms | {verdict} | {rec['reason']} |"
        )

    lines.extend(["", "## 二、各场景输入上下文与详细输出", ""])
    for item in results:
        sc = item["scenario"]
        rec = item["record"]
        lines.append(f"### {sc.id} · {sc.title}（{sc.category}）")
        if sc.note:
            lines.append(f"- **说明**：{sc.note}")
        lines.append("- **输入消息**：")
        for idx, m in enumerate(sc.messages, start=1):
            tag = "已读前文" if m.delivered else f"未读 #{idx}"
            lines.append(f"  - `[{tag}]` **{m.sender_name}**：{m.content}")
        lines.append(
            f"- **Judge 输出**：`score={rec['score']}`，`reply@50={rec['reply_at_50']}`，"
            f"`raw_relevant_seqs={rec['raw_relevant_seqs']}`，`picked_for_main={rec['picked_seqs']}`，`reason={rec['reason']}`"
        )
        lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {output_json} and {output_md} ({pass_count}/{checked_count} passed)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=str(ROOT / "tests" / "judge_eval_cases.json"))
    parser.add_argument("--output-md", default=str(ROOT / "docs" / "judge_eval_report.md"))
    parser.add_argument("--output-json", default=str(ROOT / "docs" / "judge_eval_results.json"))
    args = parser.parse_args()
    asyncio.run(run_eval(Path(args.cases), Path(args.output_md), Path(args.output_json)))


if __name__ == "__main__":
    main()
