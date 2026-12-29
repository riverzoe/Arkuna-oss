#!/usr/bin/env python3
"""Analyze Arkuna + Pi agent telemetry logs and generate a Markdown report."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR = os.environ.get(
    "ARKUNA_LOG_DIR",
    str(Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))) / "arkuna" / "logs"),
)

CTX_BUCKETS = [
    ("<4K", 0, 4096),
    ("4K-16K", 4096, 16384),
    ("16K-32K", 16384, 32768),
    ("32K-64K", 32768, 65536),
    ("64K+", 65536, 10**9),
]

DAEMON_ALERT_RE = re.compile(
    r"(crashed|segfault|abort|hipError|ROCm\s+(?:error|crash|hang|fault)|GPU\s+hang|hang\s+detected|fatal|OOM|out of memory|\bERR\s+[a-z_]+)",
    re.IGNORECASE,
)


def parse_ts(raw: Any) -> dt.datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def load_events(log_dir: Path, cutoff: dt.datetime | None) -> tuple[list[dict[str, Any]], int]:
    events: list[dict[str, Any]] = []
    bad_lines = 0
    if not log_dir.exists():
        return events, bad_lines

    for path in sorted(log_dir.glob("pi_metrics_*.jsonl")):
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        bad_lines += 1
                        continue
                    ts = parse_ts(rec.get("ts"))
                    if cutoff is not None and ts is not None and ts < cutoff:
                        continue
                    rec["_ts"] = ts
                    events.append(rec)
        except OSError:
            continue
    return events, bad_lines


def scan_daemon_logs(log_dir: Path, max_lines: int = 20) -> tuple[int, list[str]]:
    if not log_dir.exists():
        return 0, []
    total_alerts = 0
    recent: collections.deque[str] = collections.deque(maxlen=max_lines)
    for path in sorted(log_dir.glob("daemon_*.log")):
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if DAEMON_ALERT_RE.search(line):
                        total_alerts += 1
                        recent.append(f"{path.name}: {line.strip()[:220]}")
        except OSError:
            continue
    return total_alerts, list(recent)


def fmt(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}"


def build_report(
    log_dir: Path,
    days: int,
    events: list[dict[str, Any]],
    bad_lines: int,
    daemon_alerts: int,
    daemon_samples: list[str],
    max_anomalies: int,
) -> str:
    now = dt.datetime.now(dt.timezone.utc).astimezone()
    turns = [e for e in events if e.get("event") == "turn"]
    compacts = [e for e in events if e.get("event") == "compact"]
    offloads = [e for e in events if e.get("event") == "offload"]
    disconnects = [e for e in events if e.get("event") == "disconnect"]

    lines: list[str] = []
    period_label = f"Last {days} days" if days > 0 else "All time"
    lines.append(f"# Arkuna + Pi Agent Log Analysis ({period_label})")
    lines.append("")
    lines.append(f"- **Generated**: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    lines.append(f"- **Log directory**: `{log_dir}`")
    if bad_lines:
        lines.append(f"- **Malformed JSONL lines skipped**: {bad_lines}")
    lines.append("")

    if not turns and not compacts and not offloads and not disconnects:
        lines.append("No telemetry events found in the selected period.")
        if daemon_alerts:
            lines.append("")
            lines.append(f"## Daemon Log Alerts ({daemon_alerts} matches)")
            for s in daemon_samples:
                lines.append(f"- `{s}`")
        return "\n".join(lines) + "\n"

    # 1. Overview
    sessions = {t.get("session_id") for t in turns if t.get("session_id")}
    finish_counts = collections.Counter(t.get("finish_reason", "unknown") for t in turns)
    total_prompt = sum(int(t.get("prompt_tokens", 0) or 0) for t in turns)
    total_cached = sum(int(t.get("cached_tokens", 0) or 0) for t in turns)
    total_output = sum(int(t.get("output_tokens", 0) or 0) for t in turns)
    cache_pct = (100.0 * total_cached / total_prompt) if total_prompt > 0 else 0.0

    lines.append("## 1. Overview")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Total turns | {len(turns)} |")
    lines.append(f"| Distinct sessions | {len(sessions)} |")
    lines.append(f"| Total prompt tokens | {total_prompt:,} |")
    lines.append(f"| Total cached tokens | {total_cached:,} ({fmt(cache_pct)}%) |")
    lines.append(f"| Total output tokens | {total_output:,} |")
    lines.append(
        f"| Finish reasons | "
        + ", ".join(f"{k}={v}" for k, v in finish_counts.most_common())
        + " |"
    )
    lines.append(
        f"| Compactions | {len(compacts)} (ok={sum(1 for c in compacts if c.get('ok'))}) |"
    )
    lines.append(f"| Tool offloads | {len(offloads)} |")
    lines.append(f"| Unexpected disconnects | {len(disconnects)} |")
    lines.append(f"| Daemon alert lines | {daemon_alerts} |")
    lines.append("")

    # 2. Performance by model
    by_model: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in turns:
        key = f"{t.get('model') or 'unknown'} ({t.get('arch') or '?'})"
        by_model[key].append(t)

    lines.append("## 2. Throughput & Latency by Model")
    lines.append("")
    lines.append(
        "| Model (Arch) | Turns | Decode tok/s (p10 / p50 / p90) | Prefill tok/s (p50) | Prefill ms (p50 / p95) | Avg Accept | Cache Hit % |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for model_key, mturns in sorted(by_model.items(), key=lambda kv: -len(kv[1])):
        dec = [float(t["decode_tok_s"]) for t in mturns if float(t.get("decode_tok_s") or 0) > 0]
        pf_s = [float(t["prefill_tok_s"]) for t in mturns if float(t.get("prefill_tok_s") or 0) > 0]
        pf_ms = [float(t["prefill_ms"]) for t in mturns if float(t.get("prefill_ms") or 0) > 0]
        acc = [float(t["avg_accept"]) for t in mturns if float(t.get("avg_accept") or 0) > 0]
        mp = sum(int(t.get("prompt_tokens", 0) or 0) for t in mturns)
        mc = sum(int(t.get("cached_tokens", 0) or 0) for t in mturns)
        chit = (100.0 * mc / mp) if mp > 0 else 0.0
        dec_str = (
            f"{fmt(percentile(dec, 10))} / {fmt(percentile(dec, 50))} / {fmt(percentile(dec, 90))}"
            if dec
            else "-"
        )
        pf_s_str = fmt(percentile(pf_s, 50), 0) if pf_s else "-"
        pf_ms_str = (
            f"{fmt(percentile(pf_ms, 50), 0)} / {fmt(percentile(pf_ms, 95), 0)}"
            if pf_ms
            else "-"
        )
        acc_str = fmt(statistics.mean(acc), 2) if acc else "-"
        lines.append(
            f"| {model_key} | {len(mturns)} | {dec_str} | {pf_s_str} | {pf_ms_str} | {acc_str} | {fmt(chit)}% |"
        )
    lines.append("")

    # 3. Context length buckets
    lines.append("## 3. Performance by Context Length")
    lines.append("")
    lines.append(
        "| Context Bucket | Turns | Decode tok/s (p50) | Prefill ms (p50 / max) | Avg Accept | Cache Hit % |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, lo, hi in CTX_BUCKETS:
        bt = [
            t
            for t in turns
            if lo <= int(t.get("prompt_tokens", 0) or 0) < hi and t.get("finish_reason") != "error"
        ]
        if not bt:
            continue
        dec = [float(t["decode_tok_s"]) for t in bt if float(t.get("decode_tok_s") or 0) > 0]
        pf_ms = [float(t["prefill_ms"]) for t in bt if float(t.get("prefill_ms") or 0) > 0]
        acc = [float(t["avg_accept"]) for t in bt if float(t.get("avg_accept") or 0) > 0]
        bp = sum(int(t.get("prompt_tokens", 0) or 0) for t in bt)
        bc = sum(int(t.get("cached_tokens", 0) or 0) for t in bt)
        chit = (100.0 * bc / bp) if bp > 0 else 0.0
        lines.append(
            f"| {label} | {len(bt)} | {fmt(percentile(dec, 50)) if dec else '-'} "
            f"| {fmt(percentile(pf_ms, 50), 0) if pf_ms else '-'} / {fmt(max(pf_ms), 0) if pf_ms else '-'} "
            f"| {fmt(statistics.mean(acc), 2) if acc else '-'} | {fmt(chit)}% |"
        )
    lines.append("")

    # 4. Cache & Speculative Decoding Breakdown
    cache_modes = collections.Counter(t.get("cache_mode", "unknown") for t in turns)
    slot_recoveries = sum(1 for t in turns if t.get("slot_recovery"))
    reconnects = sum(1 for t in turns if int(t.get("reconnect_attempts", 0) or 0) > 0)
    spec_steps = sum(int(t.get("spec_steps", 0) or 0) for t in turns)
    suffix_steps = sum(int(t.get("suffix_steps", 0) or 0) for t in turns)
    graft_steps = sum(int(t.get("graft_steps", 0) or 0) for t in turns)

    lines.append("## 4. Cache Modes & Speculative Decoding")
    lines.append("")
    lines.append(
        "- **Cache modes**: "
        + ", ".join(
            f"`{k}`={v} ({fmt(100.0 * v / len(turns))}%)" for k, v in cache_modes.most_common()
        )
    )
    lines.append(
        f"- **Speculative steps**: spec={spec_steps:,}, suffix={suffix_steps:,}, graft={graft_steps:,}"
    )
    lines.append(
        f"- **Recovery events**: `slot_recovery`={slot_recoveries}, `reconnected`={reconnects}"
    )

    think_vals = [float(t.get("think_tokens") or 0) for t in turns if float(t.get("think_tokens") or 0) > 0]
    think_total = int(sum(think_vals))
    splice_counts = collections.Counter(str(t.get("think_splice") or "none") for t in turns)
    think_stats = (
        f"p50={fmt(percentile(think_vals, 50), 0)} p90={fmt(percentile(think_vals, 90), 0)}"
        if think_vals
        else "-"
    )
    lines.append(
        f"- **Thinking & Splice**: total_think_tokens={think_total:,} ({think_stats}), "
        + "splice=("
        + ", ".join(f"{k}={splice_counts[k]}" for k in ("none", "budget", "stall"))
        + ")"
    )

    anchor_turns = sum(1 for t in turns if t.get("lean_anchor_created"))
    max_strip_turns = max((int(t.get("lean_stripped_turns") or 0) for t in turns), default=0)
    max_strip_chars = max((int(t.get("lean_stripped_chars") or 0) for t in turns), default=0)
    s0_ms = [float(t.get("slot0_save_ms") or 0) for t in turns if float(t.get("slot0_save_ms") or 0) > 0]
    anc_ms = [float(t.get("anchor_save_ms") or 0) for t in turns if float(t.get("anchor_save_ms") or 0) > 0]
    post_ms = [float(t.get("post_save_ms") or 0) for t in turns if "post_save_ms" in t]
    s0_str = f"{fmt(percentile(s0_ms, 50), 0)} / {fmt(max(s0_ms), 0)} ms" if s0_ms else "-"
    anc_str = f"{fmt(percentile(anc_ms, 50), 0)} / {fmt(max(anc_ms), 0)} ms" if anc_ms else "-"
    post_str = f"{fmt(percentile(post_ms, 50), 0)} / {fmt(max(post_ms), 0)} ms" if post_ms else "-"
    lines.append(
        f"- **Lean Compaction & Slot Save Timing**: anchors_created={anchor_turns}, "
        f"max_stripped={max_strip_turns} turns ({max_strip_chars:,} chars), "
        f"slot0_save p50/max={s0_str}, anchor_save p50/max={anc_str}, post_save p50/max={post_str}"
    )
    lines.append("")

    # 5. Tool usage & Anomalies
    tool_counts = collections.Counter()
    anomaly_counts = collections.Counter()
    anomaly_turns: list[dict[str, Any]] = []
    for t in turns:
        for name in t.get("tool_calls") or []:
            tool_counts[str(name)] += 1
        reasons = t.get("anomaly_reasons") or []
        if reasons:
            for r in reasons:
                anomaly_counts[str(r)] += 1
            anomaly_turns.append(t)

    lines.append("## 5. Tool Calls & Anomalies")
    lines.append("")
    if tool_counts:
        top_tools = ", ".join(f"`{k}` ({v})" for k, v in tool_counts.most_common(10))
        lines.append(f"- **Top tool calls**: {top_tools}")
    else:
        lines.append("- **Top tool calls**: none")

    if anomaly_counts:
        lines.append(
            "- **Anomaly breakdown**: "
            + ", ".join(f"`{k}`={v}" for k, v in anomaly_counts.most_common())
        )
        lines.append("")
        lines.append(f"### Recent Anomaly Samples (up to {max_anomalies})")
        lines.append("")
        for t in anomaly_turns[-max_anomalies:]:
            ts = str(t.get("ts", ""))[:19]
            sid = t.get("session_id") or "-"
            reasons = ",".join(t.get("anomaly_reasons") or [])
            dec = fmt(float(t.get("decode_tok_s") or 0))
            pf = fmt(float(t.get("prefill_ms") or 0), 0)
            pt = int(t.get("prompt_tokens") or 0)
            excerpt = str(t.get("anomaly_excerpt") or t.get("error") or "").replace("\n", " ")[:180]
            lines.append(
                f"- `{ts}` [{reasons}] model=`{t.get('model')}` session=`{sid}` "
                f"prompt={pt} prefill={pf}ms decode={dec} tok/s"
                + (f" — `{excerpt}`" if excerpt else "")
            )
    else:
        lines.append("- **Anomalies**: none detected")
    lines.append("")

    # 6. Daemon alerts
    if daemon_alerts:
        lines.append(f"## 6. Daemon Log Alerts ({daemon_alerts} matches)")
        lines.append("")
        for s in daemon_samples:
            lines.append(f"- `{s}`")
        lines.append("")

    # 7. Automated Improvement Suggestions
    findings: list[str] = []
    cold_non_aux = [
        t for t in turns if t.get("cache_mode") == "cold" and not t.get("is_auxiliary")
    ]
    if len(turns) >= 10 and len(cold_non_aux) / len(turns) > 0.15:
        findings.append(
            f"High non-auxiliary `cold` rate ({len(cold_non_aux)}/{len(turns)}, "
            f"{fmt(100.0 * len(cold_non_aux) / len(turns))}%): inspect prefix hash stability or slot0 invalidation."
        )
    if anomaly_counts.get("tool_parse_failed", 0) > 0:
        findings.append(
            f"`tool_parse_failed` occurred {anomaly_counts['tool_parse_failed']} time(s): "
            "inspect `anomaly_excerpt` to harden `parseToolCalls` or tool prompt instructions."
        )
    if anomaly_counts.get("truncated_length", 0) > 0:
        findings.append(
            f"`truncated_length` occurred {anomaly_counts['truncated_length']} time(s): "
            "check `ARKUNA_MAX_TOKENS` or reasoning budget loops."
        )
    if anomaly_counts.get("slow_decode", 0) > 0:
        findings.append(
            f"`slow_decode` occurred {anomaly_counts['slow_decode']} time(s): "
            "check whether it correlates with long context, GPU thermal throttling, or low `avg_accept`."
        )
    if slot_recoveries > 0 or reconnects > 0 or len(disconnects) > 0:
        findings.append(
            f"Stability events detected (`disconnect`={len(disconnects)}, `reconnected`={reconnects}, "
            f"`slot_recovery`={slot_recoveries}): review `daemon_*.log` around those timestamps."
        )
    if compacts and sum(1 for c in compacts if not c.get("ok")) > 0:
        failed_c = sum(1 for c in compacts if not c.get("ok"))
        findings.append(
            f"Prefix-cache compaction failed {failed_c}/{len(compacts)} time(s): check slot1 readiness / summary sanitizer."
        )
    if splice_counts.get("stall", 0) > 0:
        findings.append(
            f"Thinking stall splice triggered {splice_counts['stall']} time(s): inspect repeated reasoning loops or lower reasoning budget."
        )
    if anc_ms and max(anc_ms) >= 3000.0:
        findings.append(
            f"High lean anchor rebuild time (max `anchor_save_ms`={fmt(max(anc_ms), 0)} ms): consider raising `ARKUNA_LEAN_THINK_MIN_CTX_CHARS` or `ARKUNA_LEAN_THINK_MIN_CHARS`."
        )

    lines.append("## 7. Improvement Candidates")
    lines.append("")
    if findings:
        for f in findings:
            lines.append(f"- {f}")
    else:
        lines.append("- No major regressions or anomalies flagged in this window.")
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Arkuna + Pi agent telemetry logs.")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(DEFAULT_LOG_DIR),
        help=f"Telemetry log directory (default: {DEFAULT_LOG_DIR})",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=14,
        help="Lookback window in days; 0 for all time (default: 14)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output Markdown file path (default: stdout)",
    )
    parser.add_argument(
        "--max-anomalies",
        type=int,
        default=15,
        help="Maximum anomaly samples to print (default: 15)",
    )
    args = parser.parse_args()

    cutoff: dt.datetime | None = None
    if args.days > 0:
        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=args.days)

    events, bad_lines = load_events(args.log_dir, cutoff)
    daemon_alerts, daemon_samples = scan_daemon_logs(args.log_dir)
    report = build_report(
        args.log_dir,
        args.days,
        events,
        bad_lines,
        daemon_alerts,
        daemon_samples,
        args.max_anomalies,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"Wrote report to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
