import net from "node:net";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { StringDecoder } from "node:string_decoder";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  createAssistantMessageEventStream,
  getCurrentSystemPrompt,
  getCurrentTools,
  type AssistantMessage,
  type Model,
  type SimpleStreamOptions,
  type Tool,
  type ToolCall,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import { ArkunaHfTokenizer, resolveTokenizerJsonPath, type IncrementalTokenStream } from "./hf-tokenizer.js";
import {
  buildMuseCompactionPrompt,
  buildMuseToolGraftRules,
  isMuseGlimmerArch,
  MuseStreamParser,
  parseMuseAtemToolCalls,
  renderMuseAssistantPrompt,
  renderMusePrefixText,
  renderMuseTurnBlocks,
} from "./muse-glimmer-format.js";

const DEFAULT_SOCKET_PATH = process.env.ARKUNA_SOCKET || "/tmp/arkuna_direct.sock";
const MUSE_MODEL_ID = "Muse-Glimmer-1.5-30B-ROCmFP4";
const DEFAULT_MODEL_ID = process.env.ARKUNA_MODEL_ID || MUSE_MODEL_ID;
const DEFAULT_OFFLOAD_DIR =
  process.env.ARKUNA_OFFLOAD_DIR || path.join(os.tmpdir(), `arkuna_offload_${process.pid}`);
const DEFAULT_OFFLOAD_CHARS = Number.parseInt(process.env.ARKUNA_OFFLOAD_CHARS || "24000", 10);
const DEFAULT_BASH_OFFLOAD_CHARS = Number.parseInt(
  process.env.ARKUNA_BASH_OFFLOAD_CHARS || process.env.ARKUNA_OFFLOAD_CHARS || "14000",
  10,
);
const DEFAULT_LOG_DIR =
  process.env.ARKUNA_TELEMETRY === "0" || process.env.ARKUNA_LOG_DIR === "off"
    ? ""
    : process.env.ARKUNA_LOG_DIR ||
      path.join(process.env.XDG_STATE_HOME || path.join(os.homedir(), ".local", "state"), "arkuna", "logs");
const SLOW_DECODE_THRESHOLD = Number.parseFloat(process.env.ARKUNA_SLOW_DECODE_THRESHOLD || "20");
const SLOW_PREFILL_MS = Number.parseFloat(process.env.ARKUNA_SLOW_PREFILL_MS || "15000");
const ANOMALY_EXCERPT_MAX_CHARS = 2000;
const THINK_CLOSE_RE = /<\/\s*think(?:ing)?\s*>/i;
const TOOL_CALL_OPEN = "<tool_call>";

const DEFAULT_LEAN_THINK_ENABLED =
  process.env.ARKUNA_LEAN_THINK !== "0" &&
  process.env.ARKUNA_LEAN_THINK !== "off" &&
  process.env.ARKUNA_LEAN_THINK !== "false";
const DEFAULT_LEAN_THINK_KEEP = Math.max(
  0,
  Number.parseInt(process.env.ARKUNA_LEAN_THINK_KEEP || "4", 10) || 0,
);
const DEFAULT_LEAN_THINK_STEP = Math.max(
  1,
  Number.parseInt(process.env.ARKUNA_LEAN_THINK_STEP || "4", 10) || 1,
);
const DEFAULT_LEAN_THINK_MIN_CHARS = Math.max(
  0,
  Number.parseInt(process.env.ARKUNA_LEAN_THINK_MIN_CHARS || "4096", 10) || 0,
);
const DEFAULT_LEAN_THINK_MIN_CTX_CHARS = Math.max(
  0,
  Number.parseInt(process.env.ARKUNA_LEAN_THINK_MIN_CTX_CHARS || "96000", 10) || 0,
);

export interface LeanCompactionConfig {
  enabled?: boolean;
  keepRecent?: number;
  windowStep?: number;
  minChars?: number;
  minContextChars?: number;
}

export function estimateMessagesChars(msgs: any[]): number {
  let total = 0;
  for (const msg of msgs) {
    if (!msg || typeof msg !== "object") continue;
    const c = msg.content;
    if (typeof c === "string") {
      total += c.length;
    } else if (Array.isArray(c)) {
      for (const blk of c) {
        if (!blk || typeof blk !== "object") continue;
        if (typeof blk.text === "string") total += blk.text.length;
        if (typeof blk.thinking === "string") total += blk.thinking.length;
        if (blk.type === "toolCall" && blk.arguments !== undefined) {
          try {
            total += JSON.stringify(blk.arguments).length;
          } catch {}
        }
      }
    }
  }
  return total;
}

export interface LeanCompactionResult {
  effectiveMsgs: any[];
  anchorMsgCount: number;
  strippedTurns: number;
  strippedChars: number;
}

export function stripMessageThinking(msg: any): { msg: any; strippedChars: number } {
  if (msg?.role !== "assistant" || !Array.isArray(msg.content)) {
    return { msg, strippedChars: 0 };
  }
  let hasThinking = false;
  let strippedChars = 0;
  for (const blk of msg.content) {
    if (blk && typeof blk === "object" && blk.type === "thinking") {
      hasThinking = true;
      strippedChars += String(blk.thinking ?? "").length;
    }
  }
  if (!hasThinking) {
    return { msg, strippedChars: 0 };
  }
  const kept = msg.content.filter((blk: any) => !(blk && typeof blk === "object" && blk.type === "thinking"));
  if (kept.length === 0) {
    kept.push({ type: "text", text: "" });
  }
  return { msg: { ...msg, content: kept }, strippedChars };
}

export function applyLeanDeliberationCompaction(
  nonSysMsgs: any[],
  cfg?: LeanCompactionConfig,
): LeanCompactionResult {
  const envEnabled =
    process.env.ARKUNA_LEAN_THINK !== undefined
      ? process.env.ARKUNA_LEAN_THINK !== "0" &&
        process.env.ARKUNA_LEAN_THINK !== "off" &&
        process.env.ARKUNA_LEAN_THINK !== "false"
      : DEFAULT_LEAN_THINK_ENABLED;
  const enabled = cfg?.enabled ?? envEnabled;
  const keepRecent = Math.max(
    0,
    cfg?.keepRecent ??
      (process.env.ARKUNA_LEAN_THINK_KEEP !== undefined
        ? Number.parseInt(process.env.ARKUNA_LEAN_THINK_KEEP, 10) || 0
        : DEFAULT_LEAN_THINK_KEEP),
  );
  const windowStep = Math.max(
    1,
    cfg?.windowStep ??
      (process.env.ARKUNA_LEAN_THINK_STEP !== undefined
        ? Number.parseInt(process.env.ARKUNA_LEAN_THINK_STEP, 10) || 1
        : DEFAULT_LEAN_THINK_STEP),
  );
  const minChars = Math.max(
    0,
    cfg?.minChars ??
      (process.env.ARKUNA_LEAN_THINK_MIN_CHARS !== undefined
        ? Number.parseInt(process.env.ARKUNA_LEAN_THINK_MIN_CHARS, 10) || 0
        : DEFAULT_LEAN_THINK_MIN_CHARS),
  );
  const minContextChars = Math.max(
    0,
    cfg?.minContextChars !== undefined
      ? cfg.minContextChars
      : process.env.ARKUNA_LEAN_THINK_MIN_CTX_CHARS !== undefined
        ? Number.parseInt(process.env.ARKUNA_LEAN_THINK_MIN_CTX_CHARS, 10) || 0
        : cfg === undefined
          ? DEFAULT_LEAN_THINK_MIN_CTX_CHARS
          : 0,
  );

  const empty: LeanCompactionResult = {
    effectiveMsgs: nonSysMsgs,
    anchorMsgCount: 0,
    strippedTurns: 0,
    strippedChars: 0,
  };
  if (!enabled) return empty;
  if (minContextChars > 0 && estimateMessagesChars(nonSysMsgs) < minContextChars) {
    return empty;
  }

  const assistantIndices: number[] = [];
  for (let i = 0; i < nonSysMsgs.length; i++) {
    if (nonSysMsgs[i]?.role === "assistant") assistantIndices.push(i);
  }
  if (assistantIndices.length <= keepRecent) return empty;

  const stepped = Math.floor((assistantIndices.length - keepRecent) / windowStep) * windowStep;
  if (stepped <= 0) return empty;

  let candIdx = stepped - 1;
  while (
    candIdx >= 0 &&
    (assistantIndices[candIdx] + 1 >= nonSysMsgs.length ||
      nonSysMsgs[assistantIndices[candIdx] + 1]?.role === "assistant")
  ) {
    candIdx--;
  }
  if (candIdx < 0) return empty;

  const anchorMsgCount = assistantIndices[candIdx] + 1;
  const out = nonSysMsgs.slice();
  let strippedTurns = 0;
  let strippedChars = 0;
  for (let i = 0; i < anchorMsgCount; i++) {
    const res = stripMessageThinking(out[i]);
    if (res.strippedChars > 0) {
      out[i] = res.msg;
      strippedTurns++;
      strippedChars += res.strippedChars;
    }
  }
  if (strippedChars < minChars) return empty;
  return { effectiveMsgs: out, anchorMsgCount, strippedTurns, strippedChars };
}

export function encodeSlotChunkToAssistantEnd(
  tok: ArkunaTokenizerLike,
  msgs: any[],
  fromIdx: number,
  toIdx: number,
  fromSlot0: boolean,
  modelArch = "muse_glimmer",
): number[] {
  const blocks = renderTurnBlocks(msgs.slice(0, toIdx), fromIdx, modelArch);
  let txt = "";
  for (let i = 0; i < blocks.length; i++) txt += blocks[i].text;
  if (!isMuseGlimmerArch(modelArch)) {
    if (!fromSlot0) txt = "\n" + txt;
    txt = txt.replace(/\n$/, "");
  }
  return tok.encode(txt, true);
}

export interface ArkunaServerInfo {
  modelArch: string;
  modelName: string;
  vocabSize: number;
  maxSeqLen: number;
  maxStateSlots: number;
  supportsMtp: boolean;
  hasDrafter: boolean;
  hybridSuffix: boolean;
  tpSize: number;
  slot0Pos: number;
  slot1Pos: number;
  supportsSlotTags?: boolean;
}

export interface ArkunaTokenizerLike {
  encode(text: string, parseSpecial?: boolean): number[];
  tokenBytes(id: number): Buffer;
  createIncrementalStream?(parseSpecial?: boolean): IncrementalTokenStream;
}

export interface PrefillProgress {
  done: number;
  total: number;
  elapsedMs: number;
  pct: number;
  tokPerSec: number;
}

export function parsePrefillProgressLine(line: string): PrefillProgress | null {
  if (!line.startsWith("PP ")) return null;
  const parts = line.trim().split(/\s+/);
  if (parts.length < 4) return null;
  const done = Number.parseInt(parts[1], 10);
  const total = Number.parseInt(parts[2], 10);
  const elapsedMs = Number.parseFloat(parts[3]);
  if (!Number.isFinite(done) || !Number.isFinite(total) || total <= 0 || !Number.isFinite(elapsedMs)) {
    return null;
  }
  const pct = Math.min(100, Math.max(0, Math.round((done / total) * 100)));
  const tokPerSec = elapsedMs > 0 ? (done / elapsedMs) * 1000 : 0;
  return { done, total, elapsedMs, pct, tokPerSec };
}

export function formatPrefillStatus(pp: PrefillProgress, phase: "slot0" | "prefill" = "prefill"): string {
  const label = phase === "slot0" ? "Arkuna caching system prompt" : "Arkuna prefilling";
  const rate = pp.tokPerSec > 0 ? ` (${Math.round(pp.tokPerSec)} tok/s)` : "";
  return `${label}: ${pp.done}/${pp.total} tok (${pp.pct}%)${rate}`;
}

export function parseInfoLine(line: string): ArkunaServerInfo | null {
  if (!line.startsWith("INFO ")) return null;
  const info: ArkunaServerInfo = {
    modelArch: "muse_glimmer",
    modelName: DEFAULT_MODEL_ID,
    vocabSize: 0,
    maxSeqLen: 131072,
    maxStateSlots: 2,
    supportsMtp: false,
    hasDrafter: false,
    hybridSuffix: true,
    tpSize: 1,
    slot0Pos: 0,
    slot1Pos: 0,
  };
  const kvRe = /(\w+)=(?:"([^"]*)"|(\S+))/g;
  for (const m of line.slice(5).matchAll(kvRe)) {
    const key = m[1];
    const val = m[2] ?? m[3] ?? "";
    switch (key) {
      case "model_arch":
        info.modelArch = val;
        break;
      case "model_name":
        info.modelName = val;
        break;
      case "vocab_size":
        info.vocabSize = Number.parseInt(val, 10) || 0;
        break;
      case "max_seq_len":
        info.maxSeqLen = Number.parseInt(val, 10) || 131072;
        break;
      case "max_state_slots":
        info.maxStateSlots = Number.parseInt(val, 10) || 2;
        break;
      case "supports_mtp":
        info.supportsMtp = val === "1" || val === "true";
        break;
      case "has_drafter":
        info.hasDrafter = val === "1" || val === "true";
        break;
      case "hybrid_suffix":
        info.hybridSuffix = val === "1" || val === "true";
        break;
      case "tp":
        info.tpSize = Math.max(1, Number.parseInt(val, 10) || 1);
        break;
      case "slot0_pos":
        info.slot0Pos = Number.parseInt(val, 10) || 0;
        break;
      case "slot1_pos":
        info.slot1Pos = Number.parseInt(val, 10) || 0;
        break;
      case "slot_tags":
        info.supportsSlotTags = val === "1" || val === "true";
        break;
    }
  }
  return info;
}

function hashPrefixKey(pk: string): string {
  return crypto.createHash("sha256").update(pk).digest("hex").slice(0, 32);
}

function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return "[" + value.map(canonicalJson).join(",") + "]";
  }
  const keys = Object.keys(value as Record<string, unknown>).sort();
  return (
    "{" +
    keys
      .map((k) => `${JSON.stringify(k)}:${canonicalJson((value as Record<string, unknown>)[k])}`)
      .join(",") +
    "}"
  );
}

/**
 * Computes a deterministic SHA-256 fingerprint over a message slice so slot 1
 * continuation is ONLY reused when the exact conversation prefix matches
 * (preventing stale KV corruption after /tree branch switches, /fork, or edits).
 */
export function hashMessages(msgs: any[]): string {
  const h = crypto.createHash("sha256");
  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    h.update(String(m?.role ?? ""));
    h.update("\0");
    if (typeof m?.content === "string") {
      h.update(m.content);
    } else if (Array.isArray(m?.content)) {
      for (const blk of m.content) {
        if (!blk || typeof blk !== "object") continue;
        h.update(String(blk.type ?? ""));
        h.update("\x1f");
        if (blk.type === "text") h.update(String(blk.text ?? ""));
        else if (blk.type === "thinking") h.update(String(blk.thinking ?? ""));
        else if (blk.type === "toolCall") {
          h.update(String(blk.name ?? ""));
          h.update("\x1f");
          h.update(canonicalJson(blk.arguments ?? {}));
        }
        h.update("\x1e");
      }
    }
    h.update("\n");
  }
  return h.digest("hex");
}

function findFirstTokenizerPath(candidates: Array<string | undefined>): string {
  for (const cand of candidates) {
    if (!cand) continue;
    try {
      return resolveTokenizerJsonPath(cand);
    } catch {
      // try next candidate
    }
  }
  return candidates.find((c): c is string => Boolean(c)) || path.resolve(process.cwd(), "models/tokenizer");
}

const ARKUNA_EXT_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function resolveTokenizerDirForArch(modelArch?: string): string {
  const cwd = process.cwd();
  const envModels = process.env.ARKUNA_MODEL_DIR || "";
  if (isMuseGlimmerArch(modelArch)) {
    return findFirstTokenizerPath([
      process.env.ARKUNA_MUSE_TOKENIZER_DIR,
      envModels ? path.resolve(envModels, "Muse-Glimmer-1.5-30B") : undefined,
      path.resolve(cwd, "models/muse-glimmer-tokenizer"),
      path.resolve(cwd, "models/Muse-Glimmer-1.5-30B"),
      path.resolve(cwd, "../models/Muse-Glimmer-1.5-30B"),
      path.resolve(ARKUNA_EXT_ROOT, "models/muse-glimmer-tokenizer"),
      path.resolve(ARKUNA_EXT_ROOT, "models/Muse-Glimmer-1.5-30B"),
      path.resolve(ARKUNA_EXT_ROOT, "../models/Muse-Glimmer-1.5-30B"),
      process.env.ARKUNA_TOKENIZER_DIR,
    ]);
  }
  return findFirstTokenizerPath([
    process.env.ARKUNA_MUSE_TOKENIZER_DIR,
    process.env.ARKUNA_TOKENIZER_DIR,
    envModels ? path.resolve(envModels, "Muse-Glimmer-1.5-30B") : undefined,
    path.resolve(cwd, "models/muse-glimmer-tokenizer"),
    path.resolve(cwd, "models/Muse-Glimmer-1.5-30B"),
    path.resolve(cwd, "../models/Muse-Glimmer-1.5-30B"),
    path.resolve(ARKUNA_EXT_ROOT, "models/muse-glimmer-tokenizer"),
    path.resolve(ARKUNA_EXT_ROOT, "models/Muse-Glimmer-1.5-30B"),
    path.resolve(ARKUNA_EXT_ROOT, "../models/Muse-Glimmer-1.5-30B"),
    path.resolve(cwd, "models/tokenizer"),
    path.resolve(ARKUNA_EXT_ROOT, "models/tokenizer"),
  ]);
}

const cachedTokenizers = new Map<string, ArkunaHfTokenizer>();
export function getTokenizerForArch(modelArch?: string): ArkunaHfTokenizer {
  const dir = resolveTokenizerDirForArch(modelArch);
  let tok = cachedTokenizers.get(dir);
  if (!tok) {
    tok = new ArkunaHfTokenizer(dir);
    cachedTokenizers.set(dir, tok);
  }
  return tok;
}

export interface OffloadResult {
  offloaded: boolean;
  text: string;
  filePath?: string;
  originalChars: number;
  originalLines: number;
}

/**
 * Reversible Offloading (ROCm Context Architecture §3.1):
 * Offloads oversized bash/read tool outputs to a host temp file outside the repo
 * and keeps a compact head + pointer + tail preview in the prompt context so
 * error summaries remain visible while preventing 32K compaction thrashing.
 */
export function offloadToolResultText(
  text: string,
  opts: {
    toolName: string;
    toolCallId: string;
    offloadDir?: string;
    maxChars?: number;
    headChars?: number;
    tailChars?: number;
  },
): OffloadResult {
  const maxChars = opts.maxChars ?? DEFAULT_OFFLOAD_CHARS;
  const originalChars = text.length;
  const originalLines = text ? text.split("\n").length : 0;
  if (maxChars <= 0 || originalChars <= maxChars) {
    return { offloaded: false, text, originalChars, originalLines };
  }

  const headChars = opts.headChars ?? Math.min(1400, Math.floor(maxChars * 0.35));
  const tailChars = opts.tailChars ?? Math.min(1800, Math.floor(maxChars * 0.45));
  const dir = opts.offloadDir ?? DEFAULT_OFFLOAD_DIR;
  fs.mkdirSync(dir, { recursive: true });
  const safeId = `${opts.toolName}_${opts.toolCallId}`.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 80);
  const filePath = path.join(dir, `${safeId}.txt`);
  fs.writeFileSync(filePath, text, "utf-8");

  const omittedChars = originalChars - headChars - tailChars;
  const head = text.slice(0, headChars).trimEnd();
  const tail = text.slice(originalChars - tailChars).trimStart();
  const compact =
    `${head}\n\n` +
    `... [REVERSIBLE OFFLOAD: omitted ${omittedChars} chars of ${originalChars} chars / ${originalLines} lines. ` +
    `Full output saved at ${filePath}. Use read(path="${filePath}", offset=..., limit=...) to inspect specific lines] ...\n\n` +
    `${tail}`;

  return { offloaded: true, text: compact, filePath, originalChars, originalLines };
}

export function renderToolsOpenAI(tools: Tool[]): unknown[] {
  return tools.map((t) => ({
    type: "function",
    function: {
      name: t.name,
      description: t.description ?? "",
      parameters: t.parameters ?? { type: "object", properties: {} },
    },
  }));
}

export function renderPrefixText(
  systemPrompt: string,
  tools: Tool[],
  thinking: string,
  modelArch = "muse_glimmer",
): string {
  void modelArch;
  return renderMusePrefixText(systemPrompt, tools, thinking);
}

let loggedImageOmitNotice = false;

function extractTextContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const out: string[] = [];
  let omittedImages = 0;
  for (const item of content) {
    if (!item || typeof item !== "object") continue;
    const t = (item as any).type;
    if (t === "text") {
      out.push(String((item as any).text ?? ""));
    } else if (t === "image" || t === "image_url" || t === "input_image") {
      omittedImages++;
      out.push("[Image omitted: Arkuna is a text-only inference engine]");
    }
  }
  if (omittedImages > 0 && !loggedImageOmitNotice) {
    loggedImageOmitNotice = true;
    process.stderr.write(
      "[arkuna-direct] Warning: image content block(s) omitted because Arkuna is text-only (no built-in ViT).\n",
    );
  }
  return out.join("\n");
}

function serializeToolCallXml(tc: ToolCall): string {
  const lines = [`<tool_call>\n<function=${tc.name}>\n`];
  const args = tc.arguments ?? {};
  for (const [k, v] of Object.entries(args)) {
    const valStr = typeof v === "string" ? v : JSON.stringify(v);
    lines.push(`<parameter=${k}>\n${valStr}\n</parameter>\n`);
  }
  lines.push("</function>\n</tool_call>");
  return lines.join("");
}

export interface RenderedTurnBlock {
  endMsgIdx: number;
  text: string;
}

export function renderAssistantPrompt(
  thinking: string,
  modelArch = "muse_glimmer",
  forceMuseSelfPrefill = false,
): string {
  void modelArch;
  return renderMuseAssistantPrompt(thinking, forceMuseSelfPrefill);
}

/**
 * Renders messages into atomic turn blocks so IncrementalTokenStream can cache
 * exact snapshots per special-token-terminated message boundary.
 */
export function renderTurnBlocks(msgs: any[], startIdx: number, modelArch = "muse_glimmer"): RenderedTurnBlock[] {
  void modelArch;
  return renderMuseTurnBlocks(msgs, startIdx);
}

export function renderMessagesRange(
  msgs: any[],
  startIdx: number,
  thinking: string,
  modelArch = "muse_glimmer",
  forceMuseSelfPrefill = false,
): string {
  const blocks = renderTurnBlocks(msgs, startIdx, modelArch);
  let out = "";
  for (let i = 0; i < blocks.length; i++) out += blocks[i].text;
  out += renderAssistantPrompt(thinking, modelArch, forceMuseSelfPrefill);
  return out;
}

const DEFAULT_COMPACT_MAX_TOKENS = Number.parseInt(
  process.env.ARKUNA_COMPACT_MAX_TOKENS || "2048",
  10,
);
const DEFAULT_COMPACT_MAX_CHARS = Number.parseInt(
  process.env.ARKUNA_COMPACT_MAX_CHARS || "12000",
  10,
);

/**
 * Builds a concise user-turn compaction instruction appended directly onto the
 * live slot1 KV cache (pi-prefix-cache-compaction pattern) so compaction hits
 * ~100% prefix cache instead of triggering a full 100K+ re-prefill.
 */
export function buildCachePreservingCompactionPrompt(
  preparation: {
    previousSummary?: string;
    fileOps?: { read?: string[] | Set<string>; written?: string[] | Set<string>; edited?: string[] | Set<string> };
  },
  customInstructions?: string,
  modelArch = "muse_glimmer",
): string {
  void modelArch;
  const lines: string[] = [
    "Context compaction requested. Summarize our conversation so far into a concise, self-contained handoff note so work can continue seamlessly.",
    "Include ONLY essential facts in these exact sections:",
    "## Goal",
    "## Current Progress & Key Decisions",
    "## Modified / Relevant Files",
    "## Next Steps & Open Constraints",
    "Rules: Be concise (under 1200 words). Do NOT include raw file dumps, full tool outputs, or chain-of-thought. Output the summary directly.",
  ];
  const prev = preparation?.previousSummary?.trim();
  if (prev) {
    lines.push("Incorporate still-relevant facts from the previous summary without repeating obsolete details.");
  }
  if (customInstructions?.trim()) {
    lines.push(`Additional focus: ${customInstructions.trim()}`);
  }
  return buildMuseCompactionPrompt(lines);
}

/**
 * Strips leaked <think> / Muse `to=self` blocks (prevents #9602 thinking-only overflow)
 * and enforces a hard upper bound on summary length (prevents #9512 summary ratchet).
 */
export function sanitizeCompactionSummary(raw: string, maxChars = DEFAULT_COMPACT_MAX_CHARS): string {
  let cleaned = raw
    .replace(/<think>[\s\S]*?<\/\s*think(?:ing)?\s*>/gi, "")
    .replace(/(?:<\|start\|>assistant\s*)?to=self\s*<\|message\|>[\s\S]*?<\|eom\|>/g, "")
    .replace(/^(?:<\|start\|>assistant\s*)?to=(?:user|commentary)\s*<\|message\|>/, "")
    .replace(/(?:<\|eom\|>|<\|eot\|>|<\|end_of_text\|>)+$/g, "")
    .trim();
  // If an unclosed <think> appeared at start, drop up to the first heading or fallback
  if (/^<think>/i.test(cleaned)) {
    const headingIdx = cleaned.indexOf("## ");
    cleaned = headingIdx >= 0 ? cleaned.slice(headingIdx).trim() : cleaned.replace(/^<think>/i, "").trim();
  }
  if (maxChars > 0 && cleaned.length > maxChars) {
    cleaned =
      cleaned.slice(0, maxChars).trimEnd() +
      "\n\n... [Compaction summary truncated to prevent summary ratchet]";
  }
  return cleaned;
}

function coerceValue(raw: string, expectedType?: string): unknown {
  let val = raw;
  if (val.startsWith("\n")) val = val.slice(1);
  if (val.endsWith("\n")) val = val.slice(0, -1);
  if (expectedType === "string") return val;
  const trimmed = val.trim();
  if (expectedType === "integer") {
    const n = Number.parseInt(trimmed, 10);
    return Number.isNaN(n) ? val : n;
  }
  if (expectedType === "number") {
    const n = Number(trimmed);
    return Number.isNaN(n) ? val : n;
  }
  if (expectedType === "boolean") {
    if (trimmed.toLowerCase() === "true") return true;
    if (trimmed.toLowerCase() === "false") return false;
    return val;
  }
  if (expectedType === "array" || expectedType === "object") {
    try {
      return JSON.parse(trimmed);
    } catch {
      return val;
    }
  }
  if (
    (trimmed.startsWith("{") && trimmed.endsWith("}")) ||
    (trimmed.startsWith("[") && trimmed.endsWith("]"))
  ) {
    try {
      return JSON.parse(trimmed);
    } catch {
      return val;
    }
  }
  return val;
}

export function parseToolCalls(
  text: string,
  tools: Tool[],
  modelArch = "muse_glimmer",
): { content: string; toolCalls: ToolCall[] } {
  void modelArch;
  return parseMuseAtemToolCalls(text, tools);
}

export class ArkunaSocketClient {
  private sock: net.Socket | null = null;
  private buffer = "";
  private lineQueue: string[] = [];
  private waiter: ((line: string | null) => void) | null = null;
  private onDisconnectCb: (() => void) | null = null;

  constructor(private readonly socketPath: string = DEFAULT_SOCKET_PATH) {}

  onDisconnect(cb: () => void): void {
    this.onDisconnectCb = cb;
  }

  isConnected(): boolean {
    return this.sock !== null && !this.sock.destroyed;
  }

  async connect(opts?: { timeoutMs?: number; signal?: AbortSignal; onRetry?: (attempt: number) => void }): Promise<void> {
    if (this.sock && !this.sock.destroyed) return;
    const timeoutMs = opts?.timeoutMs ?? Number.parseInt(process.env.ARKUNA_RECONNECT_TIMEOUT_MS || "15000", 10);
    const deadline = Date.now() + Math.max(0, timeoutMs);
    let attempt = 0;

    while (true) {
      if (opts?.signal?.aborted) {
        throw new Error("Request aborted");
      }
      this.buffer = "";
      this.lineQueue = [];
      try {
        await new Promise<void>((resolve, reject) => {
          const s = net.createConnection(this.socketPath);
          const onErr = (err: Error) => {
            s.destroy();
            reject(err);
          };
          s.once("error", onErr);
          s.once("connect", () => {
            s.removeListener("error", onErr);
            this.sock = s;
            s.on("data", (chunk: Buffer) => {
              this.buffer += chunk.toString("utf-8");
              let nl: number;
              while ((nl = this.buffer.indexOf("\n")) !== -1) {
                const line = this.buffer.slice(0, nl).replace(/\r$/, "");
                this.buffer = this.buffer.slice(nl + 1);
                if (this.waiter) {
                  const w = this.waiter;
                  this.waiter = null;
                  w(line);
                } else {
                  this.lineQueue.push(line);
                }
              }
            });
            s.on("error", () => {
              // Handled via close event
            });
            s.on("close", () => {
              if (this.sock !== s) return;
              this.sock = null;
              this.buffer = "";
              this.lineQueue = [];
              if (this.waiter) {
                const w = this.waiter;
                this.waiter = null;
                w(null);
              }
              if (this.onDisconnectCb) this.onDisconnectCb();
            });
            resolve();
          });
        });
        return;
      } catch (err: any) {
        const code = err?.code;
        const retryable = code === "ENOENT" || code === "ECONNREFUSED" || code === "EAGAIN";
        const remaining = deadline - Date.now();
        if (!retryable || remaining <= 0 || opts?.signal?.aborted) {
          throw err;
        }
        attempt++;
        opts?.onRetry?.(attempt);
        const delayMs = Math.min(500, 50 * Math.pow(2, Math.min(attempt - 1, 4)), remaining);
        await new Promise<void>((resolve) => {
          const timer = setTimeout(resolve, delayMs);
          if (opts?.signal) {
            const onAbort = () => {
              clearTimeout(timer);
              resolve();
            };
            opts.signal.addEventListener("abort", onAbort, { once: true });
          }
        });
      }
    }
  }

  sendLine(line: string): void {
    if (!this.sock || this.sock.destroyed) throw new Error("Arkuna socket not connected");
    this.sock.ref();
    this.sock.write(line + "\n");
  }

  /**
   * Immediately terminates the socket connection, triggering POLLHUP/POLLRDHUP
   * on arkuna_serve so active GPU prefill/decode cancels immediately.
   */
  abort(): void {
    const oldSock = this.sock;
    this.sock = null;
    this.buffer = "";
    this.lineQueue = [];
    if (oldSock && !oldSock.destroyed) {
      oldSock.destroy();
    }
    if (this.waiter) {
      const w = this.waiter;
      this.waiter = null;
      w(null);
    }
    if (oldSock && this.onDisconnectCb) {
      this.onDisconnectCb();
    }
  }

  releaseIdle(): void {
    if (this.sock && !this.sock.destroyed) this.sock.unref();
  }

  async readLine(): Promise<string | null> {
    if (this.lineQueue.length > 0) return this.lineQueue.shift()!;
    if (!this.sock || this.sock.destroyed) return null;
    return await new Promise<string | null>((resolve) => {
      this.waiter = resolve;
    });
  }
}

export interface ArkunaDirectDeps {
  socketPath?: string;
  getTokenizer?: (modelArch?: string) => ArkunaTokenizerLike;
  draftLenOverride?: number;
  connectTimeoutMs?: number;
  logDir?: string | null;
  onStatus?: (text: string | undefined) => void;
  onWorkingMessage?: (message?: string) => void;
  leanThink?: LeanCompactionConfig;
}

export class ArkunaTelemetryLogger {
  private readonly dir: string;
  private dirReady = false;
  private tail: Promise<void> = Promise.resolve();

  constructor(dir?: string | null) {
    if (dir === null || dir === "" || dir === "off") {
      this.dir = "";
    } else {
      this.dir = dir;
    }
  }

  get enabled(): boolean {
    return this.dir.length > 0;
  }

  log(event: string, fields: Record<string, unknown>): void {
    if (!this.dir) return;
    const now = new Date();
    const ym = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}`;
    const filePath = path.join(this.dir, `pi_metrics_${ym}.jsonl`);
    const record: Record<string, unknown> = {
      ts: now.toISOString(),
      event,
      pid: process.pid,
      cwd: process.cwd(),
      ...fields,
    };
    const line = `${JSON.stringify(record)}\n`;
    this.tail = this.tail
      .then(async () => {
        if (!this.dirReady) {
          await fs.promises.mkdir(this.dir, { recursive: true });
          this.dirReady = true;
        }
        await fs.promises.appendFile(filePath, line, "utf-8");
      })
      .catch(() => {
        // Telemetry must never disrupt inference
      });
  }

  flush(): Promise<void> {
    return this.tail;
  }
}

export interface BranchSlotEntry {
  slot: number;
  prefixHash: string;
  msgCount: number;
  historyHash: string;
  lastUsed: number;
  isAnchor?: boolean;
}

export interface GraftRuleSpec {
  trigger: number[];
  draft: number[];
}

/**
 * Builds lossless deterministic-span Grafting rules for Muse-Glimmer ATEM tool calls.
 */
export function buildToolGraftRules(
  tok: ArkunaTokenizerLike,
  tools: Tool[],
  modelArch = "muse_glimmer",
): GraftRuleSpec[] {
  void modelArch;
  return buildMuseToolGraftRules(tok, tools);
}

export interface ArkunaSlotTracker {
  slot0PrefixKey: string;
  slot0PrefixHash: string;
  slot0CacheKey: string;
  slot0HasTools: boolean;
  slot0Len: number;
  slot1Ready: boolean;
  slot1PrefixKey: string;
  slot1MsgCount: number;
  slot1HistoryHash: string;
  activeSlot: number;
  lastSaveSlot: number | null;
  branchSlots: Map<number, BranchSlotEntry>;
  lastTemperature: number | null;
  lastSamplingSig: string;
  lastReasoningBudget: number | null;
  lastReasoningBudgetSig: string;
  lastGraftKey: string;
  serverInfo: ArkunaServerInfo | null;
  lastGeneratedTokenIds: number[];
  incrementalTokenizerHits: number;
  auxiliaryBypassCount: number;
  leanCompactions: number;
}

const MUSE_REASONING_BUDGETS: Record<string, number> = {
  off: 0,
  none: 0,
  minimal: 512,
  low: 512,
  medium: 1024,
  high: 2048,
  xhigh: 4096,
  max: 4096,
};

export function createArkunaDirectStream(deps: ArkunaDirectDeps = {}) {
  const client = new ArkunaSocketClient(deps.socketPath ?? DEFAULT_SOCKET_PATH);
  const getTok = deps.getTokenizer ?? getTokenizerForArch;
  const telemetry = new ArkunaTelemetryLogger(
    deps.logDir !== undefined ? deps.logDir : DEFAULT_LOG_DIR,
  );
  let statusCb = deps.onStatus;
  let workingCb = deps.onWorkingMessage;

  const setUiCallbacks = (cbs: {
    onStatus?: (text: string | undefined) => void;
    onWorkingMessage?: (message?: string) => void;
  }) => {
    statusCb = cbs.onStatus;
    workingCb = cbs.onWorkingMessage;
  };

  let slotUseSeq = 0;
  // Async mutex serializing concurrent streamArkunaDirect / compactViaSlot1 calls over the UDS socket
  let requestTail: Promise<void> = Promise.resolve();
  function acquireRequestLock(): Promise<() => void> {
    let release!: () => void;
    const next = new Promise<void>((r) => {
      release = r;
    });
    const prev = requestTail;
    requestTail = prev.then(() => next);
    return prev.then(() => release);
  }

  const state: ArkunaSlotTracker = {
    slot0PrefixKey: "",
    slot0PrefixHash: "",
    slot0CacheKey: "",
    slot0HasTools: false,
    slot0Len: 0,
    slot1Ready: false,
    slot1PrefixKey: "",
    slot1MsgCount: 0,
    slot1HistoryHash: "",
    activeSlot: -1,
    lastSaveSlot: null,
    branchSlots: new Map<number, BranchSlotEntry>(),
    lastTemperature: null,
    lastSamplingSig: "",
    lastReasoningBudget: null,
    lastReasoningBudgetSig: "",
    lastGraftKey: "",
    serverInfo: null,
    lastGeneratedTokenIds: [],
    incrementalTokenizerHits: 0,
    auxiliaryBypassCount: 0,
    leanCompactions: 0,
  };

  function clearBranchSlots() {
    state.slot1Ready = false;
    state.slot1PrefixKey = "";
    state.slot1MsgCount = 0;
    state.slot1HistoryHash = "";
    state.activeSlot = -1;
    state.branchSlots.clear();
  }

  function pickSaveSlot(maxSlots: number, avoidSlot: number, protectSlot = -1): number {
    if (maxSlots <= 2) return 1;
    const shouldProtect = maxSlots >= 4 && protectSlot >= 1 && protectSlot !== avoidSlot;
    for (let s = 1; s < maxSlots; s++) {
      if (s === avoidSlot || (shouldProtect && s === protectSlot)) continue;
      if (!state.branchSlots.has(s)) return s;
    }
    let lruSlot = -1;
    let lruTick = Number.POSITIVE_INFINITY;
    for (let s = 1; s < maxSlots; s++) {
      if (s === avoidSlot || (shouldProtect && s === protectSlot)) continue;
      const entry = state.branchSlots.get(s);
      const tick = entry ? entry.lastUsed : -1;
      if (lruSlot < 0 || tick < lruTick) {
        lruTick = tick;
        lruSlot = s;
      }
    }
    return lruSlot >= 1 ? lruSlot : (avoidSlot === 1 ? 2 : 1);
  }

  // Bounded LRU cache of IncrementalTokenStream snapshots keyed by rolling message-prefix hash.
  // Eliminates O(N) full re-tokenization on slot0 fallbacks and /tree branch switches.
  const MAX_INC_SNAPSHOTS = 64;
  let incTokInstance: ArkunaTokenizerLike | null = null;
  let incArch = "";
  const incSnapshots = new Map<string, IncrementalTokenStream>();

  function tokenizeMessagesIncremental(
    tok: ArkunaTokenizerLike,
    nonSysMsgs: any[],
    thinking: string,
    modelArch = "muse_glimmer",
    forceMuseSelfPrefill = false,
  ): number[] {
    if (typeof tok.createIncrementalStream !== "function") {
      return tok.encode(
        renderMessagesRange(nonSysMsgs, 0, thinking, modelArch, forceMuseSelfPrefill),
        true,
      );
    }
    if (incTokInstance !== tok || incArch !== modelArch) {
      incTokInstance = tok;
      incArch = modelArch;
      incSnapshots.clear();
    }
    const blocks = renderTurnBlocks(nonSysMsgs, 0, modelArch);
    const blockHashes: string[] = [];
    for (let i = 0; i < blocks.length; i++) {
      blockHashes.push(hashMessages(nonSysMsgs.slice(0, blocks[i].endMsgIdx)));
    }

    // Find deepest cached snapshot matching a prefix of blocks
    let startBlockIdx = 0;
    let stream: IncrementalTokenStream | null = null;
    for (let i = blocks.length - 1; i >= 0; i--) {
      const snap = incSnapshots.get(blockHashes[i]);
      if (snap) {
        stream = snap.clone();
        startBlockIdx = i + 1;
        state.incrementalTokenizerHits++;
        // Refresh LRU position
        incSnapshots.delete(blockHashes[i]);
        incSnapshots.set(blockHashes[i], snap);
        break;
      }
    }
    if (!stream) {
      stream = tok.createIncrementalStream(true);
    }

    for (let i = startBlockIdx; i < blocks.length; i++) {
      stream.append(blocks[i].text);
      const h = blockHashes[i];
      if (incSnapshots.size >= MAX_INC_SNAPSHOTS) {
        const oldestKey = incSnapshots.keys().next().value;
        if (oldestKey !== undefined) incSnapshots.delete(oldestKey);
      }
      incSnapshots.set(h, stream.clone());
    }

    stream.append(renderAssistantPrompt(thinking, modelArch, forceMuseSelfPrefill));
    return stream.getTokens();
  }

  // On unexpected disconnect (e.g., ROCm crash / server restart), invalidate cached
  // serverInfo and branch slots so we re-verify slot0 via INFO on next connect.
  client.onDisconnect(() => {
    clearBranchSlots();
    state.lastSaveSlot = null;
    state.lastTemperature = null;
    state.lastSamplingSig = "";
    state.lastReasoningBudget = null;
    state.lastReasoningBudgetSig = "";
    state.lastGraftKey = "";
    state.serverInfo = null;
    telemetry.log("disconnect", { socket: deps.socketPath ?? DEFAULT_SOCKET_PATH });
  });

  async function ensureServerInfo(): Promise<ArkunaServerInfo | null> {
    if (state.serverInfo) return state.serverInfo;
    client.sendLine("INFO");
    const line = await client.readLine();
    if (line === null) throw new Error("Arkuna socket closed during INFO");
    const parsed = parseInfoLine(line);
    if (parsed) {
      state.serverInfo = parsed;
      // Reconcile local slot0 tracker with actual server state (survives Esc abort!)
      if (state.slot0Len > 0 && parsed.slot0Pos !== state.slot0Len) {
        state.slot0PrefixKey = "";
        state.slot0PrefixHash = "";
        state.slot0Len = 0;
      }
      if (parsed.slot1Pos <= 0) {
        state.slot1Ready = false;
        state.slot1HistoryHash = "";
      }
      // Hydrate authoritative cross-process slot tags when server supports slot_tags=1
      if (parsed.supportsSlotTags) {
        client.sendLine("GET_SLOT_TAGS");
        const tagsLine = await client.readLine();
        if (tagsLine === null) throw new Error("Arkuna socket closed during GET_SLOT_TAGS");
        if (tagsLine.startsWith("SLOT_TAGS ")) {
          const reSlot = /\bs(\d+)=(\d+):(\S+)/g;
          let m: RegExpExecArray | null;
          let deepest: BranchSlotEntry | null = null;
          while ((m = reSlot.exec(tagsLine)) !== null) {
            const slot = Number.parseInt(m[1], 10);
            const pos = Number.parseInt(m[2], 10);
            const tag = m[3];
            if (pos <= 0 || tag === "-") continue;
            if (slot === 0) {
              const sm = /^v1\|s0\|([0-9a-f]{32})$/.exec(tag);
              if (sm) {
                state.slot0PrefixHash = sm[1];
                state.slot0Len = pos;
              }
            } else if (slot >= 1) {
              const bm = /^v1\|br\|([0-9a-f]{32})\|(\d+)\|([0-9a-f]+)\|([01])$/.exec(tag);
              if (bm) {
                const entry: BranchSlotEntry = {
                  slot,
                  prefixHash: bm[1],
                  msgCount: Number.parseInt(bm[2], 10),
                  historyHash: bm[3],
                  lastUsed: ++slotUseSeq,
                  isAnchor: bm[4] === "1",
                };
                state.branchSlots.set(slot, entry);
                if (!entry.isAnchor && (!deepest || entry.msgCount > deepest.msgCount)) {
                  deepest = entry;
                }
              }
            }
          }
          if (deepest) {
            state.activeSlot = deepest.slot;
            state.slot1Ready = true;
            state.slot1MsgCount = deepest.msgCount;
            state.slot1HistoryHash = deepest.historyHash;
          }
        }
      }
    }
    return state.serverInfo;
  }

  function streamArkunaDirect(
    model: Model<any>,
    context: TranscriptContext,
    options?: SimpleStreamOptions,
  ) {
    const stream = createAssistantMessageEventStream();

    (async () => {
      const partial: AssistantMessage = {
        role: "assistant",
        content: [],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "stop",
        timestamp: Date.now(),
      };

      const signal = options?.signal;
      let aborted = false;
      let ownsLock = false;
      const onAbort = () => {
        aborted = true;
        if (!ownsLock) return;
        state.slot1Ready = false;
        state.slot1HistoryHash = "";
        client.abort();
      };

      if (signal?.aborted) {
        partial.stopReason = "aborted";
        partial.errorMessage = "Request aborted";
        stream.push({ type: "error", reason: "aborted", error: partial });
        stream.end();
        return;
      }
      signal?.addEventListener("abort", onAbort, { once: true });
      const releaseLock = await acquireRequestLock();
      ownsLock = true;
      const turnStartMs = Date.now();
      let reconnectAttempts = 0;
      let slotRecovery = false;
      let logArch: string | null = null;
      let logThinking = String((options as any)?.reasoning ?? "low");
      let logSessionId = String(
        (options as any)?.promptCacheKey || (options as any)?.sessionId || "",
      );
      let logIsAuxiliary = false;
      let logUseSlot = -1;
      let logDstSlot = -1;
      let logMsgCount = 0;
      let logToolDefs = 0;

      try {
        if (aborted) throw new Error("Request aborted");
        await client.connect({
          timeoutMs: deps.connectTimeoutMs,
          signal,
          onRetry: (attempt) => {
            reconnectAttempts = attempt;
            workingCb?.(`Arkuna daemon reconnecting (attempt ${attempt})...`);
          },
        });
        if (aborted) throw new Error("Request aborted");

        const srvInfo = await ensureServerInfo();
        if (aborted) throw new Error("Request aborted");
        logArch = srvInfo?.modelArch ?? null;

        const modelArch = srvInfo?.modelArch ?? "muse_glimmer";
        const isMuse = true;
        const tok = getTok(modelArch);

        const systemPrompt = getCurrentSystemPrompt(context.messages) ?? "";
        const tools = getCurrentTools(context.messages) ?? [];
        const nonSysMsgs = context.messages.filter((m) => m.role !== "system");
        const thinking = logThinking;
        logMsgCount = nonSysMsgs.length;
        logToolDefs = tools.length;

        const serverMaxSeq = srvInfo?.maxSeqLen ?? model.contextWindow ?? 131072;
        const requestedMax = options?.maxTokens ?? model.maxTokens ?? 16384;
        const maxNew = Math.max(1, Math.min(requestedMax, Math.max(256, serverMaxSeq - 256)));

        const envDraft = process.env.ARKUNA_DRAFT_LEN
          ? Number.parseInt(process.env.ARKUNA_DRAFT_LEN, 10)
          : undefined;
        const defaultArchDraft = isMuse
          ? srvInfo?.hasDrafter
            ? (srvInfo.tpSize >= 2 ? 11 : 7)
            : 3
          : srvInfo?.hasDrafter
            ? 7
            : 3;
        const draftLen =
          deps.draftLenOverride ?? (Number.isFinite(envDraft) ? envDraft! : defaultArchDraft);

        // Optional sampling update: use thinking-safe default T=0.6 when thinking is active
        // (top_k=64 on Muse-Glimmer matching Meta spec & TP=2 distributed Top-K).
        const envTemp = process.env.ARKUNA_TEMPERATURE !== undefined
          ? Number.parseFloat(process.env.ARKUNA_TEMPERATURE)
          : undefined;
        const thinkingOffMode = thinking === "off" || thinking === "none";
        const reqTemp =
          typeof options?.temperature === "number"
            ? options.temperature
            : Number.isFinite(envTemp)
              ? envTemp
              : thinkingOffMode
                ? undefined
                : 0.6;
        const topK = 64;
        const samplingSig = typeof reqTemp === "number" ? `${reqTemp.toFixed(3)}:${topK}` : "";
        if (typeof reqTemp === "number" && samplingSig !== state.lastSamplingSig) {
          client.sendLine(`SET_SAMPLING ${reqTemp.toFixed(3)} ${topK} 0.950`);
          const sLine = await client.readLine();
          if (sLine === null) throw new Error("Arkuna socket closed during SET_SAMPLING");
          if (sLine.startsWith("ERR ")) throw new Error(sLine.slice(4));
          state.lastTemperature = reqTemp;
          state.lastSamplingSig = samplingSig;
        }

        // Reasoning token budget + in-stream N-gram Stall splice:
        // Muse-Glimmer keeps Meta's official `<|start|>assistant` prompt and dynamically arms the
        // monitor when `=self<|message|>` is emitted (via `OPEN`), so `to=user`/`to=<tool>` are untouched.
        const envBudget = process.env.ARKUNA_REASONING_BUDGET !== undefined
          ? Number.parseInt(process.env.ARKUNA_REASONING_BUDGET, 10)
          : undefined;
        const forceMuseSelfPrefill = false;
        let desiredBudget: number;
        let closeTokIds: number[];
        let openTokIds: number[] = [];
        let injectText: string;
        if (thinkingOffMode) {
          desiredBudget = 0;
          closeTokIds = [];
          injectText = "";
        } else {
          desiredBudget = Number.isFinite(envBudget)
            ? Math.max(0, envBudget!)
            : (MUSE_REASONING_BUDGETS[thinking.toLowerCase()] ?? 2048);
          closeTokIds = tok.encode("<|eom|>", true);
          openTokIds = tok.encode("=self<|message|>", true);
          injectText =
            tools.length > 0
              ? "\n<|eom|><|start|>assistant"
              : "\n<|eom|><|start|>assistant to=user<|message|>";
        }
        const injectIds = desiredBudget > 0 && closeTokIds.length === 1 ? tok.encode(injectText, true) : [];
        const budgetCmd =
          desiredBudget > 0 && closeTokIds.length === 1
            ? `SET_REASONING_BUDGET ${desiredBudget} ${closeTokIds[0]} ${injectIds.join(" ")}${openTokIds.length > 0 ? ` OPEN ${openTokIds.join(" ")}` : ""}`
            : `SET_REASONING_BUDGET 0 -1`;
        if ((closeTokIds.length === 1 || desiredBudget === 0) && budgetCmd !== state.lastReasoningBudgetSig) {
          client.sendLine(budgetCmd);
          const bLine = await client.readLine();
          if (bLine === null) throw new Error("Arkuna socket closed during SET_REASONING_BUDGET");
          if (bLine.startsWith("ERR ")) throw new Error(bLine.slice(4));
          state.lastReasoningBudget = desiredBudget;
          state.lastReasoningBudgetSig = budgetCmd;
        }

        const prefixText = renderPrefixText(systemPrompt, tools, thinking, modelArch);
        const prefixKey = `${modelArch}\0${thinking}\0${prefixText}`;
        const curPrefixHash = hashPrefixKey(prefixKey);
        const reqCacheKey = String(
          (options as any)?.promptCacheKey || (options as any)?.sessionId || "",
        );
        const maxSlots = srvInfo?.maxStateSlots ?? 2;

        // Register deterministic tool-call Grafting rules when server lacks fast Native MTP
        // (or explicitly opted in via ARKUNA_GRAFT=1; active by default on Muse-Glimmer ATEM XML!).
        const enableGraft =
          process.env.ARKUNA_GRAFT === "1" ||
          (process.env.ARKUNA_GRAFT !== "0" && srvInfo !== null && !srvInfo.supportsMtp);
        const graftKey = `${modelArch}:${tools.map((t) => t.name).join(",")}`;
        if (enableGraft && maxSlots > 2 && tools.length > 0 && graftKey !== state.lastGraftKey) {
          const rules = buildToolGraftRules(tok, tools, modelArch);
          if (rules.length > 0) {
            client.sendLine("CLEAR_GRAFT_RULES");
            const clrLine = await client.readLine();
            if (clrLine && !clrLine.startsWith("ERR ")) {
              for (const r of rules) {
                client.sendLine(
                  `ADD_GRAFT_RULE ${r.trigger.length} ${r.draft.length} ${r.trigger.join(" ")} ${r.draft.join(" ")}`,
                );
                await client.readLine();
              }
            }
          }
          state.lastGraftKey = graftKey;
        }

        // Subagent / auxiliary task isolation: never clobber pinned main session's slot0/branchSlots!
        const isAuxiliary =
          state.slot0Len > 0 &&
          ((reqCacheKey !== "" && state.slot0CacheKey !== "" && reqCacheKey !== state.slot0CacheKey) ||
            (reqCacheKey === "" && state.slot0HasTools && tools.length === 0 && nonSysMsgs.length === 1));

        const lean: LeanCompactionResult = isAuxiliary
          ? { effectiveMsgs: nonSysMsgs, anchorMsgCount: 0, strippedTurns: 0, strippedChars: 0 }
          : applyLeanDeliberationCompaction(nonSysMsgs, deps.leanThink);
        const effectiveMsgs = lean.effectiveMsgs;
        let leanAnchorCreated = false;
        let leanAnchorSlot = -1;
        let slot0SaveMs = 0;
        let anchorSaveMs = 0;

        let hasSlot0 = false;
        let useSlot = -1;
        let dstSlot = -1;
        let suffixText = "";
        let suffixIds: number[] = [];

        const publishSlotTag = async (slot: number, pos: number, tag: string) => {
          if (!srvInfo?.supportsSlotTags || slot < 0 || pos <= 0) return;
          client.sendLine(`SET_SLOT_TAG ${slot} ${pos} ${tag}`);
          const resp = await client.readLine();
          if (resp === null) {
            throw new Error(aborted ? "Request aborted" : `Arkuna socket closed during SET_SLOT_TAG ${slot}`);
          }
        };

        const saveAnchorChunk = async (
          dstAnchorSlot: number,
          startSlot: number,
          ids: number[],
        ): Promise<{ status: "ok" | "missing_start"; tokens: number }> => {
          const tSave0 = Date.now();
          client.sendLine(`SAVE_SLOT ${dstAnchorSlot} ${draftLen} ${startSlot} ${ids.length} ${ids.join(" ")}`);
          while (true) {
            const line = await client.readLine();
            if (line === null) {
              anchorSaveMs += Date.now() - tSave0;
              throw new Error(aborted ? "Request aborted" : `Arkuna socket closed during SAVE_SLOT ${dstAnchorSlot}`);
            }
            if (line.startsWith("PP ")) {
              const pp = parsePrefillProgressLine(line);
              if (pp) workingCb?.(formatPrefillStatus(pp, "prefill"));
              continue;
            }
            if (line.startsWith("SLOT_SAVED ")) {
              anchorSaveMs += Date.now() - tSave0;
              const tm = /\btokens=(\d+)/.exec(line);
              return { status: "ok", tokens: tm ? Number.parseInt(tm[1], 10) : 0 };
            }
            if (line === "ERR empty_start_slot" || line === "ERR no_slot_state") {
              anchorSaveMs += Date.now() - tSave0;
              return { status: "missing_start", tokens: 0 };
            }
            if (line.startsWith("ERR ")) {
              anchorSaveMs += Date.now() - tSave0;
              throw new Error(line.slice(4));
            }
          }
        };

        const saveSlot0 = async () => {
          const prefixIds = tok.encode(prefixText, true);
          if (prefixIds.length === 0) {
            state.slot0PrefixKey = prefixKey;
            state.slot0PrefixHash = curPrefixHash;
            state.slot0CacheKey = reqCacheKey;
            state.slot0HasTools = tools.length > 0;
            state.slot0Len = 0;
            clearBranchSlots();
            return;
          }
          const tSave0 = Date.now();
          let savedToks = prefixIds.length;
          client.sendLine(`SAVE_SLOT 0 ${draftLen} -1 ${prefixIds.length} ${prefixIds.join(" ")}`);
          while (true) {
            const line = await client.readLine();
            if (line === null) {
              slot0SaveMs += Date.now() - tSave0;
              throw new Error(aborted ? "Request aborted" : "Arkuna socket closed during SAVE_SLOT 0");
            }
            if (line.startsWith("PP ")) {
              const pp = parsePrefillProgressLine(line);
              if (pp) workingCb?.(formatPrefillStatus(pp, "slot0"));
              continue;
            }
            if (line.startsWith("SLOT_SAVED ")) {
              slot0SaveMs += Date.now() - tSave0;
              const tm = /\btokens=(\d+)/.exec(line);
              if (tm) savedToks = Number.parseInt(tm[1], 10);
              break;
            }
            if (line.startsWith("ERR ")) {
              slot0SaveMs += Date.now() - tSave0;
              throw new Error(line.slice(4));
            }
          }
          state.slot0PrefixKey = prefixKey;
          state.slot0PrefixHash = curPrefixHash;
          state.slot0CacheKey = reqCacheKey;
          state.slot0HasTools = tools.length > 0;
          state.slot0Len = prefixIds.length;
          clearBranchSlots();
          await publishSlotTag(0, savedToks, `v1|s0|${curPrefixHash}`);
        };

        if (isAuxiliary) {
          state.auxiliaryBypassCount++;
          useSlot = -1;
          dstSlot = -1;
          if (maxSlots > 2 && state.lastSaveSlot !== -1) {
            client.sendLine("SET_SAVE_SLOT -1");
            const svLine = await client.readLine();
            if (svLine === null) throw new Error("Arkuna socket closed during SET_SAVE_SLOT -1");
            if (!svLine.startsWith("ERR ")) {
              state.lastSaveSlot = -1;
            }
          }
          suffixText =
            prefixText +
            renderMessagesRange(nonSysMsgs, 0, thinking, modelArch, forceMuseSelfPrefill);
          suffixIds = tok.encode(suffixText, true);
        } else {
          // 1. Ensure slot 0 holds system+tools prefix (when non-empty)
          if (state.slot0PrefixHash !== curPrefixHash) {
            await saveSlot0();
          } else {
            state.slot0PrefixKey = prefixKey;
            state.slot0HasTools = tools.length > 0;
            if (reqCacheKey && !state.slot0CacheKey) {
              state.slot0CacheKey = reqCacheKey;
            }
          }
          hasSlot0 = state.slot0Len > 0;
          if (aborted) throw new Error("Request aborted");

          // 2. Deepest hash-verified multi-slot continuation (zero-prefill across /tree branches!)
          useSlot = hasSlot0 ? 0 : -1;
          let bestBranch: BranchSlotEntry | null = null;
          for (const entry of state.branchSlots.values()) {
            if (
              entry.prefixHash === curPrefixHash &&
              entry.msgCount > 0 &&
              entry.msgCount < effectiveMsgs.length &&
              effectiveMsgs[entry.msgCount - 1]?.role === "assistant" &&
              effectiveMsgs[entry.msgCount]?.role !== "assistant" &&
              (!bestBranch || entry.msgCount > bestBranch.msgCount) &&
              hashMessages(effectiveMsgs.slice(0, entry.msgCount)) === entry.historyHash
            ) {
              bestBranch = entry;
            }
          }

          // Materialize lagged Lean Deliberation Anchor via chained SAVE_SLOT (O(1) window prefill)
          if (
            lean.anchorMsgCount > 0 &&
            maxSlots >= 3 &&
            hasSlot0 &&
            (!bestBranch || bestBranch.msgCount < lean.anchorMsgCount)
          ) {
            let baseSlot = bestBranch ? bestBranch.slot : 0;
            let baseMsgCount = bestBranch ? bestBranch.msgCount : 0;
            let chunkIds = encodeSlotChunkToAssistantEnd(
              tok,
              effectiveMsgs,
              baseMsgCount,
              lean.anchorMsgCount,
              baseSlot === 0,
              modelArch,
            );
            if (chunkIds.length > 0) {
              let anchorSlot = pickSaveSlot(maxSlots, baseSlot);
              let rc = await saveAnchorChunk(anchorSlot, baseSlot, chunkIds);
              if (rc.status === "missing_start") {
                slotRecovery = true;
                state.slot0PrefixKey = "";
                state.slot0PrefixHash = "";
                state.slot0Len = 0;
                clearBranchSlots();
                state.lastSaveSlot = null;
                await saveSlot0();
                baseSlot = 0;
                baseMsgCount = 0;
                chunkIds = encodeSlotChunkToAssistantEnd(
                  tok,
                  effectiveMsgs,
                  0,
                  lean.anchorMsgCount,
                  true,
                  modelArch,
                );
                anchorSlot = pickSaveSlot(maxSlots, 0);
                rc = await saveAnchorChunk(anchorSlot, 0, chunkIds);
                if (rc.status !== "ok") throw new Error("Failed to recover SAVE_SLOT lean anchor");
              }
              for (const e of state.branchSlots.values()) {
                if (e.prefixHash === curPrefixHash) e.isAnchor = false;
              }
              const anchorEntry: BranchSlotEntry = {
                slot: anchorSlot,
                prefixHash: curPrefixHash,
                msgCount: lean.anchorMsgCount,
                historyHash: hashMessages(effectiveMsgs.slice(0, lean.anchorMsgCount)),
                lastUsed: ++slotUseSeq,
                isAnchor: true,
              };
              state.branchSlots.set(anchorSlot, anchorEntry);
              await publishSlotTag(
                anchorSlot,
                rc.tokens,
                `v1|br|${curPrefixHash}|${lean.anchorMsgCount}|${anchorEntry.historyHash}|1`,
              );
              bestBranch = anchorEntry;
              leanAnchorCreated = true;
              leanAnchorSlot = anchorSlot;
              state.leanCompactions++;
            }
          }

          if (leanAnchorSlot < 1) {
            for (const entry of state.branchSlots.values()) {
              if (entry.prefixHash === curPrefixHash && entry.isAnchor) {
                leanAnchorSlot = entry.slot;
                break;
              }
            }
          }

          if (bestBranch) {
            useSlot = bestBranch.slot;
            bestBranch.lastUsed = ++slotUseSeq;
            // Muse-Glimmer slots end at <|eot|> (no trailing "\n" separator needed).
            suffixText =
              renderMessagesRange(
                effectiveMsgs,
                bestBranch.msgCount,
                thinking,
                modelArch,
                forceMuseSelfPrefill,
              );
          } else {
            useSlot = hasSlot0 ? 0 : -1;
            suffixText = renderMessagesRange(
              effectiveMsgs,
              0,
              thinking,
              modelArch,
              forceMuseSelfPrefill,
            );
          }

          // Select LRU destination save slot (never clobbering useSlot or active lean anchor when maxStateSlots >= 4)
          dstSlot = pickSaveSlot(maxSlots, useSlot, leanAnchorSlot);
          if (maxSlots > 2 && dstSlot !== state.lastSaveSlot) {
            client.sendLine(`SET_SAVE_SLOT ${dstSlot}`);
            const svLine = await client.readLine();
            if (svLine === null) throw new Error("Arkuna socket closed during SET_SAVE_SLOT");
            if (svLine.startsWith("ERR ")) throw new Error(svLine.slice(4));
            state.lastSaveSlot = dstSlot;
          }
          suffixIds =
            useSlot >= 1
              ? tok.encode(suffixText, true)
              : tokenizeMessagesIncremental(
                  tok,
                  effectiveMsgs,
                  thinking,
                  modelArch,
                  forceMuseSelfPrefill,
                );
        }
        logIsAuxiliary = isAuxiliary;
        logUseSlot = useSlot;
        logDstSlot = dstSlot;

        // 3. Honor Pi's onPayload hook (before_provider_request transparency invariant)
        const payload: Record<string, unknown> = {
          model: model.id,
          systemPrompt,
          tools,
          messages: effectiveMsgs,
          thinking,
          maxTokens: maxNew,
          draftLen,
          useSlot,
          saveSlot: dstSlot,
          isAuxiliary,
          temperature: reqTemp,
          leanAnchorSlot,
          leanAnchorMsgCount: lean.anchorMsgCount,
          leanStrippedTurns: lean.strippedTurns,
          leanStrippedChars: lean.strippedChars,
          leanAnchorCreated,
        };
        if (typeof options?.onPayload === "function") {
          await options.onPayload(payload, model);
        }
        if (aborted) throw new Error("Request aborted");
        if (useSlot >= 0) {
          client.sendLine(
            `GEN_FROM_SLOT ${useSlot} ${draftLen} ${maxNew} ${suffixIds.length} ${suffixIds.join(" ")}`,
          );
        } else {
          client.sendLine(`GEN ${draftLen} ${maxNew} ${suffixIds.length} ${suffixIds.join(" ")}`);
        }

        // Peek first line to support transparent retry if server lost slot state
        let firstLine = await client.readLine();
        if (firstLine === null) {
          throw new Error(aborted ? "Request aborted" : "Arkuna socket closed unexpectedly");
        }
        if (firstLine === "ERR no_slot_state") {
          slotRecovery = true;
          state.slot0PrefixKey = "";
          state.slot0PrefixHash = "";
          state.slot0Len = 0;
          clearBranchSlots();
          state.lastSaveSlot = null;
          await saveSlot0();
          useSlot = 0;
          suffixIds = tokenizeMessagesIncremental(
            tok,
            effectiveMsgs,
            thinking,
            modelArch,
            forceMuseSelfPrefill,
          );
          client.sendLine(
            `GEN_FROM_SLOT 0 ${draftLen} ${maxNew} ${suffixIds.length} ${suffixIds.join(" ")}`,
          );
          firstLine = await client.readLine();
          if (firstLine === null) {
            throw new Error(aborted ? "Request aborted" : "Arkuna socket closed unexpectedly");
          }
        }

        stream.push({ type: "start", partial });

        const decoder = new StringDecoder("utf8");
        const thinkingOff = thinking === "off" || thinking === "none";
        let inThink = !thinkingOff;
        let stripLeadingNewlines = false;
        let inToolCall = false;
        let bufText = "";
        let toolCallBuf = "";

        let thinkIdx = -1;
        let textIdx = -1;

        const ensureThinkBlock = () => {
          if (thinkIdx === -1) {
            thinkIdx = partial.content.length;
            partial.content.push({ type: "thinking", thinking: "" });
            stream.push({ type: "thinking_start", contentIndex: thinkIdx, partial });
          }
        };

        let thinkClosed = false;
        const closeThinkBlock = () => {
          if (thinkIdx !== -1 && !thinkClosed) {
            thinkClosed = true;
            const blk = partial.content[thinkIdx] as any;
            stream.push({
              type: "thinking_end",
              contentIndex: thinkIdx,
              content: blk.thinking,
              partial,
            });
          }
        };

        const pushThinkingDelta = (delta: string) => {
          if (!delta) return;
          ensureThinkBlock();
          (partial.content[thinkIdx] as any).thinking += delta;
          stream.push({
            type: "thinking_delta",
            contentIndex: thinkIdx,
            delta,
            partial,
          });
        };

        const pushTextDelta = (delta: string) => {
          if (!delta) return;
          if (stripLeadingNewlines) {
            delta = delta.replace(/^\n+/, "");
            if (!delta) return;
            stripLeadingNewlines = false;
          }
          if (textIdx === -1) {
            textIdx = partial.content.length;
            partial.content.push({ type: "text", text: "" });
            stream.push({ type: "text_start", contentIndex: textIdx, partial });
          }
          (partial.content[textIdx] as any).text += delta;
          stream.push({ type: "text_delta", contentIndex: textIdx, delta, partial });
        };

        const museParser = isMuse
          ? new MuseStreamParser(
              {
                hasTools: tools.length > 0,
                onThinkingDelta: pushThinkingDelta,
                onThinkingClose: closeThinkBlock,
                onTextDelta: pushTextDelta,
              },
              forceMuseSelfPrefill,
            )
          : null;

        const emitContent = (chunk: string) => {
          if (stripLeadingNewlines) {
            chunk = chunk.replace(/^\n+/, "");
            if (!chunk) return;
            stripLeadingNewlines = false;
          }
          if (!tools.length) {
            pushTextDelta(chunk);
            return;
          }
          if (inToolCall) {
            toolCallBuf += chunk;
            return;
          }
          const combined = bufText + chunk;
          bufText = "";
          const idx = combined.indexOf(TOOL_CALL_OPEN);
          if (idx !== -1) {
            pushTextDelta(combined.slice(0, idx));
            toolCallBuf += combined.slice(idx);
            inToolCall = true;
          } else if (combined.length > TOOL_CALL_OPEN.length) {
            pushTextDelta(combined.slice(0, combined.length - TOOL_CALL_OPEN.length));
            bufText = combined.slice(combined.length - TOOL_CALL_OPEN.length);
          } else {
            bufText = combined;
          }
        };

        const doneStats: Record<string, string> = {};
        const generatedTokIds: number[] = [];
        let clearedWorking = false;
        let curLine: string | null = firstLine;
        while (true) {
          const line = curLine !== null ? curLine : await client.readLine();
          curLine = null;
          if (line === null) {
            throw new Error(aborted ? "Request aborted" : "Arkuna socket closed unexpectedly");
          }
          if (!line) continue;
          if (line.startsWith("PP ")) {
            const pp = parsePrefillProgressLine(line);
            if (pp) workingCb?.(formatPrefillStatus(pp, "prefill"));
            continue;
          }
          if (line.startsWith("ERR ")) throw new Error(line.slice(4));
          if (line.startsWith("T ")) {
            if (!clearedWorking) {
              workingCb?.();
              clearedWorking = true;
            }
            const tokId = Number.parseInt(line.slice(2).split(" ")[0], 10);
            if (Number.isFinite(tokId)) generatedTokIds.push(tokId);
            const piece = decoder.write(tok.tokenBytes(tokId));
            if (!piece) continue;

            if (museParser) {
              museParser.feed(piece);
              continue;
            }

            if (!inThink && inToolCall) {
              toolCallBuf += piece;
              continue;
            }

            if (inThink) {
              bufText += piece;
              const closeMatch = THINK_CLOSE_RE.exec(bufText);
              const tcIdx = tools.length ? bufText.indexOf(TOOL_CALL_OPEN) : -1;

              if (closeMatch && (tcIdx === -1 || closeMatch.index <= tcIdx)) {
                const rPart = bufText.slice(0, closeMatch.index);
                const cPart = bufText.slice(closeMatch.index + closeMatch[0].length);
                bufText = "";
                inThink = false;
                stripLeadingNewlines = true;
                if (rPart) {
                  ensureThinkBlock();
                  (partial.content[thinkIdx] as any).thinking += rPart;
                  stream.push({
                    type: "thinking_delta",
                    contentIndex: thinkIdx,
                    delta: rPart,
                    partial,
                  });
                }
                closeThinkBlock();
                if (cPart) emitContent(cPart);
              } else if (tcIdx !== -1) {
                // Recovery: model emitted <tool_call> without closing </think>
                const rPart = bufText.slice(0, tcIdx);
                const cPart = bufText.slice(tcIdx);
                bufText = "";
                inThink = false;
                if (rPart) {
                  ensureThinkBlock();
                  (partial.content[thinkIdx] as any).thinking += rPart;
                  stream.push({
                    type: "thinking_delta",
                    contentIndex: thinkIdx,
                    delta: rPart,
                    partial,
                  });
                }
                closeThinkBlock();
                emitContent(cPart);
              } else if (bufText.length > 16) {
                const emit = bufText.slice(0, bufText.length - 16);
                bufText = bufText.slice(bufText.length - 16);
                ensureThinkBlock();
                (partial.content[thinkIdx] as any).thinking += emit;
                stream.push({
                  type: "thinking_delta",
                  contentIndex: thinkIdx,
                  delta: emit,
                  partial,
                });
              }
            } else {
              emitContent(piece);
            }
          } else if (line.startsWith("DONE ")) {
            for (const kv of line.slice(5).split(" ")) {
              const eq = kv.indexOf("=");
              if (eq > 0) doneStats[kv.slice(0, eq)] = kv.slice(eq + 1);
            }
            break;
          }
        }

        const tail = decoder.end();
        let parsedCalls: ToolCall[] = [];
        if (museParser) {
          const museRes = museParser.finish(tail, tools);
          toolCallBuf = museRes.rawToolBuf;
          parsedCalls = museRes.toolCalls;
        } else {
          if (inToolCall) {
            toolCallBuf += tail;
          } else {
            bufText += tail;
            if (bufText) {
              if (inThink) {
                pushThinkingDelta(bufText);
                closeThinkBlock();
              } else if (tools.length && bufText.includes(TOOL_CALL_OPEN)) {
                const idx = bufText.indexOf(TOOL_CALL_OPEN);
                pushTextDelta(bufText.slice(0, idx));
                toolCallBuf += bufText.slice(idx);
              } else {
                pushTextDelta(bufText);
              }
              bufText = "";
            } else if (inThink) {
              closeThinkBlock();
            }
          }
        }

        if (textIdx !== -1) {
          stream.push({
            type: "text_end",
            contentIndex: textIdx,
            content: (partial.content[textIdx] as any).text,
            partial,
          });
        }

        if (!museParser && toolCallBuf) {
          const res = parseToolCalls(toolCallBuf, tools, modelArch);
          if (res.content) {
            const hadTextBefore = textIdx !== -1;
            pushTextDelta(res.content);
            if (!hadTextBefore && textIdx !== -1) {
              stream.push({
                type: "text_end",
                contentIndex: textIdx,
                content: (partial.content[textIdx] as any).text,
                partial,
              });
            }
          }
          parsedCalls = res.toolCalls;
        }

        for (const tc of parsedCalls) {
          const ci = partial.content.length;
          partial.content.push(tc);
          stream.push({ type: "toolcall_start", contentIndex: ci, partial });
          stream.push({
            type: "toolcall_delta",
            contentIndex: ci,
            delta: JSON.stringify(tc.arguments),
            partial,
          });
          stream.push({ type: "toolcall_end", contentIndex: ci, toolCall: tc, partial });
        }

        const pToks = Number.parseInt(doneStats.prompt_tokens || "0", 10);
        const cachedToks = Number.parseInt(doneStats.cached_tokens || "0", 10);
        const oToks = Number.parseInt(doneStats.output_tokens || "0", 10);
        const savedSlot = Number.parseInt(doneStats.saved_slot || "-1", 10);

        state.lastGeneratedTokenIds = generatedTokIds;

        // Update branch slot tracker with exact history hash (skip when stateless auxiliary request!)
        if (!isAuxiliary) {
          if (savedSlot >= 1) {
            const histHash = hashMessages([...effectiveMsgs, partial]);
            const savedPos = Number.parseInt(doneStats.saved_pos || "0", 10);
            state.branchSlots.set(savedSlot, {
              slot: savedSlot,
              prefixHash: curPrefixHash,
              msgCount: effectiveMsgs.length + 1,
              historyHash: histHash,
              lastUsed: ++slotUseSeq,
              isAnchor: false,
            });
            state.activeSlot = savedSlot;
            state.slot1Ready = true;
            state.slot1PrefixKey = prefixKey;
            state.slot1MsgCount = effectiveMsgs.length + 1;
            state.slot1HistoryHash = histHash;
            if (savedPos > 0) {
              await publishSlotTag(
                savedSlot,
                savedPos,
                `v1|br|${curPrefixHash}|${effectiveMsgs.length + 1}|${histHash}|0`,
              );
            }
          } else {
            state.branchSlots.delete(dstSlot);
            if (state.activeSlot === dstSlot) {
              state.activeSlot = -1;
              state.slot1Ready = false;
              state.slot1HistoryHash = "";
            }
          }
        }

        const decTokS = Number.parseFloat(doneStats.decode_tok_s || "0");
        const slotTag = useSlot >= 0 ? `slot${useSlot}` : "cold";
        if (decTokS > 0) {
          statusCb?.(`Arkuna ${slotTag} | ${Math.round(decTokS)} tok/s`);
        }

        partial.usage = {
          input: pToks,
          output: oToks,
          cacheRead: cachedToks,
          cacheWrite: 0,
          totalTokens: pToks + oToks,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        };

        const finishReason =
          parsedCalls.length > 0
            ? "toolUse"
            : doneStats.finish === "length"
              ? "length"
              : "stop";
        partial.stopReason = finishReason;

        const parseFloatSafe = (v?: string) => {
          const n = Number.parseFloat(v || "0");
          return Number.isFinite(n) ? n : 0;
        };
        const parseIntSafe = (v?: string) => {
          const n = Number.parseInt(v || "0", 10);
          return Number.isFinite(n) ? n : 0;
        };
        const decToks = parseIntSafe(doneStats.decode_tokens);
        const prefillMs = parseFloatSafe(doneStats.prefill_ms);
        const decodeMs = parseFloatSafe(doneStats.decode_ms);
        const prefillTokS = parseFloatSafe(doneStats.prefill_tok_s);
        const avgAccept = parseFloatSafe(doneStats.avg_accept);
        const toolParseAnomaly = toolCallBuf.length > 0 && parsedCalls.length === 0;
        const anomalyReasons: string[] = [];
        if (toolParseAnomaly) anomalyReasons.push("tool_parse_failed");
        if (finishReason === "length") anomalyReasons.push("truncated_length");
        if (decToks >= 16 && decTokS > 0 && decTokS < SLOW_DECODE_THRESHOLD) {
          anomalyReasons.push("slow_decode");
        }
        if (prefillMs >= SLOW_PREFILL_MS) anomalyReasons.push("slow_prefill");
        if (slotRecovery) anomalyReasons.push("slot_recovery");
        if (reconnectAttempts > 0) anomalyReasons.push("reconnected");

        let anomalyExcerpt: string | undefined;
        if (toolParseAnomaly) {
          anomalyExcerpt = toolCallBuf.slice(0, ANOMALY_EXCERPT_MAX_CHARS);
        } else if (finishReason === "length") {
          const lastText =
            textIdx !== -1
              ? String((partial.content[textIdx] as any).text || "")
              : thinkIdx !== -1
                ? String((partial.content[thinkIdx] as any).thinking || "")
                : "";
          if (lastText) {
            anomalyExcerpt = lastText.slice(-Math.min(1000, ANOMALY_EXCERPT_MAX_CHARS));
          }
        }

        const wallMs = Date.now() - turnStartMs;
        const postSaveMs = Math.max(0, wallMs - slot0SaveMs - anchorSaveMs - prefillMs - decodeMs);
        telemetry.log("turn", {
          session_id: logSessionId || null,
          model: model.id,
          arch: logArch,
          thinking,
          is_auxiliary: isAuxiliary,
          cache_mode: useSlot >= 1 ? "branch" : useSlot === 0 ? "slot0" : "cold",
          use_slot: useSlot,
          dst_slot: dstSlot,
          saved_slot: savedSlot,
          saved_mode: parseIntSafe(doneStats.saved_mode),
          msg_count: nonSysMsgs.length,
          tool_defs: tools.length,
          prompt_tokens: pToks,
          cached_tokens: cachedToks,
          output_tokens: oToks,
          decode_tokens: decToks,
          prefill_ms: prefillMs,
          decode_ms: decodeMs,
          slot0_save_ms: Math.round(slot0SaveMs * 10) / 10,
          anchor_save_ms: Math.round(anchorSaveMs * 10) / 10,
          post_save_ms: Math.round(postSaveMs * 10) / 10,
          wall_ms: wallMs,
          prefill_tok_s: prefillTokS,
          decode_tok_s: decTokS,
          spec_steps: parseIntSafe(doneStats.spec_steps),
          suffix_steps: parseIntSafe(doneStats.suffix_steps),
          graft_steps: parseIntSafe(doneStats.graft_steps),
          avg_accept: avgAccept,
          draft_len: parseIntSafe(doneStats.draft_len),
          think_tokens: parseIntSafe(doneStats.think_tokens),
          think_splice: doneStats.think_splice ?? "none",
          lean_anchor_msgs: lean.anchorMsgCount,
          lean_stripped_turns: lean.strippedTurns,
          lean_stripped_chars: lean.strippedChars,
          lean_anchor_created: leanAnchorCreated,
          finish_reason: finishReason,
          server_finish: doneStats.finish ?? null,
          tool_calls: parsedCalls.map((c) => c.name),
          tool_parse_anomaly: toolParseAnomaly,
          reconnect_attempts: reconnectAttempts,
          slot_recovery: slotRecovery,
          anomaly_reasons: anomalyReasons,
          ...(anomalyExcerpt ? { anomaly_excerpt: anomalyExcerpt } : {}),
        });

        stream.push({ type: "done", reason: finishReason, message: partial });
        stream.end();
        client.releaseIdle();
      } catch (err: any) {
        state.slot1Ready = false;
        state.slot1HistoryHash = "";
        const reason = aborted ? "aborted" : "error";
        const errMsg = String(err?.message ?? err);
        partial.stopReason = reason;
        partial.errorMessage = errMsg;
        telemetry.log("turn", {
          session_id: logSessionId || null,
          model: model.id,
          arch: logArch,
          thinking: logThinking,
          is_auxiliary: logIsAuxiliary,
          cache_mode: logUseSlot >= 1 ? "branch" : logUseSlot === 0 ? "slot0" : "cold",
          use_slot: logUseSlot,
          dst_slot: logDstSlot,
          msg_count: logMsgCount,
          tool_defs: logToolDefs,
          wall_ms: Date.now() - turnStartMs,
          finish_reason: reason,
          reconnect_attempts: reconnectAttempts,
          slot_recovery: slotRecovery,
          error: errMsg,
          anomaly_reasons: [reason],
          anomaly_excerpt: errMsg.slice(0, ANOMALY_EXCERPT_MAX_CHARS),
        });
        stream.push({ type: "error", reason, error: partial });
        stream.end();
        client.releaseIdle();
      } finally {
        workingCb?.();
        signal?.removeEventListener("abort", onAbort);
        releaseLock();
      }
    })();

    return stream;
  }

  /**
   * Prefix-cache-preserving compaction (pi-prefix-cache-compaction pattern):
   * Appends a concise summary instruction onto the live GPU slot1 KV cache so
   * compaction runs at ~100% prefix hit instead of re-prefilling 100K+ tokens.
   * Returns null if slot1 is not ready or compaction fails (caller falls back to default).
   */
  async function compactViaSlot1(
    preparation: {
      firstKeptEntryId: string;
      tokensBefore: number;
      previousSummary?: string;
      fileOps?: any;
    },
    customInstructions?: string,
    signal?: AbortSignal,
  ): Promise<{
    summary: string;
    firstKeptEntryId: string;
    tokensBefore: number;
  } | null> {
    if (!state.slot1Ready || signal?.aborted) return null;

    let aborted = false;
    let ownsLock = false;
    const onAbort = () => {
      aborted = true;
      if (!ownsLock) return;
      state.slot1Ready = false;
      state.slot1HistoryHash = "";
      client.abort();
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    const releaseLock = await acquireRequestLock();
    ownsLock = true;

    const compactStartMs = Date.now();
    try {
      if (aborted || signal?.aborted || !state.slot1Ready) return null;
      await client.connect({ timeoutMs: deps.connectTimeoutMs, signal });
      if (aborted || signal?.aborted) return null;
      const srvInfo = await ensureServerInfo();
      if (aborted || signal?.aborted || !state.slot1Ready) return null;

      const modelArch = srvInfo?.modelArch ?? "muse_glimmer";
      const tok = getTok(modelArch);
      const compactPrompt = buildCachePreservingCompactionPrompt(
        preparation,
        customInstructions,
        modelArch,
      );
      const compactIds = tok.encode(compactPrompt, true);
      const maxNew = Math.max(256, Math.min(DEFAULT_COMPACT_MAX_TOKENS, 4096));
      const defaultCompactDraft = srvInfo?.hasDrafter
        ? (srvInfo.tpSize >= 2 ? 11 : 7)
        : 3;
      const draftLen = deps.draftLenOverride ?? defaultCompactDraft;

      const compactSlot = state.activeSlot >= 1 ? state.activeSlot : 1;
      workingCb?.(`Arkuna compacting (slot${compactSlot} prefix-cache hit)...`);
      client.sendLine(`GEN_FROM_SLOT ${compactSlot} ${draftLen} ${maxNew} ${compactIds.length} ${compactIds.join(" ")}`);

      const decoder = new StringDecoder("utf8");
      let rawSummary = "";
      let compactDoneStats: Record<string, string> = {};
      while (true) {
        const line = await client.readLine();
        if (line === null) return null;
        if (!line) continue;
        if (line.startsWith("PP ")) {
          const pp = parsePrefillProgressLine(line);
          if (pp) workingCb?.(formatPrefillStatus(pp, "prefill"));
          continue;
        }
        if (line.startsWith("ERR ")) {
          telemetry.log("compact", {
            ok: false,
            slot: compactSlot,
            tokens_before: preparation.tokensBefore,
            wall_ms: Date.now() - compactStartMs,
            error: line.slice(4),
          });
          return null;
        }
        if (line.startsWith("T ")) {
          const tokId = Number.parseInt(line.slice(2).split(" ")[0], 10);
          rawSummary += decoder.write(tok.tokenBytes(tokId));
        } else if (line.startsWith("DONE ")) {
          for (const kv of line.slice(5).split(" ")) {
            const eq = kv.indexOf("=");
            if (eq > 0) compactDoneStats[kv.slice(0, eq)] = kv.slice(eq + 1);
          }
          break;
        }
      }
      rawSummary += decoder.end();

      // After compaction Pi replaces the session messages, so cached branch slots no longer match.
      clearBranchSlots();

      const summary = sanitizeCompactionSummary(rawSummary, DEFAULT_COMPACT_MAX_CHARS);
      if (!summary) {
        telemetry.log("compact", {
          ok: false,
          slot: compactSlot,
          tokens_before: preparation.tokensBefore,
          wall_ms: Date.now() - compactStartMs,
          error: "empty_summary",
        });
        return null;
      }

      telemetry.log("compact", {
        ok: true,
        slot: compactSlot,
        tokens_before: preparation.tokensBefore,
        summary_chars: summary.length,
        wall_ms: Date.now() - compactStartMs,
        decode_tok_s: Number.parseFloat(compactDoneStats.decode_tok_s || "0") || 0,
        cached_tokens: Number.parseInt(compactDoneStats.cached_tokens || "0", 10) || 0,
      });
      statusCb?.("Arkuna compacted (slot1 hit)");
      return {
        summary,
        firstKeptEntryId: preparation.firstKeptEntryId,
        tokensBefore: preparation.tokensBefore,
      };
    } catch (err: any) {
      state.slot1Ready = false;
      state.slot1HistoryHash = "";
      telemetry.log("compact", {
        ok: false,
        tokens_before: preparation.tokensBefore,
        wall_ms: Date.now() - compactStartMs,
        error: String(err?.message ?? err),
      });
      return null;
    } finally {
      workingCb?.();
      client.releaseIdle();
      signal?.removeEventListener("abort", onAbort);
      releaseLock();
    }
  }

  return { streamArkunaDirect, compactViaSlot1, setUiCallbacks, client, state, telemetry };
}

const defaultInstance = createArkunaDirectStream();

export default function (pi: ExtensionAPI) {
  const bindUi = (_event: any, ctx: any) => {
    const ui = ctx?.ui;
    if (!ui) return;
    defaultInstance.setUiCallbacks({
      onStatus: (text) => {
        try {
          ui.setStatus?.("arkuna", text);
        } catch {
          // Non-interactive / RPC mode
        }
      },
      onWorkingMessage: (msg) => {
        try {
          ui.setWorkingMessage?.(msg);
        } catch {
          // Non-interactive / RPC mode
        }
      },
    });
  };
  pi.on("session_start", bindUi);
  pi.on("before_agent_start", bindUi);

  // Prefix-cache-preserving compaction: reuse GPU slot1 KV cache instead of full re-prefill
  pi.on("session_before_compact", async (event: any, ctx: any) => {
    bindUi(event, ctx);
    if (process.env.ARKUNA_CACHE_COMPACT === "0") return;
    const prep = event?.preparation;
    if (!prep || !defaultInstance.state.slot1Ready) return;
    const compaction = await defaultInstance.compactViaSlot1(
      prep,
      event?.customInstructions,
      event?.signal,
    );
    if (compaction) {
      return { compaction };
    }
  });
  // Reversible Offloading hook: keep bash/read outputs compact to prevent compaction thrashing
  if (DEFAULT_OFFLOAD_CHARS > 0) {
    pi.on("tool_result", (event: any) => {
      const toolName = String(event?.toolName ?? "");
      if (toolName !== "bash" && toolName !== "read") return;
      // Avoid recursively offloading when the agent reads an already-offloaded file
      if (toolName === "read") {
        const reqPath = String(event?.input?.path ?? "");
        if (reqPath.startsWith(DEFAULT_OFFLOAD_DIR)) return;
      }
      if (!Array.isArray(event?.content)) return;

      const maxToolChars = toolName === "bash" ? DEFAULT_BASH_OFFLOAD_CHARS : DEFAULT_OFFLOAD_CHARS;
      if (maxToolChars <= 0) return;
      let changed = false;
      const nextContent = event.content.map((blk: any, idx: number) => {
        if (blk && blk.type === "text" && typeof blk.text === "string" && blk.text.length > maxToolChars) {
          const res = offloadToolResultText(blk.text, {
            toolName,
            toolCallId: `${event.toolCallId || "call"}_${idx}`,
            offloadDir: DEFAULT_OFFLOAD_DIR,
            maxChars: maxToolChars,
          });
          if (res.offloaded) {
            changed = true;
            defaultInstance.telemetry.log("offload", {
              tool_name: toolName,
              orig_chars: blk.text.length,
              kept_chars: res.text.length,
              offload_path: res.filePath ?? null,
            });
            return { ...blk, text: res.text };
          }
        }
        return blk;
      });
      if (changed) {
        return { content: nextContent };
      }
    });
  }

  const registeredModels = [
    {
      type: "chat" as const,
      id: MUSE_MODEL_ID,
      name: "Arkuna Direct Muse-Glimmer-1.5-30B (128K FP8 KV + 3-bit WPERM + DFlash2)",
      reasoning: true,
      input: ["text"] as ("text" | "image")[],
      contextWindow: Number.parseInt(
        process.env.ARKUNA_MUSE_CONTEXT_WINDOW || process.env.ARKUNA_CONTEXT_WINDOW || "131072",
        10,
      ),
      maxTokens: Number.parseInt(process.env.ARKUNA_MAX_TOKENS || "16384", 10),
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    },
  ];
  if (!registeredModels.some((m) => m.id === DEFAULT_MODEL_ID)) {
    registeredModels.unshift({
      type: "chat",
      id: DEFAULT_MODEL_ID,
      name: `Arkuna Direct ${DEFAULT_MODEL_ID}`,
      reasoning: true,
      input: ["text"],
      contextWindow: Number.parseInt(process.env.ARKUNA_CONTEXT_WINDOW || "131072", 10),
      maxTokens: Number.parseInt(process.env.ARKUNA_MAX_TOKENS || "16384", 10),
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    });
  }

  pi.registerProvider("arkuna-direct", {
    name: "Arkuna Direct (Unix Socket + Token-ID)",
    baseUrl: `unix://${DEFAULT_SOCKET_PATH}`,
    apiKey: "arkuna-direct",
    api: "arkuna-direct-v1",
    streamSimple: defaultInstance.streamArkunaDirect as any,
    models: registeredModels as any,
  });
}
