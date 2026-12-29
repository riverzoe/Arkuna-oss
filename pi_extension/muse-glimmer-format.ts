import crypto from "node:crypto";
import type { Tool, ToolCall } from "@earendil-works/pi-ai";

export interface MuseTokenizerLike {
  encode(text: string, parseSpecial?: boolean): number[];
}

export interface MuseGraftRuleSpec {
  trigger: number[];
  draft: number[];
}

export interface MuseRenderedTurnBlock {
  endMsgIdx: number;
  text: string;
}

const MUSE_REASONING_STRENGTH_MAP: Record<string, number> = {
  off: 8,
  none: 8,
  minimal: 8,
  low: 8,
  medium: 32,
  high: 256,
  xhigh: 512,
  max: 512,
};

export const ATEM_OPEN = "<atem:function_calls>";
export const ATEM_INVOKE_OPEN = "<atem:invoke";

export function isMuseGlimmerArch(modelArch?: string | null): boolean {
  const a = (modelArch || "").toLowerCase();
  return a === "muse_glimmer" || a === "muse-glimmer" || a === "muse_glimmer_15_30b";
}

/**
 * Neutralizes special-token control sequences in caller-supplied text
 * matching Meta's `chat_template.jinja` `esc()` macro.
 */
export function escMuse(value: unknown): string {
  return String(value ?? "")
    .replace(/<\|/g, "< |")
    .replace(/<image>/g, "< image>")
    .replace(/<video>/g, "< video>");
}

export function escMuseHeader(value: unknown): string {
  return escMuse(value).replace(/\r/g, " ").replace(/\n/g, " ");
}

export function escMuseAttr(value: unknown): string {
  return escMuseHeader(value)
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

export function unescapeHtmlEntities(raw: string): string {
  return raw
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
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

function extractTextContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const out: string[] = [];
  for (const item of content) {
    if (!item || typeof item !== "object") continue;
    const t = (item as any).type;
    if (t === "text") {
      out.push(String((item as any).text ?? ""));
    } else if (t === "image" || t === "image_url" || t === "input_image") {
      out.push("[Image omitted: Arkuna is a text-only inference engine]");
    }
  }
  return out.join("\n");
}

function renderMuseFunctionSchemaLine(t: Tool): string {
  const desc = t.description ?? "";
  const rawParams =
    t.parameters && typeof t.parameters === "object" ? { ...(t.parameters as Record<string, unknown>) } : {};
  let paramJson: string;
  if (Object.keys(rawParams).length === 0) {
    paramJson = '{"type": "object", "properties": {}, "additionalProperties": false}';
  } else {
    if (!("additionalProperties" in rawParams)) {
      rawParams.additionalProperties = false;
    }
    paramJson = canonicalJson(rawParams);
  }
  return `\n{"name": ${escMuse(JSON.stringify(t.name))}, "description": ${escMuse(JSON.stringify(desc))}, "parameters": ${escMuse(paramJson)}}`;
}

function renderMuseToolDefs(tools: Tool[]): string {
  const lines: string[] = [
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
    'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n',
    "<atem:function_calls>\n",
    '<atem:invoke name="$FUNCTION_NAME">\n',
    '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n',
    "...\n",
    "</atem:invoke>\n",
    "</atem:function_calls>\n\n",
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
    "Here are the functions available in JSONSchema format:\n",
    '// Tool metadata\n{"name": "", "description": ""}\n// Function schemas',
  ];
  for (const t of tools) {
    lines.push(renderMuseFunctionSchemaLine(t));
  }
  lines.push(
    "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
    "to=example_tool_name_1.example_function_name_1\n\n",
    "<atem:function_calls>\n",
    '<atem:invoke name="example_tool_name_1.example_function_name_1">\n',
    '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n',
    "</atem:invoke>\n",
    "</atem:function_calls>\n\n",
    "to=example_tool_name_2.example_function_name_2\n\n",
    "<atem:function_calls>\n",
    '<atem:invoke name="example_tool_name_2.example_function_name_2">\n',
    '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n',
    '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n',
    "</atem:invoke>\n",
    "</atem:function_calls>\n\n",
    "Tool Use Constraints:\n",
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
  );
  return lines.join("");
}

function renderMuseValidRecipients(tools: Tool[]): string {
  const recipients: string[] = ['"self"', '"commentary"'];
  const lines: string[] = [
    "Use the appropriate recipient for each message:\n\n",
    '- "self": private reasoning and tool planning.\n',
    '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n',
  ];
  if (tools.length > 0) {
    const first = tools[0].name;
    recipients.push(`"${escMuseHeader(`[func_name] (e.g., ${first})`)}"`);
    lines.push('- "tool" or "[tool name]": the name of the tool to call.\n');
  }
  recipients.push('"user"');
  lines.push(
    '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n',
    `\n# Valid recipients: ${recipients.join(", ")}.`,
  );
  return lines.join("");
}

/**
 * Renders the Muse-Glimmer-1.5-30B BOS + system prefix matching Meta's `chat_template.jinja`.
 */
export function renderMusePrefixText(systemPrompt: string, tools: Tool[], thinking: string): string {
  const effortKey = (thinking || "high").toLowerCase();
  const strength = MUSE_REASONING_STRENGTH_MAP[effortKey] ?? 256;

  const instructions = systemPrompt
    .trim()
    .replace(/Reasoning effort/g, "Reasoning strength")
    .replace(/Reasoning Effort/g, "Reasoning Strength")
    .replace(/reasoning effort/g, "reasoning strength")
    .replace(/REASONING EFFORT/g, "REASONING STRENGTH");

  const sysParts: string[] = [
    "You are an open source large language model trained by Meta Superintelligence Labs",
    "Knowledge cutoff: 2026-02-28.",
  ];
  if (instructions) {
    sysParts.push(instructions);
  }
  if (tools.length > 0) {
    sysParts.push(renderMuseToolDefs(tools).trim());
  }
  if (!instructions.toLowerCase().includes("reasoning strength:")) {
    sysParts.push(`Reasoning strength: ${strength}.`);
  }
  sysParts.push(renderMuseValidRecipients(tools).trim());

  return `<|begin_of_text|><|start|>system<|message|>${sysParts.join("\n\n")}<|eot|>`;
}

export function serializeAtemToolCall(tc: ToolCall): string {
  const lines = [`<atem:function_calls>\n<atem:invoke name="${escMuseAttr(tc.name)}">\n`];
  const args = tc.arguments ?? {};
  for (const [k, v] of Object.entries(args)) {
    let valStr: string;
    if (typeof v === "boolean") {
      valStr = v ? "true" : "false";
    } else if (v === null || v === undefined) {
      valStr = "null";
    } else if (typeof v === "object") {
      valStr = escMuse(JSON.stringify(v));
    } else {
      valStr = escMuse(v);
    }
    lines.push(`<atem:parameter name="${escMuseAttr(k)}">${valStr}</atem:parameter>\n`);
  }
  lines.push("</atem:invoke>\n</atem:function_calls>");
  return lines.join("");
}

export function renderMuseAssistantPrompt(thinking: string, forceSelfPrefill = false): string {
  const thinkingOff = thinking === "off" || thinking === "none";
  if (thinkingOff) {
    return "<|start|>assistant to=self<|message|><|eom|><|start|>assistant";
  }
  if (forceSelfPrefill) {
    return "<|start|>assistant to=self<|message|>";
  }
  return "<|start|>assistant";
}

function buildToolCallIdMap(msgs: any[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const m of msgs) {
    if (m?.role === "assistant" && Array.isArray(m.content)) {
      for (const blk of m.content) {
        if (blk?.type === "toolCall" && typeof blk.id === "string" && typeof blk.name === "string") {
          map.set(blk.id, blk.name);
        }
      }
    }
  }
  return map;
}

export function renderMuseTurnBlocks(msgs: any[], startIdx: number): MuseRenderedTurnBlock[] {
  const callIdToName = buildToolCallIdMap(msgs);
  const blocks: MuseRenderedTurnBlock[] = [];
  for (let i = startIdx; i < msgs.length; i++) {
    const m = msgs[i];
    if (!m) continue;
    if (m.role === "user") {
      const content = extractTextContent(m.content);
      blocks.push({
        endMsgIdx: i + 1,
        text: `<|start|>user<|message|>${escMuse(content)}<|eot|>`,
      });
    } else if (m.role === "assistant") {
      const endToken = msgs[i + 1]?.role === "assistant" ? "<|eom|>" : "<|eot|>";
      let thinkTxt = "";
      const textParts: string[] = [];
      const tcs: ToolCall[] = [];
      if (Array.isArray(m.content)) {
        for (const blk of m.content) {
          if (blk.type === "thinking") thinkTxt += blk.thinking ?? "";
          else if (blk.type === "text") textParts.push(blk.text ?? "");
          else if (blk.type === "toolCall") tcs.push(blk as ToolCall);
        }
      } else if (typeof m.content === "string") {
        textParts.push(m.content);
      }

      const parts: string[] = [];
      if (thinkTxt.trim()) {
        parts.push(`<|start|>assistant to=self<|message|>${escMuse(thinkTxt.trim())}<|eom|>`);
      }
      const body = textParts.join("").trim();
      if (tcs.length > 0) {
        if (body) {
          parts.push(`<|start|>assistant to=commentary<|message|>${escMuse(body)}<|eom|>`);
        }
        tcs.forEach((tc, idx) => {
          const term = idx === tcs.length - 1 ? endToken : "<|eom|>";
          parts.push(
            `<|start|>assistant to=${escMuseHeader(tc.name)}<|message|>${serializeAtemToolCall(tc)}${term}`,
          );
        });
      } else if (body || !thinkTxt.trim()) {
        parts.push(`<|start|>assistant to=user<|message|>${escMuse(body)}<|eot|>`);
      }
      blocks.push({ endMsgIdx: i + 1, text: parts.join("") });
    } else if (m.role === "toolResult" || m.role === "tool") {
      const tname =
        String(m.toolName || m.name || (m.toolCallId ? callIdToName.get(String(m.toolCallId)) : "") || "tool");
      const content = extractTextContent(m.content);
      blocks.push({
        endMsgIdx: i + 1,
        text: `<|start|>tool ${escMuseHeader(tname)}<|message|><tool_output name="${escMuseAttr(tname)}">\n${escMuse(content)}\n</tool_output><|eot|>`,
      });
    }
  }
  return blocks;
}

function coerceAtemValue(raw: string, expectedType?: string): unknown {
  // Per Meta chat_template.jinja: spaces/newlines for string values are NOT stripped in ATEM parameters.
  if (expectedType === "string") return raw;
  const trimmed = raw.trim();
  if (expectedType === "integer") {
    const n = Number.parseInt(trimmed, 10);
    return Number.isNaN(n) ? raw : n;
  }
  if (expectedType === "number") {
    const n = Number(trimmed);
    return Number.isNaN(n) ? raw : n;
  }
  if (expectedType === "boolean") {
    if (trimmed.toLowerCase() === "true") return true;
    if (trimmed.toLowerCase() === "false") return false;
    return raw;
  }
  if (expectedType === "array" || expectedType === "object") {
    try {
      return JSON.parse(trimmed);
    } catch {
      return raw;
    }
  }
  if (
    (trimmed.startsWith("{") && trimmed.endsWith("}")) ||
    (trimmed.startsWith("[") && trimmed.endsWith("]"))
  ) {
    try {
      return JSON.parse(trimmed);
    } catch {
      return raw;
    }
  }
  return raw;
}

export function parseMuseAtemToolCalls(
  text: string,
  tools: Tool[],
  fallbackRecipient?: string,
): { content: string; toolCalls: ToolCall[] } {
  if (!text.includes(ATEM_INVOKE_OPEN)) {
    return { content: text, toolCalls: [] };
  }
  const schemaMap = new Map<string, Record<string, string>>();
  for (const t of tools) {
    const props = (t.parameters as any)?.properties;
    if (props && typeof props === "object") {
      const m: Record<string, string> = {};
      for (const [k, v] of Object.entries(props)) {
        if (v && typeof v === "object" && (v as any).type) {
          m[k] = String((v as any).type);
        }
      }
      schemaMap.set(t.name, m);
    }
  }

  const toolCalls: ToolCall[] = [];
  const outerRe =
    /(?:<atem:function_calls>\s*)?<atem:invoke\s+name="([^"]*)"\s*>([\s\S]*?)<\/atem:invoke>(?:\s*<\/atem:function_calls>)?/g;
  const paramRe = /<atem:parameter\s+name="([^"]*)"\s*>([\s\S]*?)<\/atem:parameter>/g;

  const remaining = text.replace(outerRe, (_full, rawName: string, body: string) => {
    const fnName = unescapeHtmlEntities(rawName).trim() || fallbackRecipient || "";
    if (!fnName) return _full;
    const types = schemaMap.get(fnName) ?? {};
    let trimmedBody = body;
    if (trimmedBody.startsWith("\n")) trimmedBody = trimmedBody.slice(1);
    const args: Record<string, unknown> = {};
    for (const pm of trimmedBody.matchAll(paramRe)) {
      const pName = unescapeHtmlEntities(pm[1]).trim();
      args[pName] = coerceAtemValue(pm[2], types[pName]);
    }
    toolCalls.push({
      type: "toolCall",
      id: `call_${crypto.randomBytes(6).toString("hex")}`,
      name: fnName,
      arguments: args,
    });
    return "";
  });

  return { content: remaining.replace(/<\/?atem:function_calls>/g, "").trim(), toolCalls };
}

export function buildMuseToolGraftRules(tok: MuseTokenizerLike, tools: Tool[]): MuseGraftRuleSpec[] {
  if (!tools.length) return [];
  const rules: MuseGraftRuleSpec[] = [];
  // Verify BPE boundary invariance (`>\n` / `">\n` merges in Muse o200k BPE):
  // `trigText` must neither merge leftward with `ctxBefore` nor rightward with `draftText`.
  const pushBoundarySafeRule = (ctxBefore: string, trigText: string, draftText: string, maxDraft = 15) => {
    const trig = tok.encode(trigText, true);
    if (trig.length < 1 || trig.length > 16) return;
    const beforeIds = tok.encode(ctxBefore + trigText, true);
    if (beforeIds.length < trig.length) return;
    for (let i = 0; i < trig.length; i++) {
      if (beforeIds[beforeIds.length - trig.length + i] !== trig[i]) return;
    }
    const fullIds = tok.encode(ctxBefore + trigText + draftText, true);
    if (fullIds.length <= beforeIds.length) return;
    for (let i = 0; i < beforeIds.length; i++) {
      if (fullIds[i] !== beforeIds[i]) return;
    }
    const draft = fullIds.slice(beforeIds.length, beforeIds.length + maxDraft);
    if (draft.length >= 3 && draft.length <= 15) {
      rules.push({ trigger: trig, draft });
    }
  };

  pushBoundarySafeRule("<|message|>", "<atem:function_calls>\n", '<atem:invoke name="');
  pushBoundarySafeRule("</atem:parameter>\n", "</atem:invoke>\n", "</atem:function_calls>");
  pushBoundarySafeRule("</atem:parameter>\n", "</atem:invoke>\n</", "atem:function_calls>");

  for (const t of tools.slice(0, 14)) {
    const hdrName = escMuseHeader(t.name);
    const attrName = escMuseAttr(t.name);
    pushBoundarySafeRule(
      "<|start|>assistant",
      ` to=${hdrName}<|message|>`,
      `<atem:function_calls>\n<atem:invoke name="${attrName}">\n`,
      15,
    );
    const schema = t.parameters as any;
    const req: string[] = Array.isArray(schema?.required) ? schema.required : [];
    const propKeys =
      schema?.properties && typeof schema.properties === "object" ? Object.keys(schema.properties) : [];
    const firstParam = req[0] || propKeys[0];
    if (firstParam) {
      const pAttr = escMuseAttr(firstParam);
      // Stop before closing `">` so multiline values starting with `\n` (`">\n` BPE merge) never mismatch.
      pushBoundarySafeRule(
        "<atem:function_calls>\n",
        `<atem:invoke name="${attrName}">\n`,
        `<atem:parameter name="${pAttr}`,
      );
      // Bonus-token shifted alignment when `<` was emitted as the bonus token of the header graft step:
      pushBoundarySafeRule(
        "<atem:function_calls>\n",
        `<atem:invoke name="${attrName}">\n<`,
        `atem:parameter name="${pAttr}`,
      );
    }
  }
  return rules;
}

export function buildMuseCompactionPrompt(lines: string[]): string {
  // Appended right onto slot1 (which ended on <|eot|>), forcing `to=user` to bypass `to=self` reasoning.
  return `<|start|>user<|message|>${escMuse(lines.join("\n"))}<|eot|><|start|>assistant to=user<|message|>`;
}

export interface MuseStreamCallbacks {
  hasTools: boolean;
  onThinkingDelta: (delta: string) => void;
  onThinkingClose: () => void;
  onTextDelta: (delta: string) => void;
}

/**
 * Streaming parser for Muse-Glimmer-1.5-30B multi-message assistant turns:
 *   `[<|start|>assistant] to=self<|message|>...<|eom|>` -> live thinking stream
 *   `<|start|>assistant to=commentary|user<|message|>...[<|eom|>]` -> live text stream
 *   `<|start|>assistant to=<tool><|message|><atem:function_calls>...</atem:function_calls>` -> buffered tool calls
 */
export class MuseStreamParser {
  private mode: "header" | "self" | "text" | "tool" = "header";
  private buf = "";
  private currentToolRecip = "";
  private toolSegments: Array<{ recipient: string; body: string }> = [];
  private emittedAnyText = false;
  private lastTextEndedWithNewline = true;
  private needSegmentBreak = false;

  constructor(
    private readonly cbs: MuseStreamCallbacks,
    initialSelfPrefilled = false,
  ) {
    if (initialSelfPrefilled) {
      this.mode = "self";
    }
  }

  private emitText(chunk: string): void {
    if (!chunk) return;
    if (this.needSegmentBreak && this.emittedAnyText) {
      const sep = this.lastTextEndedWithNewline ? "\n" : "\n\n";
      this.cbs.onTextDelta(sep);
      this.needSegmentBreak = false;
    }
    this.emittedAnyText = true;
    this.lastTextEndedWithNewline = chunk.endsWith("\n");
    this.cbs.onTextDelta(chunk);
  }

  feed(piece: string): void {
    if (!piece) return;
    this.buf += piece;

    while (this.buf.length > 0) {
      if (this.mode === "header") {
        // Strip leading turn/message boundary tokens before recipient header
        const stripped = this.buf.replace(/^(?:\s|<\|eom\|>|<\|eot\|>|<\|start\|>assistant)+/, "");
        if (stripped !== this.buf) {
          this.buf = stripped;
          if (!this.buf) return;
        }
        const msgIdx = this.buf.indexOf("<|message|>");
        if (msgIdx !== -1) {
          const hdr = this.buf.slice(0, msgIdx).trim();
          const rest = this.buf.slice(msgIdx + "<|message|>".length);
          this.buf = rest;
          const m = /^to=([^\s<]+)$/.exec(hdr) || /to=([^\s<]+)/.exec(hdr);
          const recip = m ? m[1].trim() : "user";
          if (recip === "self") {
            this.mode = "self";
          } else if (recip === "user" || recip === "commentary") {
            this.mode = "text";
            if (this.emittedAnyText) this.needSegmentBreak = true;
          } else {
            this.mode = "tool";
            this.currentToolRecip = recip;
          }
          continue;
        }
        // Fallback if model emits plain text directly without `to=...<|message|>` header
        const trimmed = this.buf.trimStart();
        if (
          trimmed.length > 32 &&
          !trimmed.startsWith("to=") &&
          !trimmed.startsWith("<|") &&
          !trimmed.startsWith("<")
        ) {
          this.mode = "text";
          continue;
        }
        return;
      }

      if (this.mode === "self") {
        const eomIdx = this.buf.indexOf("<|eom|>");
        const atemIdx = this.cbs.hasTools ? this.buf.indexOf(ATEM_OPEN) : -1;
        if (eomIdx !== -1 && (atemIdx === -1 || eomIdx <= atemIdx)) {
          const rPart = this.buf.slice(0, eomIdx);
          const rest = this.buf.slice(eomIdx + "<|eom|>".length);
          this.buf = rest;
          if (rPart) this.cbs.onThinkingDelta(rPart);
          this.cbs.onThinkingClose();
          this.mode = "header";
          continue;
        }
        if (atemIdx !== -1) {
          // Recovery: model emitted <atem:function_calls> inside to=self without <|eom|>
          const rPart = this.buf.slice(0, atemIdx);
          const rest = this.buf.slice(atemIdx);
          this.buf = rest;
          if (rPart) this.cbs.onThinkingDelta(rPart);
          this.cbs.onThinkingClose();
          this.mode = "tool";
          this.currentToolRecip = "";
          continue;
        }
        const hold = 24;
        if (this.buf.length > hold) {
          const emit = this.buf.slice(0, this.buf.length - hold);
          this.buf = this.buf.slice(this.buf.length - hold);
          this.cbs.onThinkingDelta(emit);
        }
        return;
      }

      if (this.mode === "text") {
        const eomIdx = this.buf.indexOf("<|eom|>");
        const atemOpenIdx = this.cbs.hasTools ? this.buf.indexOf(ATEM_OPEN) : -1;
        const atemInvIdx = this.cbs.hasTools ? this.buf.indexOf(ATEM_INVOKE_OPEN) : -1;
        let atemIdx = -1;
        if (atemOpenIdx !== -1 && atemInvIdx !== -1) atemIdx = Math.min(atemOpenIdx, atemInvIdx);
        else atemIdx = atemOpenIdx !== -1 ? atemOpenIdx : atemInvIdx;

        if (atemIdx !== -1 && (eomIdx === -1 || atemIdx < eomIdx)) {
          const before = this.buf.slice(0, atemIdx);
          const rest = this.buf.slice(atemIdx);
          this.buf = rest;
          if (before) this.emitText(before);
          this.mode = "tool";
          this.currentToolRecip = "";
          continue;
        }
        if (eomIdx !== -1) {
          const before = this.buf.slice(0, eomIdx);
          const rest = this.buf.slice(eomIdx + "<|eom|>".length);
          this.buf = rest;
          if (before) this.emitText(before);
          this.mode = "header";
          continue;
        }
        const hold = 24;
        if (this.buf.length > hold) {
          const emit = this.buf.slice(0, this.buf.length - hold);
          this.buf = this.buf.slice(this.buf.length - hold);
          this.emitText(emit);
        }
        return;
      }

      if (this.mode === "tool") {
        const eomIdx = this.buf.indexOf("<|eom|>");
        if (eomIdx !== -1) {
          const body = this.buf.slice(0, eomIdx);
          const rest = this.buf.slice(eomIdx + "<|eom|>".length);
          this.buf = rest;
          this.toolSegments.push({ recipient: this.currentToolRecip, body });
          this.currentToolRecip = "";
          this.mode = "header";
          continue;
        }
        return;
      }
    }
  }

  finish(tail: string, tools: Tool[]): { rawToolBuf: string; toolCalls: ToolCall[] } {
    if (tail) this.feed(tail);
    const rem = this.buf.replace(/(?:<\|eom\|>|<\|eot\|>|<\|end_of_text\|>)+$/g, "");
    this.buf = "";

    if (this.mode === "self") {
      if (rem) this.cbs.onThinkingDelta(rem);
      this.cbs.onThinkingClose();
    } else if (this.mode === "text") {
      if (this.cbs.hasTools && (rem.includes(ATEM_OPEN) || rem.includes(ATEM_INVOKE_OPEN))) {
        const idx = rem.includes(ATEM_OPEN) ? rem.indexOf(ATEM_OPEN) : rem.indexOf(ATEM_INVOKE_OPEN);
        if (idx > 0) this.emitText(rem.slice(0, idx));
        this.toolSegments.push({ recipient: "", body: rem.slice(idx) });
      } else if (rem) {
        this.emitText(rem);
      }
    } else if (this.mode === "tool") {
      if (rem.trim()) {
        this.toolSegments.push({ recipient: this.currentToolRecip, body: rem });
      }
    } else if (this.mode === "header" && rem.trim()) {
      this.emitText(rem);
    }

    const rawToolBuf = this.toolSegments.map((s) => s.body).join("\n");
    const allCalls: ToolCall[] = [];
    for (const seg of this.toolSegments) {
      const parsed = parseMuseAtemToolCalls(seg.body, tools, seg.recipient);
      if (parsed.content && parsed.toolCalls.length === 0 && !seg.body.includes("<atem:")) {
        this.emitText(parsed.content);
      }
      for (const tc of parsed.toolCalls) {
        allCalls.push(tc);
      }
    }
    return { rawToolBuf, toolCalls: allCalls };
  }
}
