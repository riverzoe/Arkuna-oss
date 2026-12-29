#!/usr/bin/env node
import { spawn, type ChildProcess } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { StringDecoder } from "node:string_decoder";
import { fileURLToPath } from "node:url";
import { ArkunaHfTokenizer, resolveTokenizerJsonPath } from "./hf-tokenizer.ts";
import {
  buildMuseToolGraftRules,
  isMuseGlimmerArch,
  MuseStreamParser,
  parseMuseAtemToolCalls,
  renderMuseAssistantPrompt,
  renderMusePrefixText,
  renderMuseTurnBlocks,
} from "./muse-glimmer-format.ts";

const EXT_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(EXT_DIR, "..");
const WEB_DIR = path.join(ROOT, "web");
const MAX_BODY_BYTES = 16 * 1024 * 1024;
const THINK_OPEN = "<think>";
const THINK_CLOSE = "</think>";
const TOOL_CALL_OPEN = "<tool_call>";

interface ServerInfo {
  modelArch: string;
  modelName: string;
  vocabSize: number;
  maxSeqLen: number;
  maxStateSlots: number;
  supportsMtp: boolean;
  hasDrafter: boolean;
  hybridSuffix: boolean;
  tpSize: number;
  supportsFork: boolean;
  maxFork: number;
}

interface CliArgs {
  host: string;
  port: number;
  socketPath: string;
  exePath: string;
  modelPath: string;
  tokenizerPath: string;
  arch: string;
  device: number;
  tp: number;
  devices: string;
  maxSeqLen: number;
  mtpPath: string;
  draftLen: number;
  noSlotCache: boolean;
  corsOrigin: string;
}

function parseCliArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    host: "127.0.0.1",
    port: 8096,
    socketPath: "",
    exePath: path.join(ROOT, "build", "arkuna_serve"),
    modelPath: process.env.ARKUNA_MODEL || "",
    tokenizerPath: process.env.ARKUNA_TOKENIZER_DIR || "",
    arch: process.env.ARKUNA_ARCH || "muse_glimmer",
    device: 0,
    tp: 0,
    devices: "",
    maxSeqLen: 131072,
    mtpPath: process.env.ARKUNA_MTP || "",
    draftLen: -1,
    noSlotCache: false,
    corsOrigin: "",
  };
  let deviceExplicit = false;
  let tpExplicit = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => (i + 1 < argv.length ? argv[++i] : "");
    switch (a) {
      case "-h":
      case "--help":
        console.log(
          "Usage: node --experimental-transform-types pi_extension/openai-server.ts [options]\n\n" +
          "Options:\n" +
          "  --host <addr>           Bind address [default: 127.0.0.1]\n" +
          "  --port <N>              HTTP port [default: 8096]\n" +
          "  --arch <name>           Model architecture (muse_glimmer) [default: muse_glimmer]\n" +
          "  --model <path>          Path to .r9700bin weights\n" +
          "  --tokenizer <path>      Path to tokenizer.json or directory\n" +
          "  --mtp <path>            Optional external drafter .safetensors\n" +
          "  --device <id>           Single-GPU HIP device index (implies --tp 1 unless --tp is set)\n" +
          "  --tp <N>                Tensor parallel degree (1 or 2)\n" +
          "  --devices <id0,id1>     Comma-separated HIP devices for TP>1\n" +
          "  --max-seq-len <N>       Maximum context length [default: 131072]\n" +
          "  --socket <path>         Attach to existing arkuna_serve UDS socket\n" +
          "  --exe <path>            Path to arkuna_serve binary\n" +
          "  --draft-len <N>         Speculative draft length\n" +
          "  --no-slot-cache         Disable slot0 prefix caching\n" +
          "  --cors-origin <origin>  Optional Access-Control-Allow-Origin header\n" +
          "  -h, --help              Show this help and exit",
        );
        process.exit(0);
      case "--host": args.host = next(); break;
      case "--port": args.port = Number.parseInt(next(), 10); break;
      case "--socket": args.socketPath = next(); break;
      case "--exe": args.exePath = path.resolve(next()); break;
      case "--model": args.modelPath = next(); break;
      case "--tokenizer": args.tokenizerPath = next(); break;
      case "--arch": args.arch = next(); break;
      case "--device": args.device = Number.parseInt(next(), 10); deviceExplicit = true; break;
      case "--tp": args.tp = Number.parseInt(next(), 10); tpExplicit = true; break;
      case "--devices": args.devices = next(); break;
      case "--max-seq-len": args.maxSeqLen = Number.parseInt(next(), 10); break;
      case "--mtp": args.mtpPath = next(); break;
      case "--draft-len": args.draftLen = Number.parseInt(next(), 10); break;
      case "--no-slot-cache": args.noSlotCache = true; break;
      case "--cors-origin": args.corsOrigin = next(); break;
      default:
        console.error(`[arkuna-openai] Unknown argument: ${a} (use --help)`);
        process.exit(2);
    }
  }
  const defaultModelDir =
    process.env.ARKUNA_MODEL_DIR ||
    (fs.existsSync(path.join(ROOT, "models")) ? path.join(ROOT, "models") : path.resolve(ROOT, "..", "models"));
  const pickExisting = (...rels: string[]): string => {
    for (const rel of rels) {
      const p = path.join(defaultModelDir, rel);
      if (fs.existsSync(p)) return p;
    }
    return path.join(defaultModelDir, rels[0]);
  };
  if (!args.modelPath) {
    args.modelPath = pickExisting("muse_glimmer_15_30b_q2_3bit.r9700bin", "muse_glimmer_15_30b_rocmfp4.r9700bin");
  }
  if (!args.mtpPath && !args.socketPath) {
    const p = path.join(defaultModelDir, "Muse-Glimmer-1.5-30B-assistant", "model.safetensors");
    if (fs.existsSync(p)) args.mtpPath = p;
  }
  if (args.tp <= 0) {
    if (deviceExplicit && !tpExplicit) {
      args.tp = 1;
    } else {
      args.tp = 2;
    }
  }
  if (args.draftLen < 0) {
    args.draftLen = args.tp >= 2 ? 11 : 7;
  }
  return args;
}

function resolveTokenizerForArch(arch: string, explicitPath?: string): ArkunaHfTokenizer {
  const candidates: string[] = [];
  if (explicitPath) candidates.push(explicitPath);
  const envModels = process.env.ARKUNA_MODEL_DIR || "";
  const parentModels = path.resolve(ROOT, "..", "models");
  candidates.push(
    process.env.ARKUNA_MUSE_TOKENIZER_DIR || "",
    process.env.ARKUNA_TOKENIZER_DIR || "",
    envModels ? path.join(envModels, "Muse-Glimmer-1.5-30B") : "",
    path.join(ROOT, "models/Muse-Glimmer-1.5-30B"),
    path.join(parentModels, "Muse-Glimmer-1.5-30B"),
    path.join(ROOT, "models/muse-glimmer-tokenizer"),
    path.join(ROOT, "models/tokenizer"),
  );
  for (const c of candidates) {
    if (!c) continue;
    try {
      const resolved = resolveTokenizerJsonPath(c);
      return new ArkunaHfTokenizer(resolved);
    } catch {
      // try next
    }
  }
  throw new Error(`Could not locate tokenizer.json for arch=${arch} (checked: ${candidates.filter(Boolean).join(", ")})`);
}

function parseKVLine(line: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const m of line.matchAll(/(\w+)=(?:"([^"]*)"|(\S+))/g)) {
    out[m[1]] = m[2] ?? m[3] ?? "";
  }
  return out;
}

function parseInfoLine(line: string): ServerInfo {
  const kv = parseKVLine(line);
  return {
    modelArch: kv.model_arch || "muse_glimmer",
    modelName: kv.model_name || "Arkuna",
    vocabSize: Number.parseInt(kv.vocab_size || "0", 10) || 0,
    maxSeqLen: Number.parseInt(kv.max_seq_len || "131072", 10) || 131072,
    maxStateSlots: Math.max(2, Number.parseInt(kv.max_state_slots || "8", 10) || 8),
    supportsMtp: kv.supports_mtp === "1",
    hasDrafter: kv.has_drafter === "1",
    hybridSuffix: kv.hybrid_suffix !== "0",
    tpSize: Math.max(1, Number.parseInt(kv.tp || "1", 10) || 1),
    supportsFork: kv.fork_decode === "1",
    maxFork: Math.max(0, Number.parseInt(kv.max_fork || "0", 10) || 0),
  };
}

class UdsClient {
  private sock: net.Socket | null = null;
  private buf = "";
  private queue: string[] = [];
  private waiter: ((line: string | null) => void) | null = null;
  private closed = false;

  constructor(private readonly socketPath: string) {}

  async connect(timeoutMs = 15000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (true) {
      try {
        await new Promise<void>((resolve, reject) => {
          const s = net.createConnection(this.socketPath);
          const onErr = (err: Error) => { s.destroy(); reject(err); };
          s.once("error", onErr);
          s.once("connect", () => {
            s.removeListener("error", onErr);
            this.sock = s;
            s.on("data", (chunk: Buffer) => {
              this.buf += chunk.toString("utf-8");
              let nl: number;
              while ((nl = this.buf.indexOf("\n")) !== -1) {
                const line = this.buf.slice(0, nl).replace(/\r$/, "");
                this.buf = this.buf.slice(nl + 1);
                if (this.waiter) {
                  const w = this.waiter;
                  this.waiter = null;
                  w(line);
                } else {
                  this.queue.push(line);
                }
              }
            });
            s.on("error", () => {});
            s.on("close", () => {
              this.closed = true;
              if (this.waiter) {
                const w = this.waiter;
                this.waiter = null;
                w(null);
              }
            });
            resolve();
          });
        });
        return;
      } catch (err) {
        if (Date.now() >= deadline) throw err;
        await new Promise((r) => setTimeout(r, 100));
      }
    }
  }

  send(line: string): void {
    if (!this.sock || this.closed) throw new Error("UDS disconnected");
    this.sock.write(line + "\n");
  }

  async readLine(): Promise<string | null> {
    if (this.queue.length > 0) return this.queue.shift()!;
    if (this.closed) return null;
    return await new Promise<string | null>((resolve) => { this.waiter = resolve; });
  }

  async cmdExpect(line: string, prefix: string): Promise<string> {
    this.send(line);
    while (true) {
      const resp = await this.readLine();
      if (resp === null) throw new Error(`Unexpected EOF waiting for ${prefix}`);
      if (resp.startsWith("ERR ")) throw new Error(resp.slice(4));
      if (resp.startsWith(prefix)) return resp;
    }
  }

  close(): void {
    this.closed = true;
    if (this.sock) {
      this.sock.destroy();
      this.sock = null;
    }
  }
}

function readIntFile(p: string): number | null {
  try {
    return Number.parseInt(fs.readFileSync(p, "utf-8").trim(), 10);
  } catch {
    return null;
  }
}

function collectGpuTelemetry(): any[] {
  const out: any[] = [];
  const drmDir = "/sys/class/drm";
  try {
    for (const name of fs.readdirSync(drmDir).sort()) {
      if (!/^card\d+$/.test(name)) continue;
      const dev = path.join(drmDir, name, "device");
      const vramTotal = readIntFile(path.join(dev, "mem_info_vram_total"));
      if (!vramTotal || vramTotal < 2 * 1024 * 1024 * 1024) continue;
      let hwmonDir = "";
      try {
        const hm = path.join(dev, "hwmon");
        const entries = fs.readdirSync(hm).filter((x) => x.startsWith("hwmon"));
        if (entries.length) hwmonDir = path.join(hm, entries[0]);
      } catch {}
      const tempMc = hwmonDir ? readIntFile(path.join(hwmonDir, "temp1_input")) : null;
      const powerUw = hwmonDir ? readIntFile(path.join(hwmonDir, "power1_average")) : null;
      const uevent = (() => {
        try { return fs.readFileSync(path.join(dev, "uevent"), "utf-8"); } catch { return ""; }
      })();
      const busM = uevent.match(/PCI_SLOT_NAME=(\S+)/);
      out.push({
        card: name,
        pci_bus: busM ? busM[1] : "",
        gpu_util: readIntFile(path.join(dev, "gpu_busy_percent")) ?? 0,
        umc_util: readIntFile(path.join(dev, "mem_busy_percent")) ?? 0,
        vram_used: readIntFile(path.join(dev, "mem_info_vram_used")) ?? 0,
        vram_total: vramTotal,
        temp_c: tempMc !== null ? Math.round(tempMc / 1000) : null,
        power_w: powerUw !== null ? Math.round(powerUw / 1e6) : null,
      });
    }
  } catch {}
  return out;
}

function normalizeTools(rawTools: any): Array<{ name: string; description: string; parameters: any }> {
  if (!Array.isArray(rawTools)) return [];
  const out: Array<{ name: string; description: string; parameters: any }> = [];
  for (const t of rawTools) {
    if (t?.type === "function" && t.function?.name) {
      out.push({
        name: String(t.function.name),
        description: String(t.function.description || ""),
        parameters: t.function.parameters || { type: "object", properties: {} },
      });
    } else if (t?.name) {
      out.push({
        name: String(t.name),
        description: String(t.description || ""),
        parameters: t.parameters || { type: "object", properties: {} },
      });
    }
  }
  return out;
}

function countImageBlocks(messages: any[]): number {
  let n = 0;
  for (const m of messages) {
    if (!Array.isArray(m?.content)) continue;
    for (const b of m.content) {
      if (b && typeof b === "object" && (b.type === "image_url" || b.type === "image" || b.type === "input_image")) {
        n++;
      }
    }
  }
  return n;
}

function extractText(content: any): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const out: string[] = [];
  for (const b of content) {
    if (typeof b === "string") {
      out.push(b);
    } else if (b && typeof b === "object") {
      if (b.type === "text") {
        out.push(String(b.text || ""));
      } else if (b.type === "image_url" || b.type === "image" || b.type === "input_image") {
        out.push("[Image omitted: Arkuna is a text-only inference engine]");
      }
    }
  }
  return out.join("\n");
}

function openaiToInternalMessages(messages: any[]): { systemPrompt: string; msgs: any[] } {
  const sysParts: string[] = [];
  const msgs: any[] = [];
  for (const m of messages) {
    const role = String(m?.role || "user");
    if (role === "system" || role === "developer") {
      sysParts.push(extractText(m.content));
      continue;
    }
    if (role === "assistant") {
      const blocks: any[] = [];
      if (m.reasoning_content) blocks.push({ type: "thinking", thinking: String(m.reasoning_content) });
      const txt = extractText(m.content);
      if (txt) blocks.push({ type: "text", text: txt });
      if (Array.isArray(m.tool_calls)) {
        for (const tc of m.tool_calls) {
          let parsedArgs: any = {};
          const rawArgs = tc?.function?.arguments ?? tc?.arguments ?? {};
          if (typeof rawArgs === "string") {
            try { parsedArgs = JSON.parse(rawArgs); } catch { parsedArgs = {}; }
          } else if (rawArgs && typeof rawArgs === "object") {
            parsedArgs = rawArgs;
          }
          blocks.push({
            type: "toolCall",
            id: tc?.id || `call_${crypto.randomBytes(6).toString("hex")}`,
            name: String(tc?.function?.name || tc?.name || ""),
            arguments: parsedArgs,
          });
        }
      }
      msgs.push({ role: "assistant", content: blocks.length ? blocks : [{ type: "text", text: "" }] });
    } else if (role === "tool") {
      msgs.push({
        role: "toolResult",
        toolCallId: String(m.tool_call_id || ""),
        toolName: String(m.name || ""),
        content: [{ type: "text", text: extractText(m.content) }],
      });
    } else {
      msgs.push({ role: "user", content: extractText(m.content) });
    }
  }
  return { systemPrompt: sysParts.join("\n\n"), msgs };
}

function trimStringStops(text: string, stops: string[]): { text: string; hit: boolean } {
  let bestIdx = -1;
  for (const s of stops) {
    if (!s) continue;
    const idx = text.indexOf(s);
    if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
      bestIdx = idx;
    }
  }
  if (bestIdx !== -1) return { text: text.slice(0, bestIdx), hit: true };
  return { text, hit: false };
}

interface SlotRecord {
  prefixHash: string;
  pos: number;
  lastUsed: number;
}

class ArkunaGateway {
  public info!: ServerInfo;
  public tokenizer!: ArkunaHfTokenizer;
  public readonly socketPath: string;
  private child: ChildProcess | null = null;
  private readonly ownSocket: boolean;
  private slots = new Map<number, SlotRecord>();
  private lruClock = 0;
  private readonly startedAt = Date.now() / 1000;
  private history: any[] = [];
  private totals = { requests: 0, promptTokens: 0, outputTokens: 0, cacheHits: 0 };
  private lastMetrics: any = {};
  private lastBench: any = null;
  private genMutex: Promise<void> = Promise.resolve();

  constructor(public readonly args: CliArgs) {
    this.ownSocket = !args.socketPath;
    this.socketPath = args.socketPath || `/tmp/arkuna_web_${process.pid}.sock`;
  }

  async init(): Promise<void> {
    this.tokenizer = resolveTokenizerForArch(this.args.arch, this.args.tokenizerPath);
    if (this.ownSocket || !fs.existsSync(this.socketPath)) {
      try { fs.unlinkSync(this.socketPath); } catch {}
      const sArgs = [
        "--arch", this.args.arch,
        "--model", this.args.modelPath,
        "--tokenizer", this.tokenizer.tokenizerJsonPath,
        "--max-seq-len", String(this.args.maxSeqLen),
        "--unix-socket", this.socketPath,
      ];
      if (this.args.mtpPath) sArgs.push("--mtp", this.args.mtpPath);
      if (this.args.tp > 1) sArgs.push("--tp", String(this.args.tp));
      else sArgs.push("--device", String(this.args.device));
      if (this.args.devices) sArgs.push("--devices", this.args.devices);

      const env: NodeJS.ProcessEnv = {
        ...process.env,
        ROCM_PATH: process.env.ROCM_PATH || "/opt/rocm",
        GPU_MAX_HW_QUEUES: process.env.GPU_MAX_HW_QUEUES || (this.args.tp > 1 ? "2" : "1"),
        HIP_FORCE_DEV_KERNARG: process.env.HIP_FORCE_DEV_KERNARG || "1",
        HSA_NO_SCRATCH_RECLAIM: process.env.HSA_NO_SCRATCH_RECLAIM || "1",
        ...(this.args.tp > 1 ? { HSA_FORCE_FINE_GRAIN_PCIE: process.env.HSA_FORCE_FINE_GRAIN_PCIE || "1" } : {}),
      };
      delete env.HSA_OVERRIDE_GFX_VERSION;

      console.log(`[arkuna] Spawning: ${this.args.exePath} ${sArgs.join(" ")}`);
      this.child = spawn(this.args.exePath, sArgs, { env, stdio: ["ignore", "pipe", "pipe"] });
      this.child.stderr?.on("data", (d) => process.stderr.write(d));
      await new Promise<void>((resolve, reject) => {
        let out = "";
        this.child!.stdout?.on("data", (d) => {
          const s = d.toString("utf-8");
          out += s;
          process.stdout.write(s);
          if (out.includes("READY ")) resolve();
        });
        this.child!.once("exit", (code) => reject(new Error(`arkuna_serve exited early (code=${code})`)));
      });
    }

    const client = new UdsClient(this.socketPath);
    await client.connect();
    try {
      const infoLine = await client.cmdExpect("INFO", "INFO ");
      this.info = parseInfoLine(infoLine);
    } finally {
      client.close();
    }
    if (this.info.modelArch !== this.args.arch) {
      this.tokenizer = resolveTokenizerForArch(this.info.modelArch, this.args.tokenizerPath);
    }
    console.log(
      `[arkuna] Ready: arch=${this.info.modelArch} model=${this.info.modelName} tp=${this.info.tpSize} ` +
      `max_seq=${this.info.maxSeqLen} drafter=${this.info.hasDrafter} tok=${this.tokenizer.tokenizerJsonPath}`,
    );
  }

  async shutdown(): Promise<void> {
    if (this.child && this.child.exitCode === null) {
      this.child.kill("SIGTERM");
      await new Promise((r) => this.child!.once("exit", r));
      if (this.ownSocket) {
        try { fs.unlinkSync(this.socketPath); } catch {}
      }
    }
  }

  getMetrics(): any {
    const gpus = collectGpuTelemetry();
    const primary = gpus[0] || {};
    return {
      model: this.info.modelName,
      arch: this.info.modelArch,
      tp_size: this.info.tpSize,
      max_seq_len: this.info.maxSeqLen,
      uptime_s: Math.round(Date.now() / 1000 - this.startedAt),
      totals: this.totals,
      latest: this.lastMetrics,
      history: this.history.slice(-20),
      benchmark: this.lastBench,
      gpus,
      hardware: {
        gpu_util: primary.gpu_util ?? 0,
        umc_util: primary.umc_util ?? 0,
        vram_used: primary.vram_used ?? 0,
        vram_total: primary.vram_total ?? 0,
        temp_c: primary.temp_c ?? 0,
        power_w: primary.power_w ?? 0,
        cpu_cores: os.cpus().length,
        mem_total: os.totalmem(),
        mem_free: os.freemem(),
      },
    };
  }

  renderChat(messages: any[], tools: any[], thinking: string): { prefixIds: number[]; suffixIds: number[]; isMuse: boolean; toolsNorm: any[] } {
    const toolsNorm = normalizeTools(tools);
    void isMuseGlimmerArch;
    const { systemPrompt, msgs } = openaiToInternalMessages(messages);
    const prefixText = renderMusePrefixText(systemPrompt, toolsNorm as any, thinking);
    const blocks = renderMuseTurnBlocks(msgs, 0);
    const suffixText = blocks.map((b) => b.text).join("") + renderMuseAssistantPrompt(thinking, false);
    const prefixIds = prefixText ? this.tokenizer.encode(prefixText, true) : [];
    const suffixIds = suffixText ? this.tokenizer.encode(suffixText, true) : [];
    return { prefixIds, suffixIds, isMuse: true, toolsNorm };
  }

  private async acquireSlot0(client: UdsClient, prefixIds: number[]): Promise<boolean> {
    if (this.args.noSlotCache || prefixIds.length < 32) return false;
    const h = crypto.createHash("sha256").update(prefixIds.join(",")).digest("hex");
    const rec = this.slots.get(0);
    if (rec && rec.prefixHash === h) {
      rec.lastUsed = ++this.lruClock;
      return true;
    }
    const saveResp = await client.cmdExpect(
      `SAVE_SLOT 0 ${Math.min(this.args.draftLen, 3)} -1 ${prefixIds.length} ${prefixIds.join(" ")}`,
      "SLOT_SAVED ",
    );
    const kv = parseKVLine(saveResp);
    this.slots.set(0, { prefixHash: h, pos: Number.parseInt(kv.tokens || String(prefixIds.length), 10), lastUsed: ++this.lruClock });
    return true;
  }

  async runBench(steps: number): Promise<any> {
    const client = new UdsClient(this.socketPath);
    await client.connect();
    try {
      client.send(`BENCH ${Math.max(16, Math.min(512, steps || 128))}`);
      while (true) {
        const line = await client.readLine();
        if (line === null) throw new Error("EOF during BENCH");
        if (line.startsWith("BENCH_DONE ")) {
          const parsed = JSON.parse(line.slice("BENCH_DONE ".length));
          this.lastBench = parsed;
          return parsed;
        }
      }
    } finally {
      client.close();
    }
  }

  async runForkGenerate(opts: {
    prefixIds: number[];
    suffixIds: number[];
    branches: number;
    maxNew: number;
    temperature: number;
    topK: number;
    topP: number;
    minP: number;
    seed: number;
    repPen: number;
    freqPen: number;
    presPen: number;
    stopStrings: string[];
    signal?: AbortSignal;
  }): Promise<{ branchTokens: number[][]; finishes: string[]; meta: any }> {
    let release!: () => void;
    const prev = this.genMutex;
    this.genMutex = new Promise<void>((r) => { release = r; });
    await prev;

    const client = new UdsClient(this.socketPath);
    const onAbort = () => client.close();
    opts.signal?.addEventListener("abort", onAbort, { once: true });
    try {
      await client.connect();
      await client.cmdExpect(
        `SET_SAMPLING ${opts.temperature} ${opts.topK} ${opts.topP} ${opts.seed} 0.0 ${opts.minP} ${opts.repPen} ${opts.freqPen} ${opts.presPen}`,
        "SAMPLING_SET ",
      );
      await client.cmdExpect("SET_LOGPROBS 0", "LOGPROBS_SET ");
      await client.cmdExpect("SET_SAVE_SLOT -1", "SAVE_SLOT_SET ");
      await client.cmdExpect("CLEAR_STOPS", "STOPS_CLEARED");
      for (const s of opts.stopStrings.slice(0, 16)) {
        if (!s) continue;
        const toks = this.tokenizer.encode(s, true);
        if (toks.length > 0 && toks.length <= 32) {
          await client.cmdExpect(`ADD_STOP_SEQ ${toks.length} ${toks.join(" ")}`, "STOP_SEQ_ADDED ");
        }
      }
      await client.cmdExpect("CLEAR_GRAFT_RULES", "GRAFT_RULES_CLEARED");
      await client.cmdExpect("SET_REASONING_BUDGET 0 -1", "REASONING_BUDGET_SET ");
      await client.cmdExpect("CLEAR_GRAMMAR", "GRAMMAR_CLEARED");

      let useSlot0 = false;
      try {
        useSlot0 = opts.suffixIds.length > 0 && (await this.acquireSlot0(client, opts.prefixIds));
      } catch {
        useSlot0 = false;
      }

      if (useSlot0) {
        client.send(`FORK_GEN_FROM_SLOT 0 ${opts.branches} ${opts.maxNew} ${opts.suffixIds.length} ${opts.suffixIds.join(" ")}`);
      } else {
        const full = opts.prefixIds.concat(opts.suffixIds);
        client.send(`FORK_GEN ${opts.branches} ${opts.maxNew} ${full.length} ${full.join(" ")}`);
      }

      const branchTokens: number[][] = Array.from({ length: opts.branches }, () => []);
      while (true) {
        const line = await client.readLine();
        if (line === null) throw new Error("Arkuna UDS closed during FORK_GEN");
        if (line.startsWith("FTOK ")) {
          const sp = line.split(" ");
          const b = Number.parseInt(sp[1], 10);
          const tid = Number.parseInt(sp[2], 10);
          if (b >= 0 && b < opts.branches) branchTokens[b].push(tid);
        } else if (line.startsWith("PP ")) {
          continue;
        } else if (line.startsWith("FORK_DONE ")) {
          const kv = parseKVLine(line);
          const meta = {
            fork_branches: Number.parseInt(kv.branches || String(opts.branches), 10) || opts.branches,
            prompt_tokens: Number.parseInt(kv.prompt_tokens || "0", 10) || 0,
            total_tokens: Number.parseInt(kv.total_tokens || "0", 10) || 0,
            steps: Number.parseInt(kv.steps || "0", 10) || 0,
            prefill_ms: Number.parseFloat(kv.prefill_ms || "0") || 0,
            decode_ms: Number.parseFloat(kv.decode_ms || "0") || 0,
            total_tok_s: Number.parseFloat(kv.total_tok_s || "0") || 0,
            finish: kv.finish || "stop",
          };
          const finishes = (kv.finishes || "").split(",");
          this.totals.requests += 1;
          this.totals.promptTokens += meta.prompt_tokens;
          this.totals.outputTokens += meta.total_tokens;
          if (useSlot0) this.totals.cacheHits += 1;
          this.lastMetrics = meta;
          return { branchTokens, finishes, meta };
        } else if (line.startsWith("ERR ")) {
          throw new Error(line);
        }
      }
    } finally {
      opts.signal?.removeEventListener("abort", onAbort);
      client.close();
      release();
    }
  }

  async *streamGenerate(opts: {
    prefixIds: number[];
    suffixIds: number[];
    maxNew: number;
    draftLen: number;
    temperature: number;
    topK: number;
    topP: number;
    minP: number;
    seed: number;
    repPen: number;
    freqPen: number;
    presPen: number;
    stopStrings: string[];
    wantLogprobs: boolean;
    graftRules: Array<{ trigger: number[]; draft: number[] }>;
    responseFormat?: any;
    grammarTriggerIds?: number[];
    reasoningBudget?: { budget: number; closeTok: number; injectIds: number[]; openIds?: number[] };
    signal?: AbortSignal;
  }): AsyncGenerator<{ type: "token"; tokId: number; stepAcc: number; logprob?: number } | { type: "done"; meta: any }> {
    let release!: () => void;
    const prev = this.genMutex;
    this.genMutex = new Promise<void>((r) => { release = r; });
    await prev;

    const client = new UdsClient(this.socketPath);
    const onAbort = () => client.close();
    opts.signal?.addEventListener("abort", onAbort, { once: true });
    try {
      await client.connect();
      await client.cmdExpect(
        `SET_SAMPLING ${opts.temperature} ${opts.topK} ${opts.topP} ${opts.seed} 0.0 ${opts.minP} ${opts.repPen} ${opts.freqPen} ${opts.presPen}`,
        "SAMPLING_SET ",
      );
      await client.cmdExpect(`SET_LOGPROBS ${opts.wantLogprobs ? 1 : 0}`, "LOGPROBS_SET ");
      await client.cmdExpect("SET_SAVE_SLOT -1", "SAVE_SLOT_SET ");
      await client.cmdExpect("CLEAR_STOPS", "STOPS_CLEARED");
      for (const s of opts.stopStrings.slice(0, 16)) {
        if (!s) continue;
        const toks = this.tokenizer.encode(s, true);
        if (toks.length > 0 && toks.length <= 32) {
          await client.cmdExpect(`ADD_STOP_SEQ ${toks.length} ${toks.join(" ")}`, "STOP_SEQ_ADDED ");
        }
      }
      await client.cmdExpect("CLEAR_GRAFT_RULES", "GRAFT_RULES_CLEARED");
      for (const r of opts.graftRules.slice(0, 64)) {
        await client.cmdExpect(
          `ADD_GRAFT_RULE ${r.trigger.length} ${r.draft.length} ${r.trigger.join(" ")} ${r.draft.join(" ")}`,
          "GRAFT_RULE_ADDED ",
        );
      }
      // Response-format grammar hook
      if (opts.reasoningBudget && opts.reasoningBudget.budget > 0 && opts.reasoningBudget.closeTok >= 0) {
        const rb = opts.reasoningBudget;
        const openPart = rb.openIds && rb.openIds.length > 0 ? ` OPEN ${rb.openIds.join(" ")}` : "";
        await client.cmdExpect(
          `SET_REASONING_BUDGET ${rb.budget} ${rb.closeTok} ${rb.injectIds.join(" ")}${openPart}`,
          "REASONING_BUDGET_SET ",
        );
      } else {
        await client.cmdExpect("SET_REASONING_BUDGET 0 -1", "REASONING_BUDGET_SET ");
      }
      if (opts.responseFormat && (opts.responseFormat.type === "json_object" || opts.responseFormat.type === "json_schema")) {
        if (opts.grammarTriggerIds && opts.grammarTriggerIds.length > 0) {
          await client.cmdExpect(
            `SET_GRAMMAR_TRIGGER ${opts.grammarTriggerIds.length} ${opts.grammarTriggerIds.join(" ")}`,
            "GRAMMAR_TRIGGER_SET ",
          );
        } else {
          await client.cmdExpect("SET_GRAMMAR_TRIGGER 0", "GRAMMAR_TRIGGER_SET ");
        }
        const gCmd =
          opts.responseFormat.type === "json_object"
            ? "SET_GRAMMAR json_object"
            : `SET_GRAMMAR json_schema ${JSON.stringify(opts.responseFormat.json_schema?.schema || { type: "object" })}`;
        await client.cmdExpect(gCmd, "GRAMMAR_SET ");
      } else {
        await client.cmdExpect("CLEAR_GRAMMAR", "GRAMMAR_CLEARED");
      }

      let useSlot0 = false;
      try {
        useSlot0 = await this.acquireSlot0(client, opts.prefixIds);
      } catch {
        useSlot0 = false;
      }
      if (useSlot0) {
        this.totals.cacheHits++;
        client.send(`GEN_FROM_SLOT 0 ${opts.draftLen} ${opts.maxNew} ${opts.suffixIds.length} ${opts.suffixIds.join(" ")}`);
      } else {
        const allIds = opts.prefixIds.concat(opts.suffixIds);
        client.send(`GEN ${opts.draftLen} ${opts.maxNew} ${allIds.length} ${allIds.join(" ")}`);
      }

      while (true) {
        const line = await client.readLine();
        if (line === null) break;
        if (line.startsWith("PP ")) continue;
        if (line.startsWith("ERR ")) throw new Error(line.slice(4));
        if (line.startsWith("T ")) {
          const parts = line.split(" ");
          const tokId = Number.parseInt(parts[1], 10);
          const stepAcc = Number.parseInt(parts[2] || "1", 10);
          const logprob = opts.wantLogprobs && parts.length >= 4 ? Number.parseFloat(parts[3]) : undefined;
          yield { type: "token", tokId, stepAcc, logprob };
        } else if (line.startsWith("DONE ")) {
          const kv = parseKVLine(line);
          const meta = {
            prompt_tokens: Number.parseInt(kv.prompt_tokens || "0", 10),
            cached_tokens: Number.parseInt(kv.cached_tokens || "0", 10),
            output_tokens: Number.parseInt(kv.output_tokens || "0", 10),
            decode_tokens: Number.parseInt(kv.decode_tokens || "0", 10),
            prefill_ms: Number.parseFloat(kv.prefill_ms || "0"),
            decode_ms: Number.parseFloat(kv.decode_ms || "0"),
            prefill_tok_s: Number.parseFloat(kv.prefill_tok_s || "0"),
            decode_tok_s: Number.parseFloat(kv.decode_tok_s || "0"),
            spec_steps: Number.parseInt(kv.spec_steps || "0", 10),
            suffix_steps: Number.parseInt(kv.suffix_steps || "0", 10),
            graft_steps: Number.parseInt(kv.graft_steps || "0", 10),
            avg_accept: Number.parseFloat(kv.avg_accept || "1"),
            draft_len: Number.parseInt(kv.draft_len || "0", 10),
            think_tokens: Number.parseInt(kv.think_tokens || "0", 10),
            think_splice: kv.think_splice || "none",
            finish: kv.finish || "stop",
          };
          this.totals.requests++;
          this.totals.promptTokens += meta.prompt_tokens;
          this.totals.outputTokens += meta.output_tokens;
          this.lastMetrics = meta;
          this.history.push({ ts: Date.now(), ...meta });
          if (this.history.length > 50) this.history.shift();
          yield { type: "done", meta };
          break;
        }
      }
    } finally {
      opts.signal?.removeEventListener("abort", onAbort);
      client.close();
      release();
    }
  }
}

function sendJson(res: http.ServerResponse, code: number, payload: any, corsOrigin: string): void {
  const data = Buffer.from(JSON.stringify(payload), "utf-8");
  const headers: Record<string, string | number> = {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": data.length,
    "Cache-Control": "no-store",
  };
  if (corsOrigin) headers["Access-Control-Allow-Origin"] = corsOrigin;
  res.writeHead(code, headers);
  res.end(data);
}

function sendFile(res: http.ServerResponse, filePath: string): void {
  if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    res.writeHead(404); res.end("Not found"); return;
  }
  const ext = path.extname(filePath).toLowerCase();
  const ctype =
    ext === ".html" ? "text/html; charset=utf-8" :
    ext === ".css" ? "text/css; charset=utf-8" :
    ext === ".js" ? "application/javascript; charset=utf-8" :
    ext === ".svg" ? "image/svg+xml" :
    ext === ".woff2" ? "font/woff2" :
    ext === ".json" ? "application/json" :
    "application/octet-stream";
  const data = fs.readFileSync(filePath);
  res.writeHead(200, { "Content-Type": ctype, "Content-Length": data.length, "Cache-Control": "no-cache" });
  res.end(data);
}

function httpBadRequest(message: string): Error {
  return Object.assign(new Error(message), { status: 400 });
}

function parsePositiveIntField(raw: unknown, fallback: number, name: string): number {
  if (raw === undefined || raw === null) return fallback;
  if (typeof raw !== "number" || !Number.isFinite(raw) || raw < 1) {
    throw httpBadRequest(`${name} must be a positive finite number`);
  }
  return Math.trunc(raw);
}

async function readJsonBody(req: http.IncomingMessage): Promise<any> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const b = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += b.length;
    if (total > MAX_BODY_BYTES) throw Object.assign(new Error("Payload too large"), { status: 413 });
    chunks.push(b);
  }
  const raw = Buffer.concat(chunks).toString("utf-8").trim();
  if (!raw) return {};
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err: any) {
    throw httpBadRequest(`Invalid JSON body: ${err?.message || err}`);
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw httpBadRequest("Request body must be a JSON object");
  }
  return parsed;
}

function parseSamplingFromBody(body: any, defaultDraftLen: number) {
  const parseFiniteNum = (raw: unknown, fallback: number, name: string): number => {
    if (raw === undefined || raw === null) return fallback;
    if (typeof raw !== "number" || !Number.isFinite(raw)) {
      throw httpBadRequest(`${name} must be a finite number`);
    }
    return raw;
  };
  const temperature = parseFiniteNum(body.temperature, 0.0, "temperature");
  const topKRaw = parseFiniteNum(body.top_k, temperature > 0 ? 0 : 1, "top_k");
  if (topKRaw < 0) throw httpBadRequest("top_k must be >= 0");
  const topK = Math.trunc(topKRaw);
  const topP = parseFiniteNum(body.top_p, 0.95, "top_p");
  const minP = parseFiniteNum(body.min_p, 0.0, "min_p");
  const seedRaw = parseFiniteNum(body.seed, 42, "seed");
  const seed = Math.max(0, Math.floor(seedRaw));
  const repPen = parseFiniteNum(body.repetition_penalty, 1.0, "repetition_penalty");
  const freqPen = parseFiniteNum(body.frequency_penalty, 0.0, "frequency_penalty");
  const presPen = parseFiniteNum(body.presence_penalty, 0.0, "presence_penalty");
  const draftLenRaw = parseFiniteNum(body.draft_len, defaultDraftLen, "draft_len");
  const draftLen = Math.max(0, Math.min(15, Math.floor(draftLenRaw)));
  const stopStrings: string[] = Array.isArray(body.stop)
    ? body.stop.filter((x: any) => typeof x === "string")
    : typeof body.stop === "string"
      ? [body.stop]
      : [];
  const wantLogprobs = Boolean(body.logprobs);
  return { temperature, topK, topP, minP, seed, repPen, freqPen, presPen, draftLen, stopStrings, wantLogprobs };
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2));
  const gw = new ArkunaGateway(args);
  await gw.init();

  const server = http.createServer(async (req, res) => {
    const cors = args.corsOrigin;
    try {
      let parsedUrl: URL;
      try {
        parsedUrl = new URL(req.url || "/", "http://localhost");
      } catch {
        sendJson(res, 400, { error: { type: "invalid_request_error", message: "Invalid request URL" } }, cors);
        return;
      }
      const p = parsedUrl.pathname;
      if (req.method === "OPTIONS") {
        const h: Record<string, string | number> = {
          "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type, Authorization",
          "Content-Length": 0,
        };
        if (cors) h["Access-Control-Allow-Origin"] = cors;
        res.writeHead(204, h);
        res.end();
        return;
      }

      if (req.method === "GET") {
        if (p === "/" || p === "/index.html") {
          const idxPath = path.join(WEB_DIR, "index.html");
          if (fs.existsSync(idxPath)) {
            sendFile(res, idxPath);
          } else {
            sendJson(res, 200, {
              name: "Arkuna OpenAI-Compatible Inference Server",
              status: "ok",
              model: gw.info.modelName,
              arch: gw.info.modelArch,
              endpoints: ["/health", "/metrics", "/v1/models", "/v1/chat/completions", "/v1/completions", "/v1/tokenize", "/v1/detokenize"],
            }, cors);
          }
          return;
        }
        if (p.startsWith("/web/") || p.startsWith("/fonts/")) {
          const rel = p.startsWith("/web/") ? p.slice(5) : p.slice(1);
          const target = path.resolve(WEB_DIR, rel);
          if (!target.startsWith(path.resolve(WEB_DIR) + path.sep)) {
            sendJson(res, 403, { error: { message: "Forbidden" } }, cors);
            return;
          }
          sendFile(res, target);
          return;
        }
        if (p === "/health") {
          sendJson(res, 200, {
            status: "ok",
            model: gw.info.modelName,
            arch: gw.info.modelArch,
            tp: gw.info.tpSize,
            max_context: gw.info.maxSeqLen,
            drafter: gw.info.hasDrafter,
          }, cors);
          return;
        }
        if (p === "/v1/models" || p === "/models") {
          sendJson(res, 200, {
            object: "list",
            data: [{
              id: gw.info.modelName,
              object: "model",
              created: Math.floor(Date.now() / 1000),
              owned_by: "arkuna-gfx1201",
            }],
          }, cors);
          return;
        }
        if (p === "/metrics") {
          sendJson(res, 200, gw.getMetrics(), cors);
          return;
        }
        sendJson(res, 404, { error: { message: `Unknown GET endpoint ${p}` } }, cors);
        return;
      }

      if (req.method === "POST") {
        const body = await readJsonBody(req);

        if (p === "/bench") {
          const result = await gw.runBench(Number(body.steps || 128));
          sendJson(res, 200, result, cors);
          return;
        }

        if (p === "/v1/tokenize") {
          let toks: number[] = [];
          if (typeof body.text === "string") {
            toks = gw.tokenizer.encode(body.text, body.parse_special !== false);
          } else if (Array.isArray(body.messages)) {
            const rc = gw.renderChat(body.messages, body.tools || [], String(body.reasoning_effort || "medium"));
            toks = rc.prefixIds.concat(rc.suffixIds);
          } else {
            sendJson(res, 400, { error: { message: "text or messages is required" } }, cors);
            return;
          }
          sendJson(res, 200, { tokens: toks, count: toks.length }, cors);
          return;
        }

        if (p === "/v1/detokenize") {
          const toks = Array.isArray(body.tokens) ? body.tokens.map((x: any) => Number(x)) : [];
          sendJson(res, 200, { text: gw.tokenizer.decode(toks) }, cors);
          return;
        }

        if (p === "/v1/completions") {
          const promptText = typeof body.prompt === "string" ? body.prompt : Array.isArray(body.prompt) ? String(body.prompt[0] ?? "") : "";
          const promptIds = gw.tokenizer.encode(promptText, true);
          const maxNew = parsePositiveIntField(body.max_tokens, 256, "max_tokens");
          const stream = Boolean(body.stream);
          const samp = parseSamplingFromBody(body, args.draftLen);
          const ac = new AbortController();
          res.on("close", () => { if (!res.writableEnded) ac.abort(); });
          const id = `cmpl-${crypto.randomBytes(5).toString("hex")}`;
          const dec = new StringDecoder("utf-8");

          if (!stream) {
            let full = "";
            let meta: any = {};
            const lpItems: any[] = [];
            for await (const ev of gw.streamGenerate({
              prefixIds: [],
              suffixIds: promptIds,
              maxNew,
              ...samp,
              graftRules: [],
              responseFormat: body.response_format,
              signal: ac.signal,
            })) {
              if (ev.type === "token") {
                const piece = dec.write(gw.tokenizer.tokenBytes(ev.tokId));
                full += piece;
                if (samp.wantLogprobs) lpItems.push({ token: piece, id: ev.tokId, logprob: ev.logprob ?? 0 });
              } else {
                full += dec.end();
                meta = ev.meta;
              }
            }
            const trimmed = trimStringStops(full, samp.stopStrings);
            const finish = trimmed.hit ? "stop" : (meta.finish || "stop");
            const choice: any = { index: 0, text: trimmed.text, finish_reason: finish };
            if (samp.wantLogprobs) choice.logprobs = { tokens: lpItems.map((x) => x.token), token_logprobs: lpItems.map((x) => x.logprob) };
            sendJson(res, 200, {
              id,
              object: "text_completion",
              created: Math.floor(Date.now() / 1000),
              model: gw.info.modelName,
              choices: [choice],
              usage: {
                prompt_tokens: meta.prompt_tokens || promptIds.length,
                completion_tokens: meta.output_tokens || 0,
                total_tokens: (meta.prompt_tokens || promptIds.length) + (meta.output_tokens || 0),
              },
              arkuna_metrics: meta,
            }, cors);
            return;
          }

          res.writeHead(200, {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "close",
            ...(cors ? { "Access-Control-Allow-Origin": cors } : {}),
          });
          const sse = (obj: any) => res.write(`data: ${JSON.stringify(obj)}\n\n`);
          let meta: any = {};
          for await (const ev of gw.streamGenerate({
            prefixIds: [],
            suffixIds: promptIds,
            maxNew,
            ...samp,
            graftRules: [],
            responseFormat: body.response_format,
            signal: ac.signal,
          })) {
            if (ev.type === "token") {
              const piece = dec.write(gw.tokenizer.tokenBytes(ev.tokId));
              if (piece) {
                const c: any = { index: 0, text: piece, finish_reason: null };
                if (samp.wantLogprobs) c.logprobs = { tokens: [piece], token_logprobs: [ev.logprob ?? 0] };
                sse({ id, object: "text_completion", created: Math.floor(Date.now() / 1000), model: gw.info.modelName, choices: [c] });
              }
            } else {
              const tail = dec.end();
              if (tail) sse({ id, object: "text_completion", created: Math.floor(Date.now() / 1000), model: gw.info.modelName, choices: [{ index: 0, text: tail, finish_reason: null }] });
              meta = ev.meta;
            }
          }
          sse({
            id, object: "text_completion", created: Math.floor(Date.now() / 1000), model: gw.info.modelName,
            choices: [{ index: 0, text: "", finish_reason: meta.finish || "stop" }],
            ...(body.stream_options?.include_usage ? {
              usage: {
                prompt_tokens: meta.prompt_tokens || promptIds.length,
                completion_tokens: meta.output_tokens || 0,
                total_tokens: (meta.prompt_tokens || promptIds.length) + (meta.output_tokens || 0),
              },
            } : {}),
            arkuna_metrics: meta,
          });
          res.write("data: [DONE]\n\n");
          res.end();
          return;
        }

        if (p === "/v1/chat/completions") {
          const messages = Array.isArray(body.messages) ? body.messages : [];
          if (messages.length === 0) {
            sendJson(res, 400, { error: { type: "invalid_request_error", message: "messages is required" } }, cors);
            return;
          }
          if (messages.some((m: any) => !m || typeof m !== "object" || Array.isArray(m))) {
            sendJson(res, 400, { error: { type: "invalid_request_error", message: "each entry in messages must be an object" } }, cors);
            return;
          }
          const imgCount = countImageBlocks(messages);
          if (imgCount > 0 && process.env.ARKUNA_ALLOW_IMAGE_OMIT !== "1") {
            sendJson(
              res,
              400,
              {
                error: {
                  type: "invalid_request_error",
                  code: "unsupported_image_input",
                  message:
                    `Arkuna is a text-only inference engine and does not support image inputs (${imgCount} image block(s) received). ` +
                    "Use a separate vision model/sidecar to describe images as text, or set ARKUNA_ALLOW_IMAGE_OMIT=1 to replace them with placeholders.",
                },
              },
              cors,
            );
            return;
          }
          const stream = Boolean(body.stream);
          const maxNew = parsePositiveIntField(
            body.max_completion_tokens !== undefined ? body.max_completion_tokens : body.max_tokens,
            1536,
            "max_tokens",
          );
          const ctKw = body.chat_template_kwargs && typeof body.chat_template_kwargs === "object" ? body.chat_template_kwargs : {};
          const thinking =
            body.enable_thinking === false || ctKw.enable_thinking === false || body.reasoning_effort === "none" || body.reasoning_effort === "off"
              ? "off"
              : String(body.reasoning_effort || "medium");
          const thinkEnabled = thinking !== "off";
          const samp = parseSamplingFromBody(body, args.draftLen);
          const { prefixIds, suffixIds, isMuse, toolsNorm } = gw.renderChat(messages, body.tools || [], thinking);
          const graftRules = isMuse && toolsNorm.length > 0 ? buildMuseToolGraftRules(gw.tokenizer, toolsNorm as any) : [];
          const hasJsonFormat =
            body.response_format &&
            (body.response_format.type === "json_object" || body.response_format.type === "json_schema");
          const grammarTriggerIds = hasJsonFormat
            ? isMuse
              ? gw.tokenizer.encode("=user<|message|>", true)
              : thinkEnabled
                ? gw.tokenizer.encode("</think>", true)
                : undefined
            : undefined;
          let reasoningBudget: { budget: number; closeTok: number; injectIds: number[]; openIds?: number[] } | undefined;
          if (thinkEnabled) {
            const eff = thinking.toLowerCase();
            if (isMuse) {
              const closeIds = gw.tokenizer.encode("<|eom|>", true);
              const openIds = gw.tokenizer.encode("=self<|message|>", true);
              if (closeIds.length === 1 && openIds.length > 0) {
                const baseB = eff === "minimal" || eff === "low" ? 512 : eff === "medium" ? 1024 : eff === "high" ? 2048 : 4096;
                const budget = Math.max(16, Math.min(baseB, Math.floor(maxNew * 0.55)));
                const injectStr =
                  toolsNorm.length > 0 && !hasJsonFormat
                    ? "\n<|eom|><|start|>assistant"
                    : "\n<|eom|><|start|>assistant to=user<|message|>";
                const injectIds = gw.tokenizer.encode(injectStr, true);
                reasoningBudget = { budget, closeTok: closeIds[0], injectIds, openIds };
              }
            } else {
              const closeIds = gw.tokenizer.encode("</think>", true);
              if (closeIds.length === 1) {
                const baseB = eff === "minimal" ? 128 : eff === "low" ? 256 : eff === "medium" ? 1024 : 2048;
                const budget = Math.max(16, Math.min(baseB, Math.floor(maxNew * 0.55)));
                reasoningBudget = { budget, closeTok: closeIds[0], injectIds: closeIds };
              }
            }
          }
          const id = `chatcmpl-${crypto.randomBytes(5).toString("hex")}`;
          const dec = new StringDecoder("utf-8");
          const ac = new AbortController();
          res.on("close", () => { if (!res.writableEnded) ac.abort(); });

          const nChoices = Math.max(1, Math.floor(Number(body.n || 1)));
          if (!stream && nChoices >= 2 && gw.info.supportsFork && nChoices <= gw.info.maxFork && !hasJsonFormat) {
            const forkRes = await gw.runForkGenerate({
              prefixIds,
              suffixIds,
              branches: nChoices,
              maxNew,
              ...samp,
              signal: ac.signal,
            });
            const choices: any[] = [];
            for (let b = 0; b < nChoices; ++b) {
              let bReason = "";
              let bContent = "";
              let bTools: any[] = [];
              const bDec = new StringDecoder("utf-8");
              if (isMuse) {
                const mp = new MuseStreamParser({
                  hasTools: toolsNorm.length > 0,
                  onThinkingDelta: (d) => { bReason += d; },
                  onThinkingClose: () => {},
                  onTextDelta: (d) => { bContent += d; },
                }, false);
                for (const tid of forkRes.branchTokens[b]) {
                  mp.feed(bDec.write(gw.tokenizer.tokenBytes(tid)));
                }
                const tail = bDec.end();
                const fin = mp.finish(tail, toolsNorm as any);
                if (fin.toolCalls.length > 0) {
                  bTools = fin.toolCalls.map((tc) => ({
                    id: tc.id,
                    type: "function",
                    function: { name: tc.name, arguments: JSON.stringify(tc.arguments ?? {}) },
                  }));
                }
              } else {
                let raw = "";
                for (const tid of forkRes.branchTokens[b]) raw += bDec.write(gw.tokenizer.tokenBytes(tid));
                raw += bDec.end();
                if (thinkEnabled && raw.includes(THINK_CLOSE)) {
                  const e = raw.indexOf(THINK_CLOSE);
                  bReason = raw.slice(0, e).replace(THINK_OPEN, "").trim();
                  bContent = raw.slice(e + THINK_CLOSE.length).trimStart();
                } else {
                  bContent = raw;
                }
              }
              const trimmed = trimStringStops(bContent, samp.stopStrings);
              bContent = trimmed.text;
              const finish = bTools.length > 0 ? "tool_calls" : trimmed.hit ? "stop" : (forkRes.finishes[b] || "stop");
              choices.push({
                index: b,
                message: {
                  role: "assistant",
                  content: bContent || (bTools.length > 0 ? null : ""),
                  ...(bReason ? { reasoning_content: bReason } : {}),
                  ...(bTools.length > 0 ? { tool_calls: bTools } : {}),
                },
                finish_reason: finish,
              });
            }
            sendJson(res, 200, {
              id,
              object: "chat.completion",
              created: Math.floor(Date.now() / 1000),
              model: gw.info.modelName,
              choices,
              usage: {
                prompt_tokens: forkRes.meta.prompt_tokens || (prefixIds.length + suffixIds.length),
                completion_tokens: forkRes.meta.total_tokens || 0,
                total_tokens: (forkRes.meta.prompt_tokens || (prefixIds.length + suffixIds.length)) + (forkRes.meta.total_tokens || 0),
              },
              arkuna_metrics: forkRes.meta,
            }, cors);
            return;
          }

          if (!stream) {
            let reasoning = "";
            let content = "";
            const lpContent: any[] = [];
            let meta: any = {};
            const museParser = isMuse
              ? new MuseStreamParser({
                  hasTools: toolsNorm.length > 0,
                  onThinkingDelta: (d) => { reasoning += d; },
                  onThinkingClose: () => {},
                  onTextDelta: (d) => { content += d; },
                }, false)
              : null;
            let rawText = "";
            let streamTail = "";
            for await (const ev of gw.streamGenerate({
              prefixIds, suffixIds, maxNew, ...samp, graftRules,
              responseFormat: body.response_format, grammarTriggerIds, reasoningBudget, signal: ac.signal,
            })) {
              if (ev.type === "token") {
                const piece = dec.write(gw.tokenizer.tokenBytes(ev.tokId));
                if (samp.wantLogprobs) lpContent.push({ token: piece, logprob: ev.logprob ?? 0, bytes: Array.from(gw.tokenizer.tokenBytes(ev.tokId)) });
                if (museParser) museParser.feed(piece);
                else rawText += piece;
              } else {
                streamTail = dec.end();
                if (!museParser) rawText += streamTail;
                meta = ev.meta;
              }
            }
            let toolCalls: any[] = [];
            const mp = museParser!.finish(streamTail, toolsNorm as any);
            if (mp.toolCalls.length > 0) {
              toolCalls = mp.toolCalls.map((tc) => ({
                id: tc.id,
                type: "function",
                function: { name: tc.name, arguments: JSON.stringify(tc.arguments ?? {}) },
              }));
            }
            void parseMuseAtemToolCalls;
            const trimmed = trimStringStops(content, samp.stopStrings);
            content = trimmed.text;
            const finish = toolCalls.length > 0 ? "tool_calls" : trimmed.hit ? "stop" : (meta.finish || "stop");
            const msgObj: any = {
              role: "assistant",
              content: content || (toolCalls.length > 0 ? null : ""),
              ...(reasoning ? { reasoning_content: reasoning } : {}),
              ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
            };
            const choice: any = { index: 0, message: msgObj, finish_reason: finish };
            if (samp.wantLogprobs) choice.logprobs = { content: lpContent };
            sendJson(res, 200, {
              id,
              object: "chat.completion",
              created: Math.floor(Date.now() / 1000),
              model: gw.info.modelName,
              choices: [choice],
              usage: {
                prompt_tokens: meta.prompt_tokens || (prefixIds.length + suffixIds.length),
                completion_tokens: meta.output_tokens || 0,
                total_tokens: (meta.prompt_tokens || (prefixIds.length + suffixIds.length)) + (meta.output_tokens || 0),
              },
              arkuna_metrics: meta,
            }, cors);
            return;
          }

          // Streaming SSE
          res.writeHead(200, {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "close",
            ...(cors ? { "Access-Control-Allow-Origin": cors } : {}),
          });
          const sse = (obj: any) => res.write(`data: ${JSON.stringify(obj)}\n\n`);
          const emitDelta = (delta: any, lp?: any) => {
            const c: any = { index: 0, delta, finish_reason: null };
            if (lp) c.logprobs = { content: [lp] };
            sse({ id, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: gw.info.modelName, choices: [c] });
          };
          let inThink = !isMuse && thinkEnabled;
          let buf = "";
          let meta: any = {};
          const museParser = isMuse
            ? new MuseStreamParser({
                hasTools: toolsNorm.length > 0,
                onThinkingDelta: (d) => emitDelta({ reasoning_content: d }),
                onThinkingClose: () => {},
                onTextDelta: (d) => emitDelta({ content: d }),
              }, false)
            : null;
          let streamTail = "";
          for await (const ev of gw.streamGenerate({
            prefixIds, suffixIds, maxNew, ...samp, graftRules,
            responseFormat: body.response_format, grammarTriggerIds, reasoningBudget, signal: ac.signal,
          })) {
            if (ev.type === "token") {
              const piece = dec.write(gw.tokenizer.tokenBytes(ev.tokId));
              if (!piece) continue;
              const lp = samp.wantLogprobs ? { token: piece, logprob: ev.logprob ?? 0 } : undefined;
              if (museParser) {
                museParser.feed(piece);
                continue;
              }
              if (inThink) {
                buf += piece;
                if (buf.includes(THINK_CLOSE)) {
                  const idx = buf.indexOf(THINK_CLOSE);
                  const rPart = buf.slice(0, idx);
                  const cPart = buf.slice(idx + THINK_CLOSE.length).replace(/^\n+/, "");
                  inThink = false;
                  buf = "";
                  if (rPart) emitDelta({ reasoning_content: rPart });
                  if (cPart) emitDelta({ content: cPart }, lp);
                } else if (buf.length > THINK_CLOSE.length) {
                  emitDelta({ reasoning_content: buf.slice(0, -THINK_CLOSE.length) });
                  buf = buf.slice(-THINK_CLOSE.length);
                }
              } else {
                emitDelta({ content: piece }, lp);
              }
            } else {
              streamTail = dec.end();
              if (!museParser) {
                if (streamTail) emitDelta(inThink ? { reasoning_content: buf + streamTail } : { content: streamTail });
                else if (buf) emitDelta(inThink ? { reasoning_content: buf } : { content: buf });
                buf = "";
              }
              meta = ev.meta;
            }
          }
          let finish = meta.finish || "stop";
          if (museParser) {
            const mp = museParser.finish(streamTail, toolsNorm as any);
            if (mp.toolCalls.length > 0) {
              finish = "tool_calls";
              mp.toolCalls.forEach((tc, i) => {
                emitDelta({
                  tool_calls: [{ index: i, id: tc.id, type: "function", function: { name: tc.name, arguments: JSON.stringify(tc.arguments ?? {}) } }],
                });
              });
            }
          }
          sse({
            id, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: gw.info.modelName,
            choices: [{ index: 0, delta: {}, finish_reason: finish }],
            ...(body.stream_options?.include_usage ? {
              usage: {
                prompt_tokens: meta.prompt_tokens || (prefixIds.length + suffixIds.length),
                completion_tokens: meta.output_tokens || 0,
                total_tokens: (meta.prompt_tokens || (prefixIds.length + suffixIds.length)) + (meta.output_tokens || 0),
              },
            } : {}),
            arkuna_metrics: meta,
          });
          res.write("data: [DONE]\n\n");
          res.end();
          return;
        }

        sendJson(res, 404, { error: { message: `Unknown POST endpoint ${p}` } }, cors);
        return;
      }

      sendJson(res, 405, { error: { message: "Method not allowed" } }, cors);
    } catch (err: any) {
      const code = typeof err?.status === "number" ? err.status : 500;
      if (!res.headersSent) {
        sendJson(res, code, { error: { message: String(err?.message || err) } }, cors);
      } else {
        try {
          res.write(`data: ${JSON.stringify({ error: { message: String(err?.message || err) } })}\n\n`);
          res.end();
        } catch {}
      }
    }
  });

  await new Promise<void>((resolve) => server.listen(args.port, args.host, resolve));
  const addr = server.address();
  const actualPort = typeof addr === "object" && addr ? addr.port : args.port;
  console.log(`\n============================================================`);
  console.log(`  Arkuna Unified Web UI & OpenAI API listening on http://${args.host}:${actualPort}`);
  console.log(`  OpenAI Base URL: http://${args.host}:${actualPort}/v1`);
  console.log(`  UDS Socket:      ${gw.socketPath}`);
  console.log(`============================================================\n`);

  const onSig = async () => {
    server.close();
    await gw.shutdown();
    process.exit(0);
  };
  process.on("SIGINT", onSig);
  process.on("SIGTERM", onSig);
}

main().catch((err) => {
  console.error("[arkuna-openai] Fatal:", err);
  process.exit(1);
});
