#!/usr/bin/env node
/**
 * Live R9700 E2E & A/B Speedup verification for Shared-Prefix Mini-Thought Fork:
 *   1. Greedy parity: FORK_GEN (K=4, T=0) == sequential GEN (16/16 exact)
 *   2. Stochastic divergence + COMMIT_FORK zero-re-prefill parity:
 *      FORK_GEN (K=4, T=0.8) -> COMMIT_FORK winner -> GEN_FROM_SLOT (T=0) == fresh GEN (16/16 exact)
 *   3. Real A/B throughput benchmark (T=0.8, Japanese / prompt-variation, 128 tok):
 *      FORK_GEN_FROM_SLOT (K=4, K=8) vs Serial DFlash-2 (K=4, K=8)
 */
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SOCK = `/tmp/arkuna_fork_test_${process.pid}.sock`;

class Uds {
  constructor(p) { this.p = p; this.buf = ""; this.waiter = null; this.sock = null; }
  connect() {
    return new Promise((res, rej) => {
      this.sock = net.createConnection(this.p, res);
      this.sock.on("error", rej);
      this.sock.on("data", (d) => {
        this.buf += d.toString("utf-8");
        if (this.waiter) {
          const nl = this.buf.indexOf("\n");
          if (nl !== -1) {
            const line = this.buf.slice(0, nl);
            this.buf = this.buf.slice(nl + 1);
            const w = this.waiter; this.waiter = null; w(line);
          }
        }
      });
      this.sock.on("close", () => { if (this.waiter) { const w = this.waiter; this.waiter = null; w(null); } });
    });
  }
  send(line) { this.sock.write(line + "\n"); }
  readLine() {
    const nl = this.buf.indexOf("\n");
    if (nl !== -1) {
      const line = this.buf.slice(0, nl);
      this.buf = this.buf.slice(nl + 1);
      return Promise.resolve(line);
    }
    return new Promise((res) => { this.waiter = res; });
  }
  async cmd(line, prefix) {
    this.send(line);
    while (true) {
      const resp = await this.readLine();
      if (resp && resp.startsWith("PP ")) continue;
      assert.ok(resp && resp.startsWith(prefix), `expected ${prefix} for '${line}', got: ${resp}`);
      return resp;
    }
  }
  close() { if (this.sock) this.sock.destroy(); }
}

async function readGen(c) {
  const toks = [];
  let done = "";
  while (true) {
    const l = await c.readLine();
    assert.ok(l !== null, "EOF during GEN");
    if (l.startsWith("T ")) toks.push(Number.parseInt(l.split(" ")[1], 10));
    else if (l.startsWith("DONE ")) { done = l; break; }
    else if (l.startsWith("ERR ")) throw new Error(l);
  }
  return { toks, done };
}

async function readFork(c, K) {
  const branches = Array.from({ length: K }, () => []);
  let done = "";
  while (true) {
    const l = await c.readLine();
    assert.ok(l !== null, "EOF during FORK_GEN");
    if (l.startsWith("FTOK ")) {
      const sp = l.split(" ");
      branches[Number.parseInt(sp[1], 10)].push(Number.parseInt(sp[2], 10));
    } else if (l.startsWith("FORK_DONE ")) {
      done = l;
      break;
    } else if (l.startsWith("ERR ")) {
      throw new Error(l);
    }
  }
  return { branches, done };
}

async function main() {
  try { fs.unlinkSync(SOCK); } catch {}
  const tp = process.env.ARKUNA_TEST_TP || "2";
  const modelDir =
    process.env.ARKUNA_MODEL_DIR ||
    (fs.existsSync(path.join(ROOT, "models")) ? path.join(ROOT, "models") : path.resolve(ROOT, "..", "models"));
  const model = process.env.ARKUNA_TEST_MODEL ||
    (fs.existsSync(path.join(modelDir, "muse_glimmer_15_30b_q2_3bit.r9700bin"))
      ? path.join(modelDir, "muse_glimmer_15_30b_q2_3bit.r9700bin")
      : path.join(modelDir, "muse_glimmer_15_30b_rocmfp4.r9700bin"));
  const mtp = process.env.ARKUNA_TEST_MTP || path.join(modelDir, "Muse-Glimmer-1.5-30B-assistant/model.safetensors");

  const { ArkunaHfTokenizer } = await import("../pi_extension/hf-tokenizer.ts");
  const tok = new ArkunaHfTokenizer(
    process.env.ARKUNA_MUSE_TOKENIZER_DIR || path.join(modelDir, "Muse-Glimmer-1.5-30B/tokenizer.json"),
  );

  const args = [
    "--arch", "muse_glimmer",
    "--model", model,
    "--mtp", mtp,
    "--tp", tp,
    ...(tp === "2" ? ["--devices", "0,1"] : ["--device", process.env.ARKUNA_TEST_DEVICE || "1"]),
    "--max-seq-len", "4096",
    "--unix-socket", SOCK,
  ];
  const proc = spawn(path.join(ROOT, "build/arkuna_serve"), args, { stdio: ["ignore", "pipe", "pipe"] });
  await new Promise((res, rej) => {
    let out = "", err = "";
    const t = setTimeout(() => rej(new Error(`Timeout\n${out}\n${err}`)), 180000);
    proc.stdout.on("data", (d) => {
      out += d.toString();
      if (/^READY\b/m.test(out)) { clearTimeout(t); res(); }
    });
    proc.stderr.on("data", (d) => { err += d.toString(); });
    proc.once("exit", (c) => { clearTimeout(t); rej(new Error(`Exited ${c}\n${out}\n${err}`)); });
  });

  const c = new Uds(SOCK);
  await c.connect();
  try {
    const info = await c.cmd("INFO", "INFO ");
    assert.ok(info.includes("fork_decode=1 max_fork=8"), `INFO missing fork flags: ${info}`);
    console.log(`[fork] INFO OK (tp=${tp}): ${info}`);

    // 1. Greedy parity: FORK_GEN K=4 vs sequential GEN (T=0.0)
    const p1 = tok.encode("<|start|>user<|message|>List the numbers from 1 to 20 separated by commas.<|eom|><|start|>assistant to=user<|message|>", true);
    await c.cmd("SET_SAMPLING 0.0 0 1.0 42 0.0 0.0 1.0 0.0 0.0", "SAMPLING_SET ");
    await c.cmd("SET_SAVE_SLOT -1", "SAVE_SLOT_SET ");
    c.send(`GEN 0 16 ${p1.length} ${p1.join(" ")}`);
    const refGreedy = await readGen(c);

    c.send(`FORK_GEN 4 16 ${p1.length} ${p1.join(" ")}`);
    const forkGreedy = await readFork(c, 4);
    for (let b = 0; b < 4; ++b) {
      assert.deepEqual(forkGreedy.branches[b], refGreedy.toks, `Greedy fork branch ${b} diverged`);
    }
    console.log(`[fork] PASS Test 1: Greedy parity 4/4 branches exact (${refGreedy.toks.length}/${refGreedy.toks.length} tok)`);

    // 2. Stochastic divergence + COMMIT_FORK zero-re-prefill continuity parity!
    const p2 = tok.encode(
      "<|start|>system<|message|>You are a creative assistant.<|eom|>" +
      "<|start|>user<|message|>Suggest a unique title for a sci-fi short story about a lighthouse on Europa.<|eom|>" +
      "<|start|>assistant to=user<|message|>", true);
    await c.cmd("SET_SAMPLING 0.9 40 0.95 1337 0.0 0.0 1.0 0.0 0.0", "SAMPLING_SET ");
    c.send(`FORK_GEN 4 24 ${p2.length} ${p2.join(" ")}`);
    const forkStoch = await readFork(c, 4);
    const uniqueSet = new Set(forkStoch.branches.map((arr) => arr.join(",")));
    assert.ok(uniqueSet.size >= 3, `Expected diverse branches at T=0.9, got only ${uniqueSet.size} unique`);
    const winner = 2;
    const commitResp = await c.cmd(`COMMIT_FORK ${winner} 3`, "FORK_COMMITTED ");
    console.log(`[fork] COMMIT_FORK winner=${winner}: ${commitResp} (unique=${uniqueSet.size}/4)`);

    // Continue greedy from slot 3 (zero re-prefill!) vs fresh GEN on [p2 + winner_toks + suffix]
    const contSuffix = tok.encode(" ", true);
    await c.cmd("SET_SAMPLING 0.0 0 1.0 42 0.0 0.0 1.0 0.0 0.0", "SAMPLING_SET ");
    c.send(`GEN_FROM_SLOT 3 0 16 ${contSuffix.length} ${contSuffix.join(" ")}`);
    const fromCommitted = await readGen(c);

    const fullLinear = p2.concat(forkStoch.branches[winner], contSuffix);
    c.send(`GEN 0 16 ${fullLinear.length} ${fullLinear.join(" ")}`);
    const fromFresh = await readGen(c);
    assert.deepEqual(fromCommitted.toks, fromFresh.toks,
      `COMMIT_FORK continuation diverged:\n  commit=${fromCommitted.toks}\n  fresh =${fromFresh.toks}`);
    console.log(`[fork] PASS Test 2: COMMIT_FORK zero-re-prefill continuity exact (${fromCommitted.toks.length}/${fromFresh.toks.length} tok, 52-layer SWA+FP8 KV lossless)`);

    // 3. Real A/B Speedup Benchmark (T=0.8, Japanese / ComfyUI prompt-variation, 128 tok)
    const benchPrefix = tok.encode(
      "<|start|>system<|message|>あなたは熟練した画像生成プロンプト設計者およびGPUエンジニアです。簡潔かつ創造的に日本語で回答してください。<|eom|>" +
      "<|start|>user<|message|>雨の夜の東京・ネオン街をサイバーパンク風に描く画像生成プロンプト案と構図の狙いを1つ提案してください。<|eom|>", true);
    const benchSuffix = tok.encode("<|start|>assistant to=user<|message|>", true);

    await c.cmd("CLEAR_SLOTS", "SLOTS_CLEARED");
    await c.cmd(`SAVE_SLOT 0 0 -1 ${benchPrefix.length} ${benchPrefix.join(" ")}`, "SLOT_SAVED ");
    await c.cmd("SET_SAMPLING 0.8 40 0.95 2026 0.0 0.0 1.0 0.0 0.0", "SAMPLING_SET ");

    // Warmup both paths (16 tok) so HIP Graphs are captured before timing
    c.send(`GEN_FROM_SLOT 0 7 16 ${benchSuffix.length} ${benchSuffix.join(" ")}`);
    await readGen(c);
    c.send(`FORK_GEN_FROM_SLOT 0 4 16 ${benchSuffix.length} ${benchSuffix.join(" ")}`);
    await readFork(c, 4);
    c.send(`FORK_GEN_FROM_SLOT 0 8 16 ${benchSuffix.length} ${benchSuffix.join(" ")}`);
    await readFork(c, 8);

    const GEN_LEN = 128;
    for (const K of [4, 8]) {
      // A: Serial DFlash-2 x K (reusing slot 0!)
      const tS0 = performance.now();
      let serialToks = 0;
      for (let i = 0; i < K; ++i) {
        await c.cmd(`SET_SAMPLING 0.8 40 0.95 ${3000 + i} 0.0 0.0 1.0 0.0 0.0`, "SAMPLING_SET ");
        c.send(`GEN_FROM_SLOT 0 11 ${GEN_LEN} ${benchSuffix.length} ${benchSuffix.join(" ")}`);
        const r = await readGen(c);
        serialToks += r.toks.length;
      }
      const serialMs = performance.now() - tS0;
      const serialTps = (serialToks * 1000) / serialMs;

      // B: Parallel FORK_GEN_FROM_SLOT 0 K
      await c.cmd("SET_SAMPLING 0.8 40 0.95 4000 0.0 0.0 1.0 0.0 0.0", "SAMPLING_SET ");
      const tF0 = performance.now();
      c.send(`FORK_GEN_FROM_SLOT 0 ${K} ${GEN_LEN} ${benchSuffix.length} ${benchSuffix.join(" ")}`);
      const f = await readFork(c, K);
      const forkMs = performance.now() - tF0;
      const forkToks = f.branches.reduce((a, b) => a + b.length, 0);
      const forkTps = (forkToks * 1000) / forkMs;
      const speedup = forkTps / serialTps;
      console.log(
        `[fork] BENCH K=${K} (T=0.8, JA, max=${GEN_LEN}): ` +
        `Serial DFlash2=${serialToks} tok in ${(serialMs / 1000).toFixed(2)}s (${serialTps.toFixed(1)} tok/s) | ` +
        `FORK=${forkToks} tok in ${(forkMs / 1000).toFixed(2)}s (${forkTps.toFixed(1)} tok/s) -> ${speedup.toFixed(2)}x (${f.done})`,
      );
      if (K === 4) {
        for (let b = 0; b < 2; ++b) {
          console.log(`  sample branch[${b}] (${f.branches[b].length} tok): ${JSON.stringify(tok.decode(f.branches[b]).slice(0, 120))}`);
        }
      }
      const minSpeedup = K === 4 ? 1.35 : 2.0;
      assert.ok(speedup >= minSpeedup, `Expected >= ${minSpeedup}x speedup over serial DFlash-2 for K=${K}, got ${speedup.toFixed(2)}x`);
    }
    try {
      const rocmBin = process.env.ROCM_PATH
        ? path.join(process.env.ROCM_PATH, "bin/rocm-smi")
        : fs.existsSync(path.resolve(ROOT, "../rocm-10.2/bin/rocm-smi"))
          ? path.resolve(ROOT, "../rocm-10.2/bin/rocm-smi")
          : "rocm-smi";
      const smi = execFileSync(rocmBin, ["--showmeminfo", "vram"], { encoding: "utf-8" });
      const lines = smi.split("\n").filter((l) => l.includes("VRAM Total Used Memory"));
      console.log(`[fork] Live VRAM after K=8 arena (tp=${tp}): ${lines.map((l) => l.trim()).join(" | ")}`);
    } catch {}
    console.log(`[fork] ALL SHARED-PREFIX MINI-THOUGHT FORK TESTS PASSED (tp=${tp})!`);
  } finally {
    c.close();
    proc.kill("SIGTERM");
    await new Promise((r) => proc.once("exit", r));
    try { fs.unlinkSync(SOCK); } catch {}
  }
}

main().catch((err) => {
  console.error("[fork] FAIL:", err);
  process.exit(1);
});
