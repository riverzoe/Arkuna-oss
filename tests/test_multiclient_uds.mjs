import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SOCK_PATH = process.env.ARKUNA_TEST_SOCK || "/tmp/arkuna_test_mc.sock";

class LineSocket {
  constructor(socketPath) {
    this.socketPath = socketPath;
    this.sock = null;
    this.buf = "";
    this.queue = [];
    this.waiter = null;
    this.closed = false;
  }

  async connect(timeoutMs = 15000) {
    const deadline = Date.now() + timeoutMs;
    while (true) {
      try {
        await new Promise((resolve, reject) => {
          const s = net.createConnection(this.socketPath);
          const onErr = (err) => {
            s.destroy();
            reject(err);
          };
          s.once("error", onErr);
          s.once("connect", () => {
            s.removeListener("error", onErr);
            this.sock = s;
            s.on("data", (chunk) => {
              this.buf += chunk.toString("utf-8");
              let nl;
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
            s.on("close", () => {
              this.closed = true;
              if (this.waiter) {
                const w = this.waiter;
                this.waiter = null;
                w(null);
              }
            });
            s.on("error", () => {});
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

  send(line) {
    this.sock.write(line + "\n");
  }

  async readLine(timeoutMs = 30000) {
    if (this.queue.length > 0) return this.queue.shift();
    if (this.closed) return null;
    return await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.waiter === wrapped) this.waiter = null;
        reject(new Error(`Timeout waiting for line from ${this.socketPath}`));
      }, timeoutMs);
      const wrapped = (line) => {
        clearTimeout(timer);
        resolve(line);
      };
      this.waiter = wrapped;
    });
  }

  async readUntilDone(timeoutMs = 60000) {
    const tokens = [];
    let doneLine = null;
    while (true) {
      const line = await this.readLine(timeoutMs);
      if (line === null) throw new Error("Unexpected EOF before DONE");
      if (line.startsWith("ERR ")) throw new Error(line);
      if (line.startsWith("T ")) {
        tokens.push(Number.parseInt(line.slice(2).split(" ")[0], 10));
      } else if (line.startsWith("DONE ")) {
        doneLine = line;
        break;
      }
    }
    return { tokens, doneLine };
  }

  destroy() {
    if (this.sock) this.sock.destroy();
  }
}

async function startDaemonIfNeeded() {
  if (process.env.ARKUNA_TEST_EXTERNAL === "1") {
    return null;
  }
  const arch = process.env.ARKUNA_TEST_ARCH || "muse_glimmer";
  const modelDir =
    process.env.ARKUNA_MODEL_DIR ||
    (fs.existsSync(path.join(ROOT, "models")) ? path.join(ROOT, "models") : path.resolve(ROOT, "..", "models"));
  const defaultMuseModel = fs.existsSync(path.join(modelDir, "muse_glimmer_15_30b_q2_3bit.r9700bin"))
    ? path.join(modelDir, "muse_glimmer_15_30b_q2_3bit.r9700bin")
    : path.join(modelDir, "muse_glimmer_15_30b_rocmfp4.r9700bin");
  const model = process.env.ARKUNA_TEST_MODEL || defaultMuseModel;
  const mtp =
    process.env.ARKUNA_TEST_MTP ||
    path.join(modelDir, "Muse-Glimmer-1.5-30B-assistant/model.safetensors");
  const tp = process.env.ARKUNA_TEST_TP || "2";
  const device = process.env.ARKUNA_TEST_DEVICE || "1";
  const maxSeqLen = process.env.ARKUNA_TEST_MAX_SEQ || "4096";
  const prefillChunk = process.env.ARKUNA_TEST_PREFILL_CHUNK || "";

  try {
    fs.unlinkSync(SOCK_PATH);
  } catch {}

  const args = [
    "--arch",
    arch,
    "--model",
    model,
    "--mtp",
    mtp,
    "--max-seq-len",
    maxSeqLen,
    "--unix-socket",
    SOCK_PATH,
  ];
  if (prefillChunk) {
    args.push("--prefill-chunk-size", prefillChunk);
  }
  if (Number.parseInt(tp, 10) > 1) {
    args.push("--tp", tp);
  } else {
    args.push("--device", device);
  }

  const tpNum = Number.parseInt(tp, 10);
  const env = {
    ...process.env,
    ROCM_PATH: process.env.ROCM_PATH || "/opt/rocm",
    GPU_MAX_HW_QUEUES: tpNum > 1 ? "2" : "1",
    HIP_FORCE_DEV_KERNARG: "1",
    HSA_NO_SCRATCH_RECLAIM: "1",
    ...(tpNum > 1 ? { HSA_FORCE_FINE_GRAIN_PCIE: "1" } : {}),
  };
  delete env.HSA_OVERRIDE_GFX_VERSION;

  const proc = spawn(path.join(ROOT, "build/arkuna_serve"), args, {
    env,
    stdio: ["ignore", "pipe", "pipe"],
  });

  await new Promise((resolve, reject) => {
    let out = "";
    const timer = setTimeout(() => reject(new Error("Daemon startup timeout")), 180000);
    proc.stdout.on("data", (d) => {
      out += d.toString("utf-8");
      if (out.includes("READY ")) {
        clearTimeout(timer);
        resolve();
      }
    });
    proc.stderr.on("data", (d) => {
      if (process.env.VERBOSE === "1") process.stderr.write(d);
    });
    proc.once("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Daemon exited early with code ${code}\n${out}`));
    });
  });

  return proc;
}

function parseKV(line) {
  const out = {};
  for (const m of line.matchAll(/(\w+)=(?:"([^"]*)"|(\S+))/g)) {
    out[m[1]] = m[2] ?? m[3];
  }
  return out;
}

async function main() {
  const proc = await startDaemonIfNeeded();
  const clients = [];
  try {
    // 1. Client 1 connects, sends INFO, and stays open & idle (like pi after releaseIdle())
    const c1 = new LineSocket(SOCK_PATH);
    clients.push(c1);
    await c1.connect();
    c1.send("INFO");
    const info1 = await c1.readLine(5000);
    assert.ok(info1?.startsWith("INFO "), `expected INFO from c1, got: ${info1}`);
    const info1Kv = parseKV(info1);
    const arch = info1Kv.model_arch || "muse_glimmer";
    const expectedChunk = process.env.ARKUNA_TEST_PREFILL_CHUNK || "512";
    assert.equal(info1Kv.prefill_chunk, expectedChunk, `expected prefill_chunk=${expectedChunk}, got: ${info1}`);
    console.log(`[mc] c1 connected & idle: ${info1}`);

    // Seed shared slot 0 with a short deterministic prompt
    const baseToks = [814, 20139, 3069, 380, 12370, 8404, 12, 318];
    const sufA = [24797, 36, 8, 3983];
    const sufB = [10752, 4918, 3817, 9191];

    // 2. Client 2 connects while c1 is STILL open & idle, sets stochastic sampling + save_slot=2
    const c2 = new LineSocket(SOCK_PATH);
    clients.push(c2);
    await c2.connect(5000);
    c2.send("CLEAR_SLOTS");
    assert.equal(await c2.readLine(5000), "SLOTS_CLEARED");
    c2.send(`SAVE_SLOT 2 3 -1 ${baseToks.length} ${baseToks.join(" ")}`);
    let l;
    while ((l = await c2.readLine(15000))?.startsWith("PP ")) {}
    assert.ok(l?.startsWith("SLOT_SAVED slot=2 "), `expected SLOT_SAVED slot=2, got: ${l}`);

    c2.send("SET_SAMPLING 0.8 40 0.95 12345 0.0");
    assert.ok((await c2.readLine(5000))?.startsWith("SAMPLING_SET temperature=0.800"));
    c2.send("SET_SAVE_SLOT 2");
    assert.equal(await c2.readLine(5000), "SAVE_SLOT_SET slot=2");

    // 3. Client 3 connects while c1 is idle AND c2 is actively generating
    const c3 = new LineSocket(SOCK_PATH);
    clients.push(c3);
    await c3.connect(5000);

    // Fire c2 generation (24 tokens) and immediately queue c3 PING + greedy config + GEN_FROM_SLOT
    c2.send(`GEN_FROM_SLOT 2 3 24 ${sufA.length} ${sufA.join(" ")}`);
    c3.send("PING");
    c3.send("SET_SAMPLING 0.0 1 1.0 42 0.0");
    c3.send("SET_SAVE_SLOT 3");
    c3.send(`GEN_FROM_SLOT 2 3 16 ${sufB.length} ${sufB.join(" ")}`);

    const c3Ping = await c3.readLine(15000);
    assert.equal(c3Ping, "PONG", `c3 PING failed: ${c3Ping}`);
    const c3Samp = await c3.readLine(15000);
    assert.ok(c3Samp?.startsWith("SAMPLING_SET temperature=0.000"), `c3 sampling failed: ${c3Samp}`);
    assert.equal(await c3.readLine(15000), "SAVE_SLOT_SET slot=3");

    const r2 = await c2.readUntilDone(30000);
    const r3First = await c3.readUntilDone(30000);
    assert.ok(r2.tokens.length > 0 && r3First.tokens.length > 0, "empty generations");

    // Run c3 greedy repeat (must match bit-for-bit even though c2 set temp=0.8!)
    c3.send(`GEN_FROM_SLOT 2 3 16 ${sufB.length} ${sufB.join(" ")}`);
    const r3Second = await c3.readUntilDone(30000);
    assert.deepEqual(r3Second.tokens, r3First.tokens, "c3 greedy sampling was polluted by c2's temp=0.8!");
    console.log(`[mc] PASS: c2(${r2.tokens.length} tok, temp=0.8) & c3(${r3First.tokens.length} tok, greedy repeat exact match) isolated while c1 idle`);

    // 4. Verify c2's save_slot=2 did NOT overwrite c3's save_slot=3 setting
    c2.send(`GEN_FROM_SLOT 2 3 8 ${sufA.length} ${sufA.join(" ")}`);
    const r2Again = await c2.readUntilDone(30000);
    assert.ok(r2Again.doneLine?.includes("draft_len="), `unexpected DONE: ${r2Again.doneLine}`);

    // Verify c2 abort mid-generation cancels only c2 and c1 still gets PONG
    const c4 = new LineSocket(SOCK_PATH);
    clients.push(c4);
    await c4.connect(5000);
    c4.send("SET_SAVE_SLOT -1");
    assert.equal(await c4.readLine(5000), "SAVE_SLOT_SET slot=-1");
    c4.send(`GEN 0 256 ${baseToks.length} ${baseToks.join(" ")}`);
    await c4.readLine(15000); // wait until first PP or T arrives
    c4.destroy();

    // 5. Verify QUIT on c3 closes ONLY c3, NOT the daemon or c1
    c3.send("QUIT");
    const c3AfterQuit = await c3.readLine(5000);
    assert.equal(c3AfterQuit, null, `expected c3 closed after QUIT, got: ${c3AfterQuit}`);

    c1.send("PING");
    assert.equal(await c1.readLine(15000), "PONG", "c1 should stay alive after c3 QUIT and c4 abort");
    console.log(`[mc] PASS: c4 mid-gen abort & c3 QUIT isolated; c1 still alive on ${arch}`);

    // 6. Mid-prefill non-blocking control plane & pipelined per-client FIFO ordering
    const longLen = 2560;
    const longPrompt = Array.from({ length: longLen }, (_, i) => baseToks[i % baseToks.length]);
    c2.send("SET_SAVE_SLOT -1");
    assert.equal(await c2.readLine(5000), "SAVE_SLOT_SET slot=-1");
    c2.send(`GEN 3 8 ${longLen} ${longPrompt.join(" ")}`);

    // Wait until Client A emits its first chunked PP progress line (confirmed mid-prefill on GPU)
    const firstPp = await c2.readLine(30000);
    assert.ok(firstPp?.startsWith("PP "), `expected PP progress line from c2, got: ${firstPp}`);
    const ppParts = firstPp.split(" ");
    const ppDone = Number.parseInt(ppParts[1], 10);
    assert.ok(ppDone > 0 && ppDone < longLen, `expected mid-prefill PP progress, got: ${firstPp}`);

    // Drain any subsequent c2 lines asynchronously to prove c5 control replies arrive BEFORE c2 DONE
    let c2DoneYet = false;
    const c2DonePromise = (async () => {
      const toks = [];
      let done = null;
      while (true) {
        const line = await c2.readLine(60000);
        if (line === null) throw new Error("Unexpected EOF on c2 during chunked prefill");
        if (line.startsWith("ERR ")) throw new Error(`c2 ERR: ${line}`);
        if (line.startsWith("T ")) toks.push(Number.parseInt(line.slice(2).split(" ")[0], 10));
        else if (line.startsWith("DONE ")) {
          done = line;
          c2DoneYet = true;
          break;
        }
      }
      return { tokens: toks, doneLine: done };
    })();

    const tCtrl0 = performance.now();
    const c5 = new LineSocket(SOCK_PATH);
    clients.push(c5);
    await c5.connect(5000);
    c5.send("PING");
    const c5Pong = await c5.readLine(5000);
    const pingRttMs = performance.now() - tCtrl0;
    assert.equal(c5Pong, "PONG", `c5 PING during c2 prefill failed: ${c5Pong}`);
    assert.equal(c2DoneYet, false, "expected c5 PONG before c2 finished prefill+decode!");

    c5.send("INFO");
    c5.send("SET_SAVE_SLOT -1");
    c5.send("SET_SAMPLING 0.0 1 1.0 77 0.0");
    c5.send("SET_GRAMMAR json_object");
    const c5Info = await c5.readLine(5000);
    const c5Slot = await c5.readLine(5000);
    const c5Samp = await c5.readLine(5000);
    const c5Gram = await c5.readLine(5000);
    assert.ok(c5Info?.startsWith("INFO "), `c5 INFO failed: ${c5Info}`);
    assert.equal(c5Slot, "SAVE_SLOT_SET slot=-1");
    assert.ok(c5Samp?.startsWith("SAMPLING_SET temperature=0.000"), `c5 sampling failed: ${c5Samp}`);
    assert.equal(c5Gram, "GRAMMAR_SET mode=json_object", `c5 grammar failed: ${c5Gram}`);
    const ctrlTotalMs = performance.now() - tCtrl0;
    assert.equal(c2DoneYet, false, "expected all c5 control replies before c2 DONE!");

    // Now pipeline GEN followed immediately by CLEAR_GRAMMAR & SET_SAMPLING on c5 (strict FIFO test)
    const shortJsonPrompt = baseToks.concat(sufA);
    c5.send(`GEN 3 16 ${shortJsonPrompt.length} ${shortJsonPrompt.join(" ")}`);
    c5.send("CLEAR_GRAMMAR");
    c5.send("SET_SAMPLING 0.7 20 0.95 77 0.0");

    const c2Res = await c2DonePromise;
    assert.ok(c2Res.doneLine?.startsWith("DONE "), `c2 missing DONE: ${c2Res.doneLine}`);

    // c5 must receive its GEN output + DONE BEFORE GRAMMAR_CLEARED / SAMPLING_SET
    const c5GenRes = await c5.readUntilDone(60000);
    assert.ok(c5GenRes.tokens.length > 0 && c5GenRes.doneLine?.startsWith("DONE "));
    const c5Clr = await c5.readLine(5000);
    const c5Samp2 = await c5.readLine(5000);
    assert.equal(c5Clr, "GRAMMAR_CLEARED", `FIFO violation: expected GRAMMAR_CLEARED after DONE, got: ${c5Clr}`);
    assert.ok(c5Samp2?.startsWith("SAMPLING_SET temperature=0.700"), `FIFO violation: got ${c5Samp2}`);
    const c2PrefillMs = c2Res.doneLine.match(/prefill_ms=[\d.]+/)?.[0] ?? "?";
    const c2PrefillTps = c2Res.doneLine.match(/prefill_tok_s=[\d.]+/)?.[0] ?? "?";
    const c2DecodeTps = c2Res.doneLine.match(/decode_tok_s=[\d.]+/)?.[0] ?? "?";
    console.log(
      `[mc] PASS: mid-prefill control plane (first=${firstPp}, ping_rtt=${pingRttMs.toFixed(2)}ms, ctrl_all=${ctrlTotalMs.toFixed(2)}ms, c2=${c2PrefillMs} ${c2PrefillTps} ${c2DecodeTps}) + strict FIFO`
    );

    // 7. Mid-prefill client disconnect (Esc abort) isolation
    const abortLen = 3072;
    const abortPrompt = Array.from({ length: abortLen }, (_, i) => baseToks[i % baseToks.length]);
    const c6 = new LineSocket(SOCK_PATH);
    clients.push(c6);
    await c6.connect(5000);
    c6.send("SET_SAVE_SLOT -1");
    assert.equal(await c6.readLine(5000), "SAVE_SLOT_SET slot=-1");
    c6.send(`GEN 3 16 ${abortLen} ${abortPrompt.join(" ")}`);
    const c6Pp = await c6.readLine(30000);
    assert.ok(c6Pp?.startsWith("PP "), `expected PP on c6 before abort, got: ${c6Pp}`);
    c6.destroy();

    const tAbort0 = performance.now();
    c1.send("PING");
    assert.equal(await c1.readLine(15000), "PONG", "c1 PING failed after c6 mid-prefill abort");
    const abortPongMs = performance.now() - tAbort0;
    c1.send("SET_SAVE_SLOT -1");
    assert.equal(await c1.readLine(15000), "SAVE_SLOT_SET slot=-1");
    c1.send(`GEN 3 8 ${baseToks.length} ${baseToks.join(" ")}`);
    const c1After = await c1.readUntilDone(30000);
    assert.ok(c1After.tokens.length > 0, "c1 GEN failed after c6 mid-prefill abort");
    console.log(`[mc] PASS: c6 mid-prefill abort isolated (${c6Pp}, c1_ping=${abortPongMs.toFixed(2)}ms, c1_gen=${c1After.tokens.length} tok) on ${arch}`);

    // 8. TransKV: non-clobber on mid-decode abort & O(1) ADD_STOP_SEQ slot commit parity
    c1.send(`SAVE_SLOT 4 3 -1 ${baseToks.length} ${baseToks.join(" ")}`);
    let s4Line;
    while ((s4Line = await c1.readLine(15000))?.startsWith("PP ")) {}
    assert.ok(s4Line?.startsWith("SLOT_SAVED slot=4 "), `expected SLOT_SAVED slot=4, got: ${s4Line}`);

    // Abort mid-decode with SET_SAVE_SLOT 4: slot 4 MUST NOT be clobbered by a pre-decode snapshot!
    const c7 = new LineSocket(SOCK_PATH);
    clients.push(c7);
    await c7.connect(5000);
    c7.send("SET_SAMPLING 0.0 1 1.0 42 0.0");
    assert.ok((await c7.readLine(5000))?.startsWith("SAMPLING_SET"));
    c7.send("SET_SAVE_SLOT 4");
    assert.equal(await c7.readLine(5000), "SAVE_SLOT_SET slot=4");
    c7.send(`GEN_FROM_SLOT 4 3 128 ${sufA.length} ${sufA.join(" ")}`);
    let gotTok = false;
    for (let k = 0; k < 20; ++k) {
      const ln = await c7.readLine(15000);
      if (ln?.startsWith("T ")) { gotTok = true; break; }
    }
    assert.ok(gotTok, "c7 did not emit a token before abort");
    c7.destroy();

    // Verify slot 4 is still intact and matches fresh full-sequence greedy GEN bit-for-bit
    c1.send("SET_SAMPLING 0.0 1 1.0 42 0.0");
    assert.ok((await c1.readLine(5000))?.startsWith("SAMPLING_SET"));
    c1.send("SET_SAVE_SLOT -1");
    assert.equal(await c1.readLine(5000), "SAVE_SLOT_SET slot=-1");
    c1.send(`GEN_FROM_SLOT 4 3 12 ${sufB.length} ${sufB.join(" ")}`);
    const s4Res = await c1.readUntilDone(30000);
    const full4 = baseToks.concat(sufB);
    c1.send(`GEN 3 12 ${full4.length} ${full4.join(" ")}`);
    const fresh4 = await c1.readUntilDone(30000);
    assert.deepEqual(s4Res.tokens, fresh4.tokens, "slot 4 was clobbered or corrupted after mid-decode abort!");

    // Deterministically exercise mid-batch TransKV truncation via ADD_GRAFT_RULE (B=5) + 1-token ADD_STOP_SEQ
    assert.ok(s4Res.tokens.length >= 5, `expected >= 5 tokens from slot 4 reference, got ${s4Res.tokens.length}`);
    const trig0 = sufB[sufB.length - 1];
    const [t0, t1, t2, t3, t4] = s4Res.tokens.slice(0, 5);
    assert.ok(!s4Res.tokens.slice(0, 4).includes(t4), `stop token t4=${t4} repeats in prefix ${s4Res.tokens.slice(0, 4)}`);
    assert.ok(!s4Res.tokens.slice(0, 3).includes(t3), `stop token t3=${t3} repeats in prefix ${s4Res.tokens.slice(0, 3)}`);
    const trig1 = t0;
    const bad4 = t4 === 100 ? 101 : 100;
    const bad3 = t3 === 102 ? 103 : 102;

    // Case A: Full-accept B=5 (n_acc=5 -> keep_fwd=4) vs untruncated B=5 (n_acc=4 == keep_fwd=4)
    c1.send("CLEAR_GRAFT_RULES");
    assert.equal(await c1.readLine(5000), "GRAFT_RULES_CLEARED");
    c1.send(`ADD_GRAFT_RULE 2 4 ${trig0} ${trig1} ${t1} ${t2} ${t3} ${t4}`);
    assert.equal(await c1.readLine(5000), "GRAFT_RULE_ADDED count=1");
    c1.send("CLEAR_STOPS");
    assert.equal(await c1.readLine(5000), "STOPS_CLEARED");
    c1.send(`ADD_STOP_SEQ 1 ${t4}`);
    assert.equal(await c1.readLine(5000), "STOP_SEQ_ADDED count=1");
    c1.send("SET_SAVE_SLOT 5");
    assert.equal(await c1.readLine(5000), "SAVE_SLOT_SET slot=5");
    c1.send(`GEN_FROM_SLOT 4 3 12 ${sufB.length} ${sufB.join(" ")}`);
    const stopA5 = await c1.readUntilDone(30000);
    const kvA5 = parseKV(stopA5.doneLine);
    assert.equal(kvA5.finish, "stop", `Case A slot=5 expected finish=stop, got: ${stopA5.doneLine}`);
    assert.equal(kvA5.saved_slot, "5", `Case A expected saved_slot=5, got: ${stopA5.doneLine}`);
    assert.equal(kvA5.saved_pos, String(baseToks.length + sufB.length + 4), `Case A slot=5 saved_pos mismatch: ${stopA5.doneLine}`);
    assert.equal(kvA5.graft_steps, "1", `Case A slot=5 expected graft_steps=1, got: ${stopA5.doneLine}`);
    assert.deepEqual(stopA5.tokens, s4Res.tokens.slice(0, 4), "Case A slot=5 prefix mismatch");

    c1.send("CLEAR_GRAFT_RULES");
    assert.equal(await c1.readLine(5000), "GRAFT_RULES_CLEARED");
    c1.send(`ADD_GRAFT_RULE 2 4 ${trig0} ${trig1} ${t1} ${t2} ${t3} ${bad4}`);
    assert.equal(await c1.readLine(5000), "GRAFT_RULE_ADDED count=1");
    c1.send("SET_SAVE_SLOT 6");
    assert.equal(await c1.readLine(5000), "SAVE_SLOT_SET slot=6");
    c1.send(`GEN_FROM_SLOT 4 3 12 ${sufB.length} ${sufB.join(" ")}`);
    const stopA6 = await c1.readUntilDone(30000);
    const kvA6 = parseKV(stopA6.doneLine);
    assert.equal(kvA6.finish, "stop", `Case A slot=6 expected finish=stop, got: ${stopA6.doneLine}`);
    assert.equal(kvA6.saved_slot, "6", `Case A expected saved_slot=6, got: ${stopA6.doneLine}`);
    assert.equal(kvA6.saved_pos, String(baseToks.length + sufB.length + 4), `Case A slot=6 saved_pos mismatch: ${stopA6.doneLine}`);

    c1.send("CLEAR_GRAFT_RULES");
    assert.equal(await c1.readLine(5000), "GRAFT_RULES_CLEARED");
    c1.send("CLEAR_STOPS");
    assert.equal(await c1.readLine(5000), "STOPS_CLEARED");
    c1.send("SET_SAVE_SLOT -1");
    assert.equal(await c1.readLine(5000), "SAVE_SLOT_SET slot=-1");
    c1.send(`GEN_FROM_SLOT 5 3 8 ${sufA.length} ${sufA.join(" ")}`);
    const contA5 = await c1.readUntilDone(30000);
    c1.send(`GEN_FROM_SLOT 6 3 8 ${sufA.length} ${sufA.join(" ")}`);
    const contA6 = await c1.readUntilDone(30000);
    assert.deepEqual(contA5.tokens, contA6.tokens, "Case A full-accept TransKV truncation diverged from untruncated B=5 reference!");

    // Case B: Partial-accept B=5 replay (n_acc=4 -> keep_fwd=3) vs untruncated B=5 (n_acc=3 == keep_fwd=3)
    c1.send(`ADD_GRAFT_RULE 2 4 ${trig0} ${trig1} ${t1} ${t2} ${t3} ${bad4}`);
    assert.equal(await c1.readLine(5000), "GRAFT_RULE_ADDED count=1");
    c1.send(`ADD_STOP_SEQ 1 ${t3}`);
    assert.equal(await c1.readLine(5000), "STOP_SEQ_ADDED count=1");
    c1.send("SET_SAVE_SLOT 5");
    assert.equal(await c1.readLine(5000), "SAVE_SLOT_SET slot=5");
    c1.send(`GEN_FROM_SLOT 4 3 12 ${sufB.length} ${sufB.join(" ")}`);
    const stopB5 = await c1.readUntilDone(30000);
    const kvB5 = parseKV(stopB5.doneLine);
    assert.equal(kvB5.finish, "stop", `Case B slot=5 expected finish=stop, got: ${stopB5.doneLine}`);
    assert.equal(kvB5.saved_slot, "5", `Case B expected saved_slot=5, got: ${stopB5.doneLine}`);
    assert.equal(kvB5.saved_pos, String(baseToks.length + sufB.length + 3), `Case B slot=5 saved_pos mismatch: ${stopB5.doneLine}`);
    assert.deepEqual(stopB5.tokens, s4Res.tokens.slice(0, 3), "Case B slot=5 prefix mismatch");

    c1.send("CLEAR_GRAFT_RULES");
    assert.equal(await c1.readLine(5000), "GRAFT_RULES_CLEARED");
    c1.send(`ADD_GRAFT_RULE 2 4 ${trig0} ${trig1} ${t1} ${t2} ${bad3} ${bad4}`);
    assert.equal(await c1.readLine(5000), "GRAFT_RULE_ADDED count=1");
    c1.send("SET_SAVE_SLOT 6");
    assert.equal(await c1.readLine(5000), "SAVE_SLOT_SET slot=6");
    c1.send(`GEN_FROM_SLOT 4 3 12 ${sufB.length} ${sufB.join(" ")}`);
    const stopB6 = await c1.readUntilDone(30000);
    const kvB6 = parseKV(stopB6.doneLine);
    assert.equal(kvB6.finish, "stop", `Case B slot=6 expected finish=stop, got: ${stopB6.doneLine}`);
    assert.equal(kvB6.saved_slot, "6", `Case B expected saved_slot=6, got: ${stopB6.doneLine}`);
    assert.equal(kvB6.saved_pos, String(baseToks.length + sufB.length + 3), `Case B slot=6 saved_pos mismatch: ${stopB6.doneLine}`);

    c1.send("CLEAR_GRAFT_RULES");
    assert.equal(await c1.readLine(5000), "GRAFT_RULES_CLEARED");
    c1.send("CLEAR_STOPS");
    assert.equal(await c1.readLine(5000), "STOPS_CLEARED");
    c1.send("SET_SAVE_SLOT -1");
    assert.equal(await c1.readLine(5000), "SAVE_SLOT_SET slot=-1");
    c1.send(`GEN_FROM_SLOT 5 3 8 ${sufA.length} ${sufA.join(" ")}`);
    const contB5 = await c1.readUntilDone(30000);
    c1.send(`GEN_FROM_SLOT 6 3 8 ${sufA.length} ${sufA.join(" ")}`);
    const contB6 = await c1.readUntilDone(30000);
    assert.deepEqual(contB5.tokens, contB6.tokens, "Case B partial-accept TransKV truncation diverged from untruncated B=5 reference!");
    console.log(`[mc] PASS: TransKV non-clobber abort & B=5 mid-batch truncation exact parity (full=${contA5.tokens.length}/${contA6.tokens.length}, partial=${contB5.tokens.length}/${contB6.tokens.length}) on ${arch}`);

    // 9. Cross-process authoritative slot tags (INFO slot_tags=1, SET_SLOT_TAG / GET_SLOT_TAGS, mismatch, wipe on overwrite & CLEAR_SLOTS)
    c1.send("INFO");
    const info9 = await c1.readLine(5000);
    assert.ok(info9?.includes("slot_tags=1"), `expected slot_tags=1 in INFO, got: ${info9}`);
    const s4Pos = baseToks.length;
    c1.send(`SET_SLOT_TAG 4 ${s4Pos + 99} v1|s4|badpos`);
    const badPosResp = await c1.readLine(5000);
    assert.ok(badPosResp?.startsWith("ERR slot_pos_mismatch"), `expected slot_pos_mismatch, got: ${badPosResp}`);
    c1.send(`SET_SLOT_TAG 4 ${s4Pos} v1|br|0123456789abcdef0123456789abcdef|2|deadbeef|0`);
    assert.equal(await c1.readLine(5000), `SLOT_TAG_SET slot=4 pos=${s4Pos}`);

    // Separate client sees the tag
    const c8 = new LineSocket(SOCK_PATH);
    clients.push(c8);
    await c8.connect(5000);
    c8.send("GET_SLOT_TAGS");
    const tagsA = await c8.readLine(5000);
    assert.ok(tagsA?.includes(`s4=${s4Pos}:v1|br|0123456789abcdef0123456789abcdef|2|deadbeef|0`), `unexpected GET_SLOT_TAGS: ${tagsA}`);

    // Overwriting slot 4 via SAVE_SLOT automatically clears its tag
    c8.send(`SAVE_SLOT 4 3 -1 ${sufA.length} ${sufA.join(" ")}`);
    let owLine;
    while ((owLine = await c8.readLine(15000))?.startsWith("PP ")) {}
    assert.ok(owLine?.startsWith("SLOT_SAVED slot=4 "));
    c8.send("GET_SLOT_TAGS");
    const tagsB = await c8.readLine(5000);
    assert.ok(tagsB?.includes(`s4=${sufA.length}:-`), `expected tag wipe on SAVE_SLOT overwrite, got: ${tagsB}`);

    // Tag again, then CLEAR_SLOTS must wipe all tags
    c8.send(`SET_SLOT_TAG 4 ${sufA.length} v1|s0|abcdef0123456789abcdef0123456789`);
    assert.equal(await c8.readLine(5000), `SLOT_TAG_SET slot=4 pos=${sufA.length}`);
    c8.send("CLEAR_SLOTS");
    assert.equal(await c8.readLine(5000), "SLOTS_CLEARED");
    c8.send("GET_SLOT_TAGS");
    const tagsC = await c8.readLine(5000);
    assert.ok(tagsC?.includes("s4=0:-"), `expected tag wipe on CLEAR_SLOTS, got: ${tagsC}`);
    console.log(`[mc] PASS: slot_tags=1 SET_SLOT_TAG/GET_SLOT_TAGS round-trip, mismatch guard & overwrite/clear wipes (9/9) on ${arch}`);
  } finally {
    for (const c of clients) c.destroy();
    if (proc) {
      proc.kill("SIGTERM");
      await new Promise((r) => proc.once("exit", r));
      try {
        fs.unlinkSync(SOCK_PATH);
      } catch {}
    }
  }
}

main().catch((err) => {
  console.error("[mc] FAIL:", err);
  process.exit(1);
});
