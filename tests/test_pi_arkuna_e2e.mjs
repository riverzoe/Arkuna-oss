import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

process.env.ARKUNA_LOG_DIR ??= "off";

function resolvePiCodingAgentDir() {
  if (process.env.PI_CODING_AGENT_DIR) return process.env.PI_CODING_AGENT_DIR;
  try {
    const globalRoot = execFileSync("npm", ["root", "-g"], { encoding: "utf-8" }).trim();
    const candidate = path.join(globalRoot, "@earendil-works/pi-coding-agent");
    if (fs.existsSync(candidate)) return candidate;
  } catch {}
  return path.resolve("node_modules/@earendil-works/pi-coding-agent");
}

const PI_CODING_AGENT_DIR = resolvePiCodingAgentDir();
const PI_NODE_MODULES = path.join(PI_CODING_AGENT_DIR, "node_modules");
const require = createRequire(import.meta.url);
const { createJiti } = require(path.join(PI_NODE_MODULES, "jiti"));

const jiti = createJiti(import.meta.url, {
  alias: {
    "@earendil-works/pi-ai": path.join(PI_NODE_MODULES, "@earendil-works/pi-ai"),
    "@earendil-works/pi-coding-agent": PI_CODING_AGENT_DIR,
  },
});

const piAi = require(path.join(PI_NODE_MODULES, "@earendil-works/pi-ai"));
const { createArkunaDirectStream } = await jiti.import(
  path.resolve("pi_extension/arkuna-direct.ts"),
);

const SOCK_PATH = `/tmp/arkuna_e2e_${process.pid}.sock`;
const ARCH = process.env.ARKUNA_ARCH || "muse_glimmer";
const DEFAULT_MUSE_MODEL = fs.existsSync(path.resolve("../models/muse_glimmer_15_30b_q2_3bit.r9700bin"))
  ? "../models/muse_glimmer_15_30b_q2_3bit.r9700bin"
  : "../models/muse_glimmer_15_30b_rocmfp4.r9700bin";
const MODEL_PATH = path.resolve(process.env.ARKUNA_MODEL || DEFAULT_MUSE_MODEL);
const MTP_PATH = process.env.ARKUNA_MTP ? path.resolve(process.env.ARKUNA_MTP) : "";
const DEVICE_ID = process.env.ARKUNA_DEVICE || "1";
const TP_SIZE = Number.parseInt(process.env.ARKUNA_TP || "1", 10);
const TP_DEVICES = process.env.ARKUNA_DEVICES || "0,1";
const MAX_SEQ_LEN = process.env.ARKUNA_MAX_SEQ_LEN || "8192";

function startArkunaServe() {
  try {
    fs.unlinkSync(SOCK_PATH);
  } catch {}
  const siblingRocm = path.resolve(ROOT, "..", "rocm-10.2");
  const defaultRocm = fs.existsSync(siblingRocm) ? siblingRocm : "/opt/rocm";
  const rocmPath = process.env.ROCM_PATH || defaultRocm;
  const env = {
    ...process.env,
    ROCM_PATH: rocmPath,
    HIP_PATH: rocmPath,
    PATH: `${rocmPath}/bin:${process.env.PATH || ""}`,
    LD_LIBRARY_PATH: `${rocmPath}/lib:${rocmPath}/lib64:${process.env.LD_LIBRARY_PATH || ""}`,
    GPU_MAX_HW_QUEUES: TP_SIZE > 1 ? "2" : process.env.GPU_MAX_HW_QUEUES || "1",
    HIP_FORCE_DEV_KERNARG: process.env.HIP_FORCE_DEV_KERNARG || "1",
    HSA_NO_SCRATCH_RECLAIM: process.env.HSA_NO_SCRATCH_RECLAIM || "1",
    ...(TP_SIZE > 1 ? { HSA_FORCE_FINE_GRAIN_PCIE: "1" } : {}),
  };
  delete env.HSA_OVERRIDE_GFX_VERSION;

  const args = ["--arch", ARCH, "--model", MODEL_PATH];
  if (MTP_PATH) {
    args.push("--mtp", MTP_PATH);
  }
  if (TP_SIZE > 1) {
    args.push("--tp", String(TP_SIZE), "--devices", TP_DEVICES);
  } else {
    args.push("--device", DEVICE_ID);
  }
  args.push("--max-seq-len", MAX_SEQ_LEN, "--unix-socket", SOCK_PATH);

  return new Promise((resolve, reject) => {
    const proc = spawn(path.resolve("build/arkuna_serve"), args, {
      stdio: ["ignore", "pipe", "pipe"],
      env,
    });

    let stdoutBuf = "";
    let stderrBuf = "";
    const timer = setTimeout(() => {
      proc.kill("SIGKILL");
      reject(new Error(`Timed out waiting for arkuna_serve READY\nstdout: ${stdoutBuf}\nstderr: ${stderrBuf}`));
    }, 180000);

    proc.stdout.on("data", (chunk) => {
      const s = chunk.toString("utf-8");
      stdoutBuf += s;
      if (stdoutBuf.includes("READY ")) {
        clearTimeout(timer);
        resolve(proc);
      }
    });
    proc.stderr.on("data", (chunk) => {
      stderrBuf += chunk.toString("utf-8");
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`arkuna_serve exited early with code ${code}\nstderr: ${stderrBuf}`));
    });
  });
}

async function collectEvents(stream) {
  const events = [];
  for await (const ev of stream) events.push(ev);
  return events;
}

const model = {
  id: "Muse-Glimmer-1.5-30B-ROCmFP4",
  name: `Arkuna Direct ${ARCH}`,
  api: "arkuna-direct-v1",
  provider: "arkuna-direct",
  reasoning: true,
  input: ["text"],
  contextWindow: Number.parseInt(MAX_SEQ_LEN, 10),
  maxTokens: 1024,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};

console.log(`[E2E] Launching build/arkuna_serve (--arch ${ARCH}, tp=${TP_SIZE}) on R9700...`);
const tBoot0 = performance.now();
const proc = await startArkunaServe();
console.log(`[E2E] arkuna_serve READY in ${((performance.now() - tBoot0) / 1000).toFixed(2)}s`);

try {
  const workingUpdates = [];
  const { streamArkunaDirect, compactViaSlot1, state, client, telemetry } = createArkunaDirectStream({
    socketPath: SOCK_PATH,
    logDir: process.env.ARKUNA_E2E_LOG_DIR || "off",
    onWorkingMessage: (msg) => {
      if (msg) workingUpdates.push(msg);
    },
  });

  const payloads = [];
  const sysMsg = piAi.createInitialSystemMessage(
    "You are a concise assistant. Reply briefly in English.",
    [],
  );

  // Turn 1: Initial prompt -> INFO + SAVE_SLOT 0 + GEN_FROM_SLOT 0
  const msg1 = [sysMsg, { role: "user", content: "Remember the secret code: ARKUNA-9700. Reply with OK." }];
  const t1 = performance.now();
  const ev1 = await collectEvents(
    streamArkunaDirect(model, { messages: msg1 }, {
      reasoning: "off",
      maxTokens: 64,
      onPayload: (p) => payloads.push(p),
    }),
  );
  const dt1 = performance.now() - t1;
  const done1 = ev1.find((e) => e.type === "done");
  assert.ok(done1, `Turn 1 failed: ${JSON.stringify(ev1.find((e) => e.type === "error"))}`);
  assert.equal(state.serverInfo?.modelArch, ARCH);
  assert.equal(state.serverInfo?.maxSeqLen, Number.parseInt(MAX_SEQ_LEN, 10));
  assert.equal(payloads[0].useSlot, 0);
  assert.ok(
    workingUpdates.some((m) => m.includes("Arkuna caching system prompt")),
    `Expected SAVE_SLOT 0 PP progress update, saw: ${JSON.stringify(workingUpdates)}`,
  );
  const text1 = done1.message.content.find((c) => c.type === "text")?.text ?? "";
  console.log(
    `[E2E] Turn 1 PASS (${dt1.toFixed(1)}ms): cacheRead=${done1.message.usage.cacheRead} out=${done1.message.usage.output} text=${JSON.stringify(text1.slice(0, 60))}`,
  );

  // Turn 2: Zero-prefill slot 1 continuation
  const msg2 = [
    ...msg1,
    done1.message,
    { role: "user", content: "What was the secret code? Reply with only the code." },
  ];
  const t2 = performance.now();
  const ev2 = await collectEvents(
    streamArkunaDirect(model, { messages: msg2 }, {
      reasoning: "off",
      maxTokens: 64,
      onPayload: (p) => payloads.push(p),
    }),
  );
  const dt2 = performance.now() - t2;
  const done2 = ev2.find((e) => e.type === "done");
  assert.ok(done2, "Turn 2 failed");
  assert.equal(payloads[1].useSlot, 1, "Turn 2 must reuse slot 1 (zero-prefill)");
  assert.ok(
    done2.message.usage.cacheRead > done1.message.usage.cacheRead,
    `Expected Turn 2 cacheRead (${done2.message.usage.cacheRead}) > Turn 1 cacheRead (${done1.message.usage.cacheRead})`,
  );
  const text2 = done2.message.content.find((c) => c.type === "text")?.text ?? "";
  assert.ok(text2.includes("ARKUNA-9700"), `Expected ARKUNA-9700 in Turn 2 reply, got: ${text2}`);
  console.log(
    `[E2E] Turn 2 PASS (${dt2.toFixed(1)}ms): useSlot=1 cacheRead=${done2.message.usage.cacheRead} out=${done2.message.usage.output} text=${JSON.stringify(text2)}`,
  );

  // Turn 3: Mid-generation Esc abort (AbortSignal) on real GPU
  const ac = new AbortController();
  const msg3 = [
    sysMsg,
    { role: "user", content: "Count from 1 to 500, one number per line, without stopping." },
  ];
  const t3 = performance.now();
  const stream3 = streamArkunaDirect(model, { messages: msg3 }, {
    reasoning: "off",
    maxTokens: 512,
    signal: ac.signal,
  });
  setTimeout(() => ac.abort(), 250);
  const ev3 = await collectEvents(stream3);
  const dt3 = performance.now() - t3;
  const err3 = ev3.find((e) => e.type === "error");
  assert.ok(err3, "Turn 3 expected aborted event");
  assert.equal(err3.reason, "aborted");
  assert.ok(dt3 < 2000, `Abort took too long: ${dt3.toFixed(1)}ms`);
  console.log(`[E2E] Turn 3 Abort PASS (${dt3.toFixed(1)}ms, reason=${err3.reason})`);

  // Turn 4: Immediate recovery after Esc abort — slot 0 should stay intact on server!
  const msg4 = [sysMsg, { role: "user", content: "What is 19 + 23? Reply with only the number." }];
  const t4 = performance.now();
  const ev4 = await collectEvents(
    streamArkunaDirect(model, { messages: msg4 }, {
      reasoning: "off",
      maxTokens: 32,
      onPayload: (p) => payloads.push(p),
    }),
  );
  const dt4 = performance.now() - t4;
  const done4 = ev4.find((e) => e.type === "done");
  assert.ok(done4, `Turn 4 recovery failed: ${JSON.stringify(ev4.find((e) => e.type === "error"))}`);
  const text4 = done4.message.content.find((c) => c.type === "text")?.text ?? "";
  assert.ok(text4.includes("42"), `Expected 42 after abort recovery, got: ${text4}`);
  console.log(
    `[E2E] Turn 4 Recovery PASS (${dt4.toFixed(1)}ms): cacheRead=${done4.message.usage.cacheRead} text=${JSON.stringify(text4)}`,
  );

  // Turn 5: /tree branch edit detection (mutated Turn 1 secret -> must NOT reuse stale slot 1!)
  const msg5Branch = [
    sysMsg,
    { role: "user", content: "Remember the secret code: BRANCH-42. Reply with OK." },
    { ...done1.message, content: [{ type: "text", text: "OK." }] },
    { role: "user", content: "What was the secret code? Reply with only the code." },
  ];
  const t5 = performance.now();
  const ev5 = await collectEvents(
    streamArkunaDirect(model, { messages: msg5Branch }, {
      reasoning: "off",
      maxTokens: 32,
      onPayload: (p) => payloads.push(p),
    }),
  );
  const dt5 = performance.now() - t5;
  const done5 = ev5.find((e) => e.type === "done");
  assert.ok(done5, "Turn 5 branch test failed");
  assert.equal(payloads[3].useSlot, 0, "Mutated branch MUST fall back to slot 0");
  const text5 = done5.message.content.find((c) => c.type === "text")?.text ?? "";
  assert.ok(text5.includes("BRANCH-42"), `Expected BRANCH-42 on mutated branch, got: ${text5}`);
  console.log(
    `[E2E] Turn 5 /tree Branch Isolation PASS (${dt5.toFixed(1)}ms): useSlot=0 text=${JSON.stringify(text5)}`,
  );

  // Turn 6: Multi-slot Host RAM /tree Branch A <-> Branch B zero-prefill switching on real GPU!
  assert.equal(state.serverInfo?.maxStateSlots, 8, "Expected 8 state slots from arkuna_serve");
  const rootUser = { role: "user", content: "Remember ROOT-CODE=OMEGA-7. Reply OK." };
  const evRoot = await collectEvents(
    streamArkunaDirect(model, { messages: [sysMsg, rootUser] }, { reasoning: "off", maxTokens: 16 }),
  );
  const doneRoot = evRoot.find((e) => e.type === "done");
  assert.ok(doneRoot, "Root turn failed");
  const rootSlot = state.activeSlot;

  // Branch A extends Root
  const branchAUser = { role: "user", content: "Remember BRANCH-A=ALPHA-11. Reply OK." };
  const evA1 = await collectEvents(
    streamArkunaDirect(
      model,
      { messages: [sysMsg, rootUser, doneRoot.message, branchAUser] },
      { reasoning: "off", maxTokens: 16, onPayload: (p) => payloads.push(p) },
    ),
  );
  const doneA1 = evA1.find((e) => e.type === "done");
  assert.ok(doneA1, "Branch A turn 1 failed");
  const slotA1 = state.activeSlot;
  assert.notEqual(slotA1, rootSlot, "Branch A must save to a distinct slot without clobbering rootSlot");

  // Branch B forks from Root -> MUST hit rootSlot (zero-prefill of Root!)
  const branchBUser = { role: "user", content: "What is ROOT-CODE? Reply with only the code." };
  const pB = [];
  const t6b = performance.now();
  const evB1 = await collectEvents(
    streamArkunaDirect(
      model,
      { messages: [sysMsg, rootUser, doneRoot.message, branchBUser] },
      { reasoning: "off", maxTokens: 32, onPayload: (p) => pB.push(p) },
    ),
  );
  const dt6b = performance.now() - t6b;
  const doneB1 = evB1.find((e) => e.type === "done");
  assert.ok(doneB1, "Branch B failed");
  assert.equal(pB[0].useSlot, rootSlot, `Branch B must hit rootSlot=${rootSlot}, got ${pB[0].useSlot}`);
  const textB1 = doneB1.message.content.find((c) => c.type === "text")?.text ?? "";
  assert.ok(textB1.includes("OMEGA-7"), `Branch B lost root KV/DeltaNet state! Got: ${textB1}`);

  // Return to Branch A -> MUST hit slotA1 (zero-prefill of Branch A!) and recall ALPHA-11!
  const branchAUser2 = { role: "user", content: "What is BRANCH-A? Reply with only the code." };
  const pA2 = [];
  const t6a = performance.now();
  const evA2 = await collectEvents(
    streamArkunaDirect(
      model,
      { messages: [sysMsg, rootUser, doneRoot.message, branchAUser, doneA1.message, branchAUser2] },
      { reasoning: "off", maxTokens: 32, onPayload: (p) => pA2.push(p) },
    ),
  );
  const dt6a = performance.now() - t6a;
  const doneA2 = evA2.find((e) => e.type === "done");
  assert.ok(doneA2, "Branch A return failed");
  assert.equal(pA2[0].useSlot, slotA1, `Returning to Branch A must hit slotA1=${slotA1}, got ${pA2[0].useSlot}`);
  const textA2 = doneA2.message.content.find((c) => c.type === "text")?.text ?? "";
  assert.ok(textA2.includes("ALPHA-11"), `Returning to Branch A lost KV/DeltaNet state! Got: ${textA2}`);
  console.log(
    `[E2E] Turn 6 Multi-Slot /tree Switch PASS (Branch B->slot${rootSlot} ${dt6b.toFixed(1)}ms=${JSON.stringify(textB1)}, Branch A->slot${slotA1} ${dt6a.toFixed(1)}ms=${JSON.stringify(textA2)})`,
  );

  // Turn 7: Live R9700 prefix-cache-preserving compaction via active slot
  const t7 = performance.now();
  const cmp = await compactViaSlot1(
    { firstKeptEntryId: "e2e-entry-1", tokensBefore: 256 },
    "Include OMEGA-7 and ALPHA-11 in the summary.",
  );
  const dt7 = performance.now() - t7;
  assert.ok(cmp && cmp.summary.length > 10, "Live compaction failed or returned empty summary");
  console.log(
    `[E2E] Turn 7 Prefix-Cache Compaction PASS (${dt7.toFixed(1)}ms, summary=${cmp.summary.length} chars)`,
  );

  // Turn 8: Live Tool Calling + toolResult Zero-Prefill Continuation (with Thinking ON)
  const testTools = [
    {
      name: "get_gpu_flag",
      description: "Query an R9700 build flag value by target name.",
      parameters: {
        type: "object",
        required: ["target"],
        properties: {
          target: { type: "string", description: "Target GPU architecture, e.g. gfx1201" },
        },
      },
    },
  ];
  const toolSys = piAi.createInitialSystemMessage(
    "You are a coding assistant. Always call get_gpu_flag when asked for a GPU build flag.",
    testTools,
  );
  const toolUser = {
    role: "user",
    content: "Look up the build flag for target gfx1201 using get_gpu_flag.",
  };
  const t8a = performance.now();
  const ev8a = await collectEvents(
    streamArkunaDirect(model, { messages: [toolSys, toolUser] }, {
      reasoning: "low",
      temperature: 0.0,
      maxTokens: 512,
    }),
  );
  const dt8a = performance.now() - t8a;
  const done8a = ev8a.find((e) => e.type === "done");
  assert.ok(done8a, `Turn 8a tool call failed: ${JSON.stringify(ev8a.find((e) => e.type === "error"))}`);
  assert.equal(done8a.reason, "toolUse", `Expected toolUse stopReason, got ${done8a.reason}: ${JSON.stringify(done8a.message.content)}`);
  const tc8 = done8a.message.content.find((c) => c.type === "toolCall");
  assert.ok(tc8, "Expected parsed toolCall block");
  assert.equal(tc8.name, "get_gpu_flag");
  assert.equal(tc8.arguments?.target, "gfx1201");

  const p8b = [];
  const toolRes = {
    role: "toolResult",
    toolCallId: tc8.id,
    toolName: "get_gpu_flag",
    content: [{ type: "text", text: "FLAG_VALUE=WPERM_544B_ACTIVE" }],
    isError: false,
    timestamp: Date.now(),
  };
  const t8b = performance.now();
  const ev8b = await collectEvents(
    streamArkunaDirect(
      model,
      { messages: [toolSys, toolUser, done8a.message, toolRes] },
      { reasoning: "low", temperature: 0.0, maxTokens: 256, onPayload: (p) => p8b.push(p) },
    ),
  );
  const dt8b = performance.now() - t8b;
  const done8b = ev8b.find((e) => e.type === "done");
  assert.ok(done8b, "Turn 8b toolResult continuation failed");
  assert.ok(p8b[0].useSlot >= 1, `Expected slot1..7 continuation after tool call, got slot ${p8b[0].useSlot}`);
  const text8b = done8b.message.content.find((c) => c.type === "text")?.text ?? "";
  assert.ok(
    text8b.includes("WPERM_544B_ACTIVE"),
    `Expected WPERM_544B_ACTIVE in toolResult follow-up, got: ${text8b}`,
  );
  console.log(
    `[E2E] Turn 8 Live Tool Call + Slot${p8b[0].useSlot} Continuation PASS (call=${dt8a.toFixed(1)}ms, reply=${dt8b.toFixed(1)}ms: ${JSON.stringify(text8b.slice(0, 80))})`,
  );

  // Turn 9: Live R9700 Lagged Lean Deliberation Compaction + Chained SAVE_SLOT Anchor Recall
  const leanClient = createArkunaDirectStream({
    socketPath: SOCK_PATH,
    logDir: "off",
    leanThink: { enabled: true, keepRecent: 1, windowStep: 2, minChars: 32 },
  });
  try {
    const leanSys = piAi.createInitialSystemMessage(
      "You are a concise assistant. Remember all FACT codes in the conversation and reply briefly.",
      [],
    );
    const makeSynthTurn = (idx, factCode, note) => [
      { role: "user", content: `Record ${note}. Acknowledge with OK.` },
      {
        role: "assistant",
        content: [
          {
            type: "thinking",
            thinking: `Analyzing turn ${idx} requirements thoroughly: verifying ${note} invariants, checking cross-layer constraints, and confirming ${factCode} should be retained verbatim in the final response.`,
          },
          { type: "text", text: `Recorded ${factCode}.` },
        ],
      },
    ];
    const leanHist = [
      leanSys,
      ...makeSynthTurn(1, "FACT_ONE=FALCON-9700", "fact 1"),
      ...makeSynthTurn(2, "FACT_TWO=ORION-64", "fact 2"),
      ...makeSynthTurn(3, "FACT_THREE=VEGA-32", "fact 3"),
    ];

    // Step 9a: M=3 -> triggers Anchor 1 from slot 0 (strips Turns 1-2 thinking, keeps FACT_ONE/FACT_TWO text)
    const p9a = [];
    const t9a = performance.now();
    const ev9a = await collectEvents(
      leanClient.streamArkunaDirect(
        model,
        { messages: [...leanHist, { role: "user", content: "Record FACT_FOUR=NOVA-16. Reply with only OK." }] },
        { reasoning: "off", maxTokens: 32, onPayload: (p) => p9a.push(p) },
      ),
    );
    const dt9a = performance.now() - t9a;
    const done9a = ev9a.find((e) => e.type === "done");
    assert.ok(done9a, `Turn 9a failed: ${JSON.stringify(ev9a.find((e) => e.type === "error"))}`);
    assert.equal(p9a[0].leanAnchorCreated, true, "Step 9a must materialize Anchor 1");
    assert.equal(p9a[0].leanStrippedTurns, 2, "Step 9a must strip Turns 1-2 thinking");
    leanHist.push({ role: "user", content: "Record FACT_FOUR=NOVA-16. Reply with only OK." }, done9a.message);

    // Step 9b: M=4 -> between window steps (0 new SAVE_SLOT anchors, hits Step 9a's savedSlot directly!)
    const p9b = [];
    const t9b = performance.now();
    const ev9b = await collectEvents(
      leanClient.streamArkunaDirect(
        model,
        { messages: [...leanHist, { role: "user", content: "Record FACT_FIVE=LYRA-8. Reply with only READY." }] },
        { reasoning: "off", maxTokens: 32, onPayload: (p) => p9b.push(p) },
      ),
    );
    const dt9b = performance.now() - t9b;
    const done9b = ev9b.find((e) => e.type === "done");
    assert.ok(done9b, "Turn 9b failed");
    assert.equal(p9b[0].leanAnchorCreated, false, "Step 9b must NOT create a new anchor");
    assert.equal(p9b[0].useSlot, p9a[0].saveSlot, "Step 9b must reuse Step 9a's savedSlot");
    leanHist.push({ role: "user", content: "Record FACT_FIVE=LYRA-8. Reply with only READY." }, done9b.message);

    // Step 9c: M=5 -> triggers Anchor 2 chained directly onto Anchor 1 (strips Turns 1-4 thinking) and recalls both codes!
    const p9c = [];
    const t9c = performance.now();
    const ev9c = await collectEvents(
      leanClient.streamArkunaDirect(
        model,
        { messages: [...leanHist, { role: "user", content: "What are FACT_ONE and FACT_THREE? Reply with both codes." }] },
        { reasoning: "off", temperature: 0.0, maxTokens: 64, onPayload: (p) => p9c.push(p) },
      ),
    );
    const dt9c = performance.now() - t9c;
    const done9c = ev9c.find((e) => e.type === "done");
    assert.ok(done9c, "Turn 9c failed");
    assert.equal(p9c[0].leanAnchorCreated, true, "Step 9c must materialize chained Anchor 2");
    assert.ok(p9c[0].leanStrippedTurns >= 3, `Expected >=3 stripped turns at Step 9c, got ${p9c[0].leanStrippedTurns}`);
    const text9c = done9c.message.content.find((c) => c.type === "text")?.text ?? "";
    assert.ok(text9c.includes("FALCON-9700"), `Anchor 2 lost FACT_ONE! Got: ${text9c}`);
    assert.ok(text9c.includes("VEGA-32"), `Anchor 2 lost FACT_THREE! Got: ${text9c}`);
    console.log(
      `[E2E] Turn 9 Lagged Lean Compaction PASS (a1=${dt9a.toFixed(1)}ms strip=2, mid=${dt9b.toFixed(1)}ms slot${p9b[0].useSlot}, a2=${dt9c.toFixed(1)}ms strip=${p9c[0].leanStrippedTurns}: ${JSON.stringify(text9c)})`,
    );
  } finally {
    leanClient.client.abort();
  }

  await telemetry.flush();
  client.abort();
  console.log(`[E2E] ALL 9 LIVE R9700 GPU TESTS PASSED FOR ARCH=${ARCH}!`);
} finally {
  proc.kill("SIGTERM");
  try {
    fs.unlinkSync(SOCK_PATH);
  } catch {}
}
