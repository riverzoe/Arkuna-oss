import test from "node:test";
import assert from "node:assert/strict";
import net from "node:net";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";

// Prevent unit tests from writing mock turns into the production log directory
process.env.ARKUNA_LOG_DIR ??= "off";

function resolvePiCodingAgentDir() {
  if (process.env.PI_CODING_AGENT_DIR) return process.env.PI_CODING_AGENT_DIR;
  const localPiExt = path.resolve("pi_extension/node_modules/@earendil-works/pi-coding-agent");
  if (fs.existsSync(localPiExt)) return localPiExt;
  try {
    const globalRoot = execFileSync("npm", ["root", "-g"], { encoding: "utf-8" }).trim();
    const candidate = path.join(globalRoot, "@earendil-works/pi-coding-agent");
    if (fs.existsSync(candidate)) return candidate;
  } catch {}
  return path.resolve("node_modules/@earendil-works/pi-coding-agent");
}

const PI_CODING_AGENT_DIR = resolvePiCodingAgentDir();
const PI_NODE_MODULES = path.join(PI_CODING_AGENT_DIR, "node_modules");
const PI_EXT_NODE_MODULES = path.resolve("pi_extension/node_modules");

const require = createRequire(import.meta.url);
function loadJiti() {
  const candidates = [
    path.join(PI_NODE_MODULES, "jiti"),
    path.join(PI_EXT_NODE_MODULES, "jiti"),
    path.resolve(PI_CODING_AGENT_DIR, "..", "..", "jiti"),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return require(c);
  }
  return createRequire(path.join(PI_CODING_AGENT_DIR, "package.json"))("jiti");
}
const { createJiti } = loadJiti();

const piAiPath = fs.existsSync(path.join(PI_NODE_MODULES, "@earendil-works/pi-ai"))
  ? path.join(PI_NODE_MODULES, "@earendil-works/pi-ai")
  : path.join(PI_EXT_NODE_MODULES, "@earendil-works/pi-ai");

const jiti = createJiti(import.meta.url, {
  alias: {
    "@earendil-works/pi-ai": piAiPath,
    "@earendil-works/pi-coding-agent": PI_CODING_AGENT_DIR,
  },
});

const { ArkunaHfTokenizer } = await jiti.import(
  path.resolve("pi_extension/hf-tokenizer.ts"),
);
const arkunaDirect = await jiti.import(
  path.resolve("pi_extension/arkuna-direct.ts"),
);

const {
  parseInfoLine,
  parsePrefillProgressLine,
  formatPrefillStatus,
  buildToolGraftRules,
  hashMessages,
  parseToolCalls,
  renderPrefixText,
  renderMessagesRange,
  sanitizeCompactionSummary,
  offloadToolResultText,
  getTokenizerForArch,
  stripMessageThinking,
  applyLeanDeliberationCompaction,
  encodeSlotChunkToAssistantEnd,
  createArkunaDirectStream,
} = arkunaDirect;

const MODEL_DIR =
  process.env.ARKUNA_MODEL_DIR ||
  (fs.existsSync(path.resolve("models")) ? path.resolve("models") : path.resolve("../models"));

const TOKENIZER_DIR =
  process.env.ARKUNA_MUSE_TOKENIZER_DIR ||
  process.env.ARKUNA_TOKENIZER_DIR ||
  (fs.existsSync(path.resolve("models/muse-glimmer-tokenizer"))
    ? path.resolve("models/muse-glimmer-tokenizer")
    : path.join(MODEL_DIR, "Muse-Glimmer-1.5-30B"));

// ---------------------------------------------------------------------------
// 1. Incremental Delta Tokenizer Parity Tests (Real 202K Muse-Glimmer Tokenizer)
// ---------------------------------------------------------------------------
test("ArkunaHfTokenizer IncrementalTokenStream: 100% exact parity across BPE & special token boundaries", () => {
  const tok = new ArkunaHfTokenizer(TOKENIZER_DIR);

  const cases = [
    // Normal multi-turn agent chat (special token boundary -> 0 rollback)
    [
      "<|start|>system<|message|>You are Arkuna.<|eot|>",
      "<|start|>user<|message|>Fix the bug in main.cpp<|eot|>",
      "<|start|>assistant to=self<|message|>Checking main.cpp<|eom|> to=user<|message|>Done<|eot|>",
    ],
    // Classic BPE cross-boundary merges
    ["pipe", "line", " ", "world", "!", "\r", "\n", "foo", "bar123"],
    // Split special token across chunks
    ["Hello <|e", "ot|><|start|>user<|mess", "age|>ok<|eot|>"],
    // Japanese + C++ code + long unbroken identifier exceeding 64-char rollback window
    [
      "日本語のテスト: ",
      "a".repeat(120),
      "a".repeat(80),
      " -> std::vector<int32_t> x = {1, 2, 3};\n",
    ],
  ];

  for (const chunks of cases) {
    const inc = tok.createIncrementalStream(true);
    let full = "";
    for (let i = 0; i < chunks.length; i++) {
      const c = chunks[i];
      const prevLen = inc.getLength();
      const res = inc.append(c);
      full += c;
      const expected = tok.encode(full, true);
      const actual = inc.getTokens();
      assert.deepStrictEqual(
        actual,
        expected,
        `Mismatch after chunk ${i} (${JSON.stringify(c)})`,
      );
      assert.equal(actual.length, prevLen - res.rollbackTokens + res.addedTokens.length);
      assert.equal(res.fullMatchVerified, true);
    }
    assert.equal(tok.decode(inc.getTokens()), full);
  }

  // Verify zero-rollback fast path on special-token-terminated multi-turn appends
  const fastInc = tok.createIncrementalStream(true);
  fastInc.append("<|start|>system<|message|>Rules<|eot|>");
  const deltaRes = fastInc.append("<|start|>user<|message|>Next turn<|eot|>");
  assert.equal(deltaRes.rollbackTokens, 0);

  // Verify clone() independence (for /tree branching)
  const branchA = fastInc.clone();
  const branchB = fastInc.clone();
  branchA.append("<|start|>assistant to=user<|message|>Branch A<|eot|>");
  branchB.append("<|start|>assistant to=user<|message|>Branch B<|eot|>");
  assert.notDeepStrictEqual(branchA.getTokens(), branchB.getTokens());
  assert.deepStrictEqual(
    branchA.getTokens(),
    tok.encode("<|start|>system<|message|>Rules<|eot|><|start|>user<|message|>Next turn<|eot|><|start|>assistant to=user<|message|>Branch A<|eot|>", true),
  );
});

// ---------------------------------------------------------------------------
// 2. Pure Helper Unit Tests (INFO, hashMessages, parseToolCalls)
// ---------------------------------------------------------------------------
test("parseInfoLine parses arkuna_serve INFO output", () => {
  const info = parseInfoLine(
    'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=512 slot1_pos=1024',
  );
  assert.ok(info);
  assert.equal(info.modelArch, "muse_glimmer");
  assert.equal(info.modelName, "Muse-Glimmer-1.5-30B");
  assert.equal(info.maxSeqLen, 131072);
  assert.equal(info.hasDrafter, true);
  assert.equal(info.tpSize, 2);
  assert.equal(info.slot0Pos, 512);
  assert.equal(info.slot1Pos, 1024);
});

test("hashMessages detects /tree branch edits even with identical message count and roles", () => {
  const branchA = [
    { role: "user", content: "Inspect file A" },
    { role: "assistant", content: [{ type: "text", text: "Reading A" }] },
  ];
  const branchB = [
    { role: "user", content: "Inspect file B" },
    { role: "assistant", content: [{ type: "text", text: "Reading B" }] },
  ];
  assert.notEqual(hashMessages(branchA), hashMessages(branchB));
  assert.equal(hashMessages(branchA), hashMessages(structuredClone(branchA)));
});

test("parseToolCalls handles Muse-Glimmer ATEM XML and type coercion", () => {
  const tools = [
    {
      name: "read",
      description: "Read file",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          offset: { type: "integer" },
          strict: { type: "boolean" },
        },
      },
    },
  ];
  const xml =
    'Done.\n<atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="path">src/main.cpp</atem:parameter>\n<atem:parameter name="offset">42</atem:parameter>\n<atem:parameter name="strict">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls>';
  const res = parseToolCalls(xml, tools);
  assert.equal(res.content, "Done.");
  assert.equal(res.toolCalls.length, 1);
  assert.equal(res.toolCalls[0].name, "read");
  assert.deepStrictEqual(res.toolCalls[0].arguments, {
    path: "src/main.cpp",
    offset: 42,
    strict: true,
  });
});

// ---------------------------------------------------------------------------
// 3. Mock UDS Server Integration Tests for arkuna-direct.ts
// ---------------------------------------------------------------------------
function makeSimpleTokenizer() {
  // Byte-level mock tokenizer (1 byte = 1 token ID) for fast deterministic socket tests
  return {
    encode(text) {
      const buf = Buffer.from(text, "utf-8");
      return Array.from(buf);
    },
    tokenBytes(id) {
      return Buffer.from([id]);
    },
  };
}

function startMockArkunaServer(sockPath, handler) {
  try {
    fs.unlinkSync(sockPath);
  } catch {}
  const commands = [];
  let disconnects = 0;
  const activeSockets = new Set();
  const server = net.createServer((socket) => {
    activeSockets.add(socket);
    let buf = "";
    socket.on("data", (chunk) => {
      buf += chunk.toString("utf-8");
      let nl;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl).replace(/\r$/, "");
        buf = buf.slice(nl + 1);
        commands.push(line);
        handler(line, socket);
      }
    });
    socket.on("close", () => {
      activeSockets.delete(socket);
      disconnects++;
    });
  });
  return new Promise((resolve) => {
    server.listen(sockPath, () =>
      resolve({
        server,
        commands,
        getDisconnects: () => disconnects,
        close: () =>
          new Promise((res) => {
            for (const s of activeSockets) s.destroy();
            server.close(() => {
              try {
                fs.unlinkSync(sockPath);
              } catch {}
              res();
            });
          }),
      }),
    );
  });
}

async function collectEvents(stream) {
  const events = [];
  for await (const ev of stream) {
    events.push(ev);
  }
  return events;
}

const dummyModel = {
  id: "Arkuna-Test",
  name: "Arkuna-Test",
  api: "arkuna-direct-v1",
  provider: "arkuna-direct",
  reasoning: true,
  input: ["text"],
  contextWindow: 32768,
  maxTokens: 16384,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};

test("arkuna-direct: multi-turn slot1 continuation, /tree hash invalidation, onPayload, SET_SAMPLING, and ATEM tool recovery", async () => {
  const sockPath = path.join(os.tmpdir(), `arkuna_test_mt_${process.pid}_${Date.now()}.sock`);
  const mockTok = makeSimpleTokenizer();
  let slot0Len = 0;
  let slot1Len = 0;
  let turnIdx = 0;

  const responses = [
    // Turn 1: thinking + ATEM tool call
    ' to=self<|message|>thinking about file<|eom|> to=commentary<|message|><atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a.txt</atem:parameter></atem:invoke></atem:function_calls>',
    // Turn 2: thinking + normal user answer
    " to=self<|message|>checked a.txt<|eom|> to=user<|message|>All good!",
    // Turn 3 (branched /tree): normal user answer
    " to=self<|message|>branch B<|eom|> to=user<|message|>Branched reply.",
  ];

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        `INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=2 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=1 slot0_pos=${slot0Len} slot1_pos=${slot1Len}\n`,
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.300 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      const parts = line.split(" ");
      slot0Len = Number.parseInt(parts[4], 10);
      sock.write(`SLOT_SAVED slot=0 tokens=${slot0Len} added=${slot0Len} prefill_ms=10.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      const respText = responses[turnIdx++] ?? " to=user<|message|>Done";
      const ids = mockTok.encode(respText);
      for (const id of ids) sock.write(`T ${id} 1\n`);
      slot1Len = slot0Len + ids.length;
      sock.write(
        `DONE prompt_tokens=100 cached_tokens=50 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=5.0 decode_ms=10.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=5 suffix_steps=0 avg_accept=2.0 draft_len=7 finish=stop saved_slot=1 saved_pos=${slot1Len} saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  try {
    const { streamArkunaDirect } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
    });

    const tools = [
      {
        name: "read",
        description: "Read file",
        parameters: { type: "object", properties: { path: { type: "string" } } },
      },
    ];
    const payloadsSeen = [];

    // Turn 1: should run INFO -> SET_SAMPLING -> SAVE_SLOT 0 -> GEN_FROM_SLOT 0 (draftLen=7 from has_drafter=1)
    const msg1 = [
      { role: "system", content: "System", toolsAdded: tools },
      { role: "user", content: "Read a.txt" },
    ];
    const ev1 = await collectEvents(
      streamArkunaDirect(dummyModel, { messages: msg1 }, {
        temperature: 0.3,
        onPayload: (p) => payloadsSeen.push(p),
      }),
    );
    const done1 = ev1.find((e) => e.type === "done");
    assert.ok(done1);
    assert.equal(done1.reason, "toolUse");
    assert.equal(done1.message.content.find((c) => c.type === "thinking")?.thinking, "thinking about file");
    assert.equal(done1.message.content.find((c) => c.type === "toolCall")?.name, "read");
    assert.equal(payloadsSeen.length, 1);
    assert.equal(payloadsSeen[0].useSlot, 0);
    assert.equal(payloadsSeen[0].draftLen, 7);

    // Turn 2: exact continuation -> MUST use GEN_FROM_SLOT 1 (zero-prefill!)
    const msg2 = [
      ...msg1,
      done1.message,
      { role: "toolResult", content: "file contents" },
    ];
    const ev2 = await collectEvents(
      streamArkunaDirect(dummyModel, { messages: msg2 }, {
        temperature: 0.3,
        onPayload: (p) => payloadsSeen.push(p),
      }),
    );
    const done2 = ev2.find((e) => e.type === "done");
    assert.ok(done2);
    assert.equal(done2.reason, "stop");
    assert.equal(done2.message.content.find((c) => c.type === "text")?.text, "All good!");
    assert.equal(payloadsSeen[1].useSlot, 1);

    // Turn 3: simulate /tree branch switch! Same length & roles as Turn 2 continuation,
    // but user message 0 changed -> hash MUST mismatch and fall back to GEN_FROM_SLOT 0!
    const msg3Branched = [
      { role: "system", content: "System", toolsAdded: tools },
      { role: "user", content: "DIFFERENT BRANCH PROMPT" },
      done1.message,
      { role: "toolResult", content: "file contents" },
      done2.message,
      { role: "user", content: "Continue on branch B" },
    ];
    const ev3 = await collectEvents(
      streamArkunaDirect(dummyModel, { messages: msg3Branched }, {
        temperature: 0.3,
        onPayload: (p) => payloadsSeen.push(p),
      }),
    );
    const done3 = ev3.find((e) => e.type === "done");
    assert.ok(done3);
    assert.equal(payloadsSeen[2].useSlot, 0, "Branch edit MUST invalidate slot 1 and fall back to slot 0");
    assert.ok(mock.commands.some((c) => c.startsWith("SET_SAMPLING 0.300")));
  } finally {
    await mock.close();
  }
});

test("arkuna-direct: AbortSignal (Esc) destroys socket immediately and next turn recovers with slot0 intact", async () => {
  const sockPath = path.join(os.tmpdir(), `arkuna_test_abort_${process.pid}_${Date.now()}.sock`);
  const mockTok = makeSimpleTokenizer();
  let slot0Len = 0;
  let saveSlot0Count = 0;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        `INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=32768 max_state_slots=2 supports_mtp=0 has_drafter=0 hybrid_suffix=1 tp=1 slot0_pos=${slot0Len} slot1_pos=0\n`,
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      saveSlot0Count++;
      slot0Len = Number.parseInt(line.split(" ")[4], 10);
      sock.write(`SLOT_SAVED slot=0 tokens=${slot0Len} added=${slot0Len} prefill_ms=5.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      if (mock.commands.filter((c) => c.startsWith("GEN_FROM_SLOT ")).length === 1) {
        // First gen: emit 2 tokens then hang (simulating slow decode) until client aborts
        sock.write("T 65 1\nT 66 1\n");
      } else {
        // Second gen after reconnect: complete cleanly
        const ids = mockTok.encode(" to=self<|message|>ok<|eom|> to=user<|message|>Recovered!");
        for (const id of ids) sock.write(`T ${id} 1\n`);
        sock.write(
          `DONE prompt_tokens=20 cached_tokens=${slot0Len} output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=1.0 decode_ms=2.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=2 suffix_steps=0 avg_accept=2.0 draft_len=3 finish=stop saved_slot=1 saved_pos=50 saved_mode=2 eos_tok=200006\n`,
        );
      }
    }
  });

  try {
    const { streamArkunaDirect } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
    });

    const ac = new AbortController();
    const msgs = [
      { role: "system", content: "Sys" },
      { role: "user", content: "Hello" },
    ];

    const stream1 = streamArkunaDirect(dummyModel, { messages: msgs }, { signal: ac.signal });
    setTimeout(() => ac.abort(), 50);
    const ev1 = await collectEvents(stream1);
    const err1 = ev1.find((e) => e.type === "error");
    assert.ok(err1, "Expected error/aborted event");
    assert.equal(err1.reason, "aborted");

    // Next turn after Esc abort: should reconnect, query INFO, see slot0_pos == slot0Len, and NOT re-save slot 0!
    const ev2 = await collectEvents(streamArkunaDirect(dummyModel, { messages: msgs }));
    const done2 = ev2.find((e) => e.type === "done");
    assert.ok(done2);
    assert.equal(done2.message.content.find((c) => c.type === "text")?.text, "Recovered!");
    assert.equal(saveSlot0Count, 1, "slot0 should be preserved across Esc abort without re-prefill");
  } finally {
    await mock.close();
  }
});

test("arkuna-direct: transparently recovers from ERR no_slot_state after server restart", async () => {
  const sockPath = path.join(os.tmpdir(), `arkuna_test_noslot_${process.pid}_${Date.now()}.sock`);
  const mockTok = makeSimpleTokenizer();
  let genAttempts = 0;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=32768 max_state_slots=2 supports_mtp=0 has_drafter=0 hybrid_suffix=1 tp=1 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      const n = Number.parseInt(line.split(" ")[4], 10);
      sock.write(`SLOT_SAVED slot=0 tokens=${n} added=${n} prefill_ms=5.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      genAttempts++;
      if (genAttempts === 1) {
        sock.write("ERR no_slot_state\n");
      } else {
        const ids = mockTok.encode(" to=self<|message|>ok<|eom|> to=user<|message|>Retried!");
        for (const id of ids) sock.write(`T ${id} 1\n`);
        sock.write(
          `DONE prompt_tokens=20 cached_tokens=10 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=1.0 decode_ms=2.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=2 suffix_steps=0 avg_accept=2.0 draft_len=3 finish=stop saved_slot=1 saved_pos=50 saved_mode=2 eos_tok=200006\n`,
        );
      }
    }
  });

  try {
    const { streamArkunaDirect } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
    });
    const msgs = [
      { role: "system", content: "Sys" },
      { role: "user", content: "Test retry" },
    ];
    const ev = await collectEvents(streamArkunaDirect(dummyModel, { messages: msgs }));
    const done = ev.find((e) => e.type === "done");
    assert.ok(done);
    assert.equal(done.message.content.find((c) => c.type === "text")?.text, "Retried!");
    assert.equal(genAttempts, 2);
  } finally {
    await mock.close();
  }
});

test("offloadToolResultText: reversibly offloads oversized tool output and preserves head + pointer + tail", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "arkuna_offload_test_"));
  try {
    const short = "1 passed in 0.05s";
    const r0 = offloadToolResultText(short, {
      toolName: "bash",
      toolCallId: "c0",
      offloadDir: tmpDir,
      maxChars: 1000,
    });
    assert.equal(r0.offloaded, false);
    assert.equal(r0.text, short);

    const big =
      "HEADER_START\n" +
      "line of verbose test output\n".repeat(400) +
      "FAILED tests/test_bug.py::test_repro - AssertionError: expected 1 == 2\n";
    const r1 = offloadToolResultText(big, {
      toolName: "bash",
      toolCallId: "call_123",
      offloadDir: tmpDir,
      maxChars: 1000,
    });
    assert.equal(r1.offloaded, true);
    assert.ok(r1.filePath && fs.existsSync(r1.filePath));
    assert.equal(fs.readFileSync(r1.filePath, "utf-8"), big);
    assert.ok(r1.text.includes("HEADER_START"));
    assert.ok(r1.text.includes("REVERSIBLE OFFLOAD"));
    assert.ok(r1.text.includes(r1.filePath));
    assert.ok(r1.text.includes("FAILED tests/test_bug.py::test_repro"));
    assert.ok(r1.text.length < 1500);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 4. PP Progress UI, IncrementalTokenStream TITO Parity, & Slot1 Compaction
// ---------------------------------------------------------------------------
test("parsePrefillProgressLine + streamArkunaDirect surfaces PP progress and clears on first token", async () => {
  const pp = parsePrefillProgressLine("PP 2048 8192 500.00");
  assert.ok(pp);
  assert.equal(pp.done, 2048);
  assert.equal(pp.total, 8192);
  assert.equal(pp.pct, 25);
  assert.equal(Math.round(pp.tokPerSec), 4096);
  assert.ok(formatPrefillStatus(pp, "prefill").includes("2048/8192"));

  const sockPath = path.join(os.tmpdir(), `arkuna_test_pp_${process.pid}_${Date.now()}.sock`);
  const mockTok = makeSimpleTokenizer();
  const workingMsgs = [];
  const statusMsgs = [];

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=2 supports_mtp=0 has_drafter=0 hybrid_suffix=1 tp=1 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      sock.write("PP 128 256 50.00\n");
      sock.write("SLOT_SAVED slot=0 tokens=256 added=256 prefill_ms=100.0\n");
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      sock.write("PP 512 1024 200.00\n");
      sock.write("PP 1024 1024 400.00\n");
      const ids = mockTok.encode(" to=self<|message|>ok<|eom|> to=user<|message|>Done");
      for (const id of ids) sock.write(`T ${id} 1\n`);
      sock.write(
        `DONE prompt_tokens=1024 cached_tokens=256 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=400.0 decode_ms=20.0 prefill_tok_s=2560.0 decode_tok_s=240.5 spec_steps=3 suffix_steps=0 avg_accept=3.0 draft_len=3 finish=stop saved_slot=1 saved_pos=1040 saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  try {
    const { streamArkunaDirect, state } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
      onWorkingMessage: (m) => workingMsgs.push(m),
      onStatus: (s) => statusMsgs.push(s),
    });
    const ev = await collectEvents(
      streamArkunaDirect(dummyModel, {
        messages: [
          { role: "system", content: "Sys" },
          { role: "user", content: "Hello" },
        ],
      }),
    );
    assert.ok(ev.find((e) => e.type === "done"));
    assert.ok(workingMsgs.some((m) => typeof m === "string" && m.includes("128/256")));
    assert.ok(workingMsgs.some((m) => typeof m === "string" && m.includes("512/1024")));
    assert.equal(workingMsgs[workingMsgs.length - 1], undefined, "Working message must be cleared");
    assert.ok(statusMsgs.some((s) => typeof s === "string" && s.includes("241 tok/s")));
    assert.deepStrictEqual(state.lastGeneratedTokenIds, mockTok.encode(" to=self<|message|>ok<|eom|> to=user<|message|>Done"));
  } finally {
    await mock.close();
  }
});

test("arkuna-direct: IncrementalTokenStream hits snapshot cache on /tree branch switch with 100% token parity", async () => {
  const realTok = new ArkunaHfTokenizer(TOKENIZER_DIR);
  const sockPath = path.join(os.tmpdir(), `arkuna_test_inc_${process.pid}_${Date.now()}.sock`);
  const sentSuffixIds = [];

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=2 supports_mtp=0 has_drafter=0 hybrid_suffix=1 tp=1 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SET_REASONING_BUDGET ")) {
      sock.write("REASONING_BUDGET_SET budget=512\n");
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      const n = Number.parseInt(line.split(" ")[4], 10);
      sock.write(`SLOT_SAVED slot=0 tokens=${n} added=${n} prefill_ms=5.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      const parts = line.split(" ");
      sentSuffixIds.push(parts.slice(5).map((x) => Number.parseInt(x, 10)));
      const ids = realTok.encode(" to=self<|message|>ok<|eom|> to=user<|message|>Reply", true);
      for (const id of ids) sock.write(`T ${id} 1\n`);
      sock.write(
        `DONE prompt_tokens=100 cached_tokens=50 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=5.0 decode_ms=5.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=2 suffix_steps=0 avg_accept=2.0 draft_len=3 finish=stop saved_slot=1 saved_pos=120 saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  try {
    const { streamArkunaDirect, state } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => realTok,
    });

    const baseMsgs = [
      { role: "system", content: "System rules" },
      { role: "user", content: "Turn 1 user question" },
      { role: "assistant", content: [{ type: "thinking", thinking: "plan" }, { type: "text", text: "Turn 1 answer" }] },
      { role: "toolResult", content: "tool output 1" },
      { role: "toolResult", content: "tool output 2" },
    ];
    // Turn A (populates IncrementalTokenStream snapshots for baseMsgs)
    const branchA = [...baseMsgs, { role: "user", content: "Branch A follow-up" }];
    await collectEvents(streamArkunaDirect(dummyModel, { messages: branchA }));

    // Turn B (switches to Branch B sharing baseMsgs -> slot1 misses, falls back to slot0, MUST hit incremental snapshot!)
    const branchB = [...baseMsgs, { role: "user", content: "Branch B alternative" }];
    await collectEvents(streamArkunaDirect(dummyModel, { messages: branchB }));

    assert.ok(state.incrementalTokenizerHits >= 1, "Expected IncrementalTokenStream snapshot hit on branch B");
    const expectedB = realTok.encode(renderMessagesRange(branchB.slice(1), 0, "low"), true);
    assert.deepStrictEqual(sentSuffixIds[1], expectedB, "Incremental token IDs must match full encode 100%");
  } finally {
    await mock.close();
  }
});

test("compactViaSlot1 + sanitizeCompactionSummary: zero-prefill slot1 compaction with <think> strip & ratchet cap", async () => {
  // Unit test sanitizeCompactionSummary
  assert.equal(
    sanitizeCompactionSummary("<think>hidden thoughts</think>\n\n## Goal\nFix bug"),
    "## Goal\nFix bug",
  );
  assert.equal(
    sanitizeCompactionSummary("<think>unclosed leak\n## Goal\nKeep this"),
    "## Goal\nKeep this",
  );
  const longSummary = "x".repeat(500);
  const capped = sanitizeCompactionSummary(longSummary, 100);
  assert.ok(capped.length < 200 && capped.includes("truncated to prevent summary ratchet"));

  const sockPath = path.join(os.tmpdir(), `arkuna_test_cmp_${process.pid}_${Date.now()}.sock`);
  const mockTok = makeSimpleTokenizer();
  const genCmds = [];

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=2 supports_mtp=0 has_drafter=0 hybrid_suffix=1 tp=1 slot0_pos=100 slot1_pos=5000\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      sock.write("SLOT_SAVED slot=0 tokens=100 added=100 prefill_ms=5.0\n");
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      genCmds.push(line);
      const isCompact = genCmds.length === 2;
      const resp = isCompact
        ? "<think>leaked</think>\n## Goal\nCompacted cleanly via slot1."
        : " to=self<|message|>ok<|eom|> to=user<|message|>Initial reply";
      const ids = mockTok.encode(resp);
      for (const id of ids) sock.write(`T ${id} 1\n`);
      sock.write(
        `DONE prompt_tokens=150 cached_tokens=5000 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=5.0 decode_ms=10.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=2 suffix_steps=0 avg_accept=2.0 draft_len=3 finish=stop saved_slot=1 saved_pos=5200 saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  try {
    const { streamArkunaDirect, compactViaSlot1, state } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
    });
    // Establish slot1
    await collectEvents(
      streamArkunaDirect(dummyModel, {
        messages: [
          { role: "system", content: "Sys" },
          { role: "user", content: "Start task" },
        ],
      }),
    );
    assert.equal(state.slot1Ready, true);

    // Run prefix-cache-preserving compaction via slot1
    const res = await compactViaSlot1(
      { firstKeptEntryId: "entry-42", tokensBefore: 98000 },
      "Focus on modified C++ files",
    );
    assert.ok(res);
    assert.equal(res.firstKeptEntryId, "entry-42");
    assert.equal(res.tokensBefore, 98000);
    assert.equal(res.summary, "## Goal\nCompacted cleanly via slot1.");
    assert.ok(genCmds[1].startsWith("GEN_FROM_SLOT 1 "), "Compaction MUST reuse slot 1");
    assert.equal(state.slot1Ready, false, "slot1 must be invalidated after compaction");
  } finally {
    await mock.close();
  }
});

test("arkuna-direct: 8-slot LRU checkpoint tree enables zero-prefill /tree switching between Branch A and Branch B", async () => {
  const sockPath = path.join(os.tmpdir(), `arkuna_test_tree8_${process.pid}_${Date.now()}.sock`);
  const mockTok = makeSimpleTokenizer();
  let curSaveSlot = 1;
  const usedSlots = [];
  const savedSlots = [];

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SET_SAVE_SLOT ")) {
      curSaveSlot = Number.parseInt(line.split(" ")[1], 10);
      sock.write(`SAVE_SLOT_SET slot=${curSaveSlot}\n`);
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      sock.write("SLOT_SAVED slot=0 tokens=50 added=50 prefill_ms=5.0\n");
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      const srcSlot = Number.parseInt(line.split(" ")[1], 10);
      usedSlots.push(srcSlot);
      savedSlots.push(curSaveSlot);
      const ids = mockTok.encode(` to=self<|message|>ok<|eom|> to=user<|message|>Reply_from_${srcSlot}_to_${curSaveSlot}`);
      for (const id of ids) sock.write(`T ${id} 1\n`);
      sock.write(
        `DONE prompt_tokens=100 cached_tokens=80 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=5.0 decode_ms=5.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=2 suffix_steps=0 avg_accept=2.0 draft_len=11 finish=stop saved_slot=${curSaveSlot} saved_pos=120 saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  try {
    const { streamArkunaDirect, state } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
    });

    const sys = { role: "system", content: "Sys" };
    // Turn 1 (root): src=0 -> saved into slot 1
    const u1 = { role: "user", content: "Root question" };
    const ev1 = await collectEvents(streamArkunaDirect(dummyModel, { messages: [sys, u1] }));
    const a1 = ev1.find((e) => e.type === "done").message;

    // Turn 2 (Branch A): src=1 -> saved into slot 2 (slot 1 stays intact!)
    const u2a = { role: "user", content: "Branch A step 2" };
    const ev2a = await collectEvents(streamArkunaDirect(dummyModel, { messages: [sys, u1, a1, u2a] }));
    const a2a = ev2a.find((e) => e.type === "done").message;

    // Turn 3 (/tree switch back to Root -> Branch B!): MUST reuse slot 1 (NOT slot 0!) -> saved into slot 3
    const u2b = { role: "user", content: "Branch B step 2" };
    const ev2b = await collectEvents(streamArkunaDirect(dummyModel, { messages: [sys, u1, a1, u2b] }));
    const a2b = ev2b.find((e) => e.type === "done").message;

    // Turn 4 (/tree switch back to Branch A!): MUST reuse slot 2 (NOT slot 0!) -> saved into slot 4
    const u3a = { role: "user", content: "Branch A step 3" };
    await collectEvents(streamArkunaDirect(dummyModel, { messages: [sys, u1, a1, u2a, a2a, u3a] }));

    assert.deepStrictEqual(usedSlots, [0, 1, 1, 2], "Branch B must hit root slot 1, returning to Branch A must hit slot 2!");
    assert.deepStrictEqual(savedSlots, [1, 2, 3, 4], "Each turn must save to a fresh slot without clobbering parent");
    assert.equal(state.branchSlots.size, 4);
    assert.ok(a2b);
  } finally {
    await mock.close();
  }
});

test("arkuna-direct: auto-reconnects with backoff when daemon restarts after ROCm crash", async () => {
  const sockPath = path.join(os.tmpdir(), `arkuna_test_reconn_${process.pid}_${Date.now()}.sock`);
  try {
    fs.unlinkSync(sockPath);
  } catch {}
  const mockTok = makeSimpleTokenizer();
  const workingMsgs = [];
  let mock = null;

  // Start server 180ms AFTER streamArkunaDirect begins connecting (simulating supervisor restart)
  const startTimer = setTimeout(async () => {
    mock = await startMockArkunaServer(sockPath, (line, sock) => {
      if (line === "INFO") {
        sock.write(
          'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=8 supports_mtp=0 has_drafter=0 hybrid_suffix=1 tp=1 slot0_pos=0 slot1_pos=0\n',
        );
      } else if (line.startsWith("SET_SAMPLING ")) {
        sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
      } else if (line.startsWith("SET_SAVE_SLOT ")) {
        sock.write("SAVE_SLOT_SET slot=1\n");
      } else if (line.startsWith("SAVE_SLOT 0 ")) {
        sock.write("SLOT_SAVED slot=0 tokens=20 added=20 prefill_ms=2.0\n");
      } else if (line.startsWith("GEN_FROM_SLOT ")) {
        const ids = mockTok.encode(" to=self<|message|>ok<|eom|> to=user<|message|>Reconnected!");
        for (const id of ids) sock.write(`T ${id} 1\n`);
        sock.write(
          `DONE prompt_tokens=30 cached_tokens=20 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=2.0 decode_ms=3.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=1 suffix_steps=0 avg_accept=2.0 draft_len=3 finish=stop saved_slot=1 saved_pos=40 saved_mode=2 eos_tok=200006\n`,
        );
      }
    });
  }, 180);

  try {
    const { streamArkunaDirect } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
      connectTimeoutMs: 3000,
      onWorkingMessage: (m) => workingMsgs.push(m),
    });
    const ev = await collectEvents(
      streamArkunaDirect(dummyModel, {
        messages: [
          { role: "system", content: "Sys" },
          { role: "user", content: "Ping after crash" },
        ],
      }),
    );
    const done = ev.find((e) => e.type === "done");
    assert.ok(done, "Expected turn to succeed after daemon restart");
    assert.equal(done.message.content.find((c) => c.type === "text")?.text, "Reconnected!");
    assert.ok(workingMsgs.some((m) => typeof m === "string" && m.includes("reconnecting")));
  } finally {
    clearTimeout(startTimer);
    if (mock) await mock.close();
  }
});

test("arkuna-direct: promptCacheKey isolates auxiliary/subagent requests and registers ATEM Grafting rules", async () => {
  const realTok = new ArkunaHfTokenizer(TOKENIZER_DIR);
  const tools = [
    {
      name: "read",
      description: "Read file",
      parameters: {
        type: "object",
        required: ["path"],
        properties: { path: { type: "string" } },
      },
    },
  ];
  const rules = buildToolGraftRules(realTok, tools);
  assert.ok(rules.length >= 2, "Expected Muse-Glimmer ATEM graft rules");

  const sockPath = path.join(os.tmpdir(), `arkuna_test_iso_${process.pid}_${Date.now()}.sock`);
  let curSaveSlot = 1;
  const payloads = [];
  let saveSlot0Count = 0;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SET_REASONING_BUDGET ")) {
      sock.write("REASONING_BUDGET_SET budget=512\n");
    } else if (line === "CLEAR_GRAFT_RULES") {
      sock.write("GRAFT_RULES_CLEARED\n");
    } else if (line.startsWith("ADD_GRAFT_RULE ")) {
      sock.write("GRAFT_RULE_ADDED count=1\n");
    } else if (line.startsWith("SET_SAVE_SLOT ")) {
      curSaveSlot = Number.parseInt(line.split(" ")[1], 10);
      sock.write(`SAVE_SLOT_SET slot=${curSaveSlot}\n`);
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      saveSlot0Count++;
      sock.write("SLOT_SAVED slot=0 tokens=80 added=80 prefill_ms=5.0\n");
    } else if (line.startsWith("GEN_FROM_SLOT ") || line.startsWith("GEN ")) {
      const ids = realTok.encode(" to=self<|message|>ok<|eom|> to=user<|message|>Done", true);
      for (const id of ids) sock.write(`T ${id} 1\n`);
      const savedOut = curSaveSlot >= 1 ? curSaveSlot : -1;
      sock.write(
        `DONE prompt_tokens=100 cached_tokens=80 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=5.0 decode_ms=5.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=2 suffix_steps=0 graft_steps=1 avg_accept=2.0 draft_len=11 finish=stop saved_slot=${savedOut} saved_pos=120 saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  try {
    const { streamArkunaDirect, state } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => realTok,
    });

    const mainSys = { role: "system", content: "Main coding agent", toolsAdded: tools };
    const u1 = { role: "user", content: "Inspect main.cpp" };
    // Turn 1: Main session establishes slot0 + slot1 + registers Grafting rules
    const ev1 = await collectEvents(
      streamArkunaDirect(dummyModel, { messages: [mainSys, u1] }, {
        promptCacheKey: "main-session",
        onPayload: (p) => payloads.push(p),
      }),
    );
    const a1 = ev1.find((e) => e.type === "done").message;
    assert.equal(saveSlot0Count, 1);
    assert.ok(mock.commands.includes("CLEAR_GRAFT_RULES"));
    assert.ok(mock.commands.some((c) => c.startsWith("ADD_GRAFT_RULE ")));

    // Turn 2 (Auxiliary subagent / title generator with different promptCacheKey):
    // MUST run stateless (SET_SAVE_SLOT -1 + GEN) and NOT touch slot0 or slot1!
    const auxMsgs = [
      { role: "system", content: "Generate a 3-word title." },
      { role: "user", content: "Inspect main.cpp" },
    ];
    await collectEvents(
      streamArkunaDirect(dummyModel, { messages: auxMsgs }, {
        promptCacheKey: "aux-title",
        onPayload: (p) => payloads.push(p),
      }),
    );
    assert.equal(payloads[1].isAuxiliary, true);
    assert.equal(payloads[1].useSlot, -1);
    assert.equal(payloads[1].saveSlot, -1);
    assert.equal(saveSlot0Count, 1, "Auxiliary task MUST NOT clobber slot0!");
    assert.equal(state.auxiliaryBypassCount, 1);
    assert.ok(mock.commands.includes("SET_SAVE_SLOT -1"));

    // Turn 3: Main session resumes -> MUST still hit slot 1 (zero-prefill!)
    await collectEvents(
      streamArkunaDirect(dummyModel, { messages: [mainSys, u1, a1, { role: "user", content: "Next step" }] }, {
        promptCacheKey: "main-session",
        onPayload: (p) => payloads.push(p),
      }),
    );
    assert.equal(payloads[2].isAuxiliary, false);
    assert.equal(payloads[2].useSlot, 1, "Main session MUST still hit slot 1 after auxiliary task!");
  } finally {
    await mock.close();
  }
});

// ---------------------------------------------------------------------------
// 11. Async JSONL Telemetry Logger + analyze_pi_logs.py End-to-End Verification
// ---------------------------------------------------------------------------
test("arkuna-direct: writes structured JSONL telemetry with anomaly excerpts and analyze_pi_logs.py summarizes it", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "arkuna_telemetry_test_"));
  const sockPath = path.join(tmpDir, "mock.sock");
  const tok = makeSimpleTokenizer();
  let genCount = 0;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write("INFO model_arch=muse_glimmer max_seq_len=131072 max_state_slots=8 supports_mtp=0 has_drafter=1 tp=2 slot0_pos=0 slot1_pos=0\n");
    } else if (line.startsWith("SAVE_SLOT ")) {
      sock.write("SLOT_SAVED slot=0 tokens=12 added=12 prefill_ms=4.20\n");
    } else if (line.startsWith("SET_SAVE_SLOT ") || line.startsWith("SET_SAMPLING ") || line.startsWith("SET_REASONING_BUDGET ") || line === "CLEAR_GRAFT_RULES" || line.startsWith("ADD_GRAFT_RULE ")) {
      sock.write("OK\n");
    } else if (line.startsWith("GEN_FROM_SLOT ") || line.startsWith("GEN ")) {
      genCount++;
      const outText =
        genCount === 1
          ? " to=user<|message|>Hello from Arkuna!"
          : " to=commentary<|message|><atem:function_calls><broken_atem_without_invoke>";
      for (const id of tok.encode(outText, true)) {
        sock.write(`T ${id} 1\n`);
      }
      if (genCount === 1) {
        sock.write(
          "DONE prompt_tokens=120 cached_tokens=80 output_tokens=20 decode_tokens=20 " +
            "prefill_ms=12.50 decode_ms=250.00 prefill_tok_s=3200.00 decode_tok_s=80.00 " +
            "spec_steps=5 suffix_steps=0 graft_steps=0 avg_accept=4.00 draft_len=11 finish=stop " +
            "saved_slot=1 saved_pos=140 saved_mode=2 eos_tok=200006 think_tokens=12 think_splice=none\n",
        );
      } else {
        sock.write(
          "DONE prompt_tokens=180 cached_tokens=140 output_tokens=32 decode_tokens=32 " +
            "prefill_ms=15.00 decode_ms=2000.00 prefill_tok_s=2666.00 decode_tok_s=16.00 " +
            "spec_steps=16 suffix_steps=0 graft_steps=0 avg_accept=2.00 draft_len=11 finish=stop " +
            "saved_slot=2 saved_pos=212 saved_mode=2 eos_tok=200006 think_tokens=64 think_splice=stall\n",
        );
      }
    }
  });

  const dummyModel = {
    id: "Muse-Glimmer-1.5-30B-ROCmFP4",
    api: "arkuna-direct-v1",
    provider: "arkuna-direct",
    contextWindow: 131072,
    maxTokens: 1024,
  };
  const tools = [{ name: "read", description: "Read file", parameters: { type: "object", properties: {} } }];

  try {
    const { streamArkunaDirect, telemetry } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => tok,
      logDir: tmpDir,
    });
    assert.equal(telemetry.enabled, true);

    const sys = { role: "system", content: "You are a helpful agent.", toolsAdded: tools };
    const u1 = { role: "user", content: "Say hello" };
    const ev1 = await collectEvents(
      streamArkunaDirect(dummyModel, { messages: [sys, u1] }, { promptCacheKey: "sess-telemetry-1" }),
    );
    const a1 = ev1.find((e) => e.type === "done").message;

    // Turn 2 triggers both tool_parse_failed and slow_decode (< 20 tok/s)
    await collectEvents(
      streamArkunaDirect(
        dummyModel,
        { messages: [sys, u1, a1, { role: "user", content: "Call a tool" }] },
        { promptCacheKey: "sess-telemetry-1" },
      ),
    );
    await telemetry.flush();

    const files = fs.readdirSync(tmpDir).filter((f) => f.startsWith("pi_metrics_") && f.endsWith(".jsonl"));
    assert.equal(files.length, 1);
    const lines = fs
      .readFileSync(path.join(tmpDir, files[0]), "utf-8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    assert.equal(lines.length, 2);

    assert.equal(lines[0].event, "turn");
    assert.equal(lines[0].session_id, "sess-telemetry-1");
    assert.equal(lines[0].cache_mode, "slot0");
    assert.equal(lines[0].decode_tok_s, 80);
    assert.deepEqual(lines[0].anomaly_reasons, []);
    assert.equal(lines[0].anomaly_excerpt, undefined);

    assert.equal(lines[1].cache_mode, "branch");
    assert.equal(lines[1].tool_parse_anomaly, true);
    assert.ok(lines[1].anomaly_reasons.includes("tool_parse_failed"));
    assert.ok(lines[1].anomaly_reasons.includes("slow_decode"));
    assert.ok(lines[1].anomaly_excerpt.includes("<broken_atem_without_invoke>"));
    assert.equal(typeof lines[0].slot0_save_ms, "number");
    assert.equal(typeof lines[1].anchor_save_ms, "number");
    assert.equal(typeof lines[1].post_save_ms, "number");

    // Seed daemon log line containing "rocmfp4" (must NOT false-positive as alert)
    fs.writeFileSync(
      path.join(tmpDir, "daemon_2026-12.log"),
      "[2026-12-26T12:00:00+09:00] [arkuna-muse-glimmer] Starting (model=/models/muse_glimmer_15_30b_q2_3bit.r9700bin)\n",
    );
    // Append synthetic lean anchor record to verify anchor_save_ms reporting & warning
    const anchorRec = {
      ...lines[1],
      lean_anchor_created: true,
      lean_stripped_turns: 4,
      lean_stripped_chars: 6000,
      anchor_save_ms: 3500.5,
      think_splice: "none",
      anomaly_reasons: [],
    };
    fs.appendFileSync(path.join(tmpDir, files[0]), JSON.stringify(anchorRec) + "\n");

    // Run tools/analyze_pi_logs.py against tmpDir and verify Markdown report
    const report = execFileSync(
      "python3",
      [path.resolve("tools/analyze_pi_logs.py"), "--log-dir", tmpDir, "--days", "14"],
      { encoding: "utf-8" },
    );
    assert.ok(report.includes("| Total turns | 3 |"));
    assert.ok(report.includes("| Daemon alert lines | 0 |"));
    assert.ok(report.includes("Muse-Glimmer-1.5-30B-ROCmFP4 (muse_glimmer)"));
    assert.ok(report.includes("`tool_parse_failed`=1"));
    assert.ok(report.includes("`slow_decode`=1"));
    assert.ok(report.includes("Thinking & Splice"));
    assert.ok(report.includes("stall=1"));
    assert.ok(report.includes("Lean Compaction & Slot Save Timing"));
    assert.ok(report.includes("anchors_created=1"));
    assert.ok(report.includes("anchor_save_ms"));
    assert.ok(report.includes("Thinking stall splice triggered"));
  } finally {
    await mock.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("arkuna-direct: compactViaSlot1 serializes behind in-flight auxiliary streamArkunaDirect over UDS", async () => {
  const sockPath = path.join(os.tmpdir(), `arkuna_test_lock_${process.pid}_${Date.now()}.sock`);
  const mockTok = makeSimpleTokenizer();
  let inFlightGen = 0;
  let overlapped = false;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=131072 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (
      line.startsWith("SET_SAMPLING ") ||
      line.startsWith("SET_REASONING_BUDGET ") ||
      line.startsWith("SET_SAVE_SLOT ")
    ) {
      sock.write("OK\n");
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      sock.write("PP 8 16 1.50\n");
      sock.write("SLOT_SAVED slot=0 tokens=16 added=16 prefill_ms=3.0\n");
    } else if (line.startsWith("GEN ")) {
      // Auxiliary request: delay response to expose race with concurrent compactViaSlot1
      if (inFlightGen > 0) overlapped = true;
      inFlightGen++;
      setTimeout(() => {
        for (const id of mockTok.encode(" to=user<|message|>Aux Title")) {
          sock.write(`T ${id} 1\n`);
        }
        inFlightGen--;
        sock.write(
          "DONE prompt_tokens=30 cached_tokens=0 output_tokens=9 decode_tokens=9 prefill_ms=2.0 decode_ms=5.0 prefill_tok_s=1000.0 decode_tok_s=180.0 spec_steps=2 suffix_steps=0 avg_accept=4.5 draft_len=11 finish=stop saved_slot=-1 saved_pos=0 saved_mode=0 eos_tok=200006\n",
        );
      }, 45);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      if (inFlightGen > 0) overlapped = true;
      inFlightGen++;
      const text = line.startsWith("GEN_FROM_SLOT 0 ")
        ? " to=user<|message|>Main Turn 1"
        : "## Goal\nSerialized compaction summary";
      for (const id of mockTok.encode(text)) {
        sock.write(`T ${id} 1\n`);
      }
      inFlightGen--;
      sock.write(
        "DONE prompt_tokens=50 cached_tokens=16 output_tokens=12 decode_tokens=12 prefill_ms=2.0 decode_ms=5.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=3 suffix_steps=0 avg_accept=4.0 draft_len=11 finish=stop saved_slot=1 saved_pos=62 saved_mode=2 eos_tok=200006\n",
      );
    }
  });

  try {
    const { streamArkunaDirect, compactViaSlot1 } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => mockTok,
      logDir: "off",
    });

    const sys = { role: "system", content: "Main sys" };
    const u1 = { role: "user", content: "Start main" };
    await collectEvents(
      streamArkunaDirect(dummyModel, { messages: [sys, u1] }, { promptCacheKey: "main-sess" }),
    );

    // Launch auxiliary streamArkunaDirect and concurrent compactViaSlot1 without awaiting aux first
    const auxPromise = collectEvents(
      streamArkunaDirect(
        dummyModel,
        {
          messages: [
            { role: "system", content: "Title generator" },
            { role: "user", content: "Title please" },
          ],
        },
        { promptCacheKey: "aux-sess" },
      ),
    );
    await new Promise((r) => setTimeout(r, 10));
    const compactPromise = compactViaSlot1({
      firstKeptEntryId: "entry-1",
      tokensBefore: 4096,
    });

    const [auxEvents, compactRes] = await Promise.all([auxPromise, compactPromise]);
    assert.equal(overlapped, false, "compactViaSlot1 MUST NOT overlap in-flight UDS stream!");
    const auxDone = auxEvents.find((e) => e.type === "done");
    assert.ok(auxDone);
    assert.equal(auxDone.message.content.find((c) => c.type === "text")?.text, "Aux Title");
    assert.ok(compactRes);
    assert.ok(compactRes.summary.includes("Serialized compaction summary"));
  } finally {
    await mock.close();
  }
});

test("Muse-Glimmer-1.5-30B tokenizers v1.0 loads 202K vocab + special tokens and IncrementalTokenStream preserves 100% parity", () => {
  const museTok = getTokenizerForArch("muse_glimmer");
  const sample =
    '<|begin_of_text|><|start|>system<|message|>You are Muse.<|eot|><|start|>user<|message|>Fix bug 12345<|eot|><|start|>assistant to=self<|message|>Planning fix.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name="bash">\n<atem:parameter name="command">pytest -q</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>';
  const ids = museTok.encode(sample, true);
  assert.equal(ids[0], 200000, "Expected <|begin_of_text|> = 200000");
  assert.ok(ids.includes(200022), "Expected <|start|> = 200022");
  assert.ok(ids.includes(200023), "Expected <|message|> = 200023");
  assert.ok(ids.includes(200007), "Expected <|eom|> = 200007");
  assert.ok(ids.includes(200008), "Expected <|eot|> = 200008");
  assert.equal(museTok.decode(ids), sample);

  const chunks = [
    "<|begin_of_text|><|start|>system<|message|>Rules<|eot|>",
    "<|start|>user<|message|>Check 12",
    "345 and Muse",
    "Glimmer日本語<|e",
    "ot|><|start|>assi",
    "stant to=self<|message|>ok<|eom|>",
  ];
  const inc = museTok.createIncrementalStream(true);
  let full = "";
  for (let i = 0; i < chunks.length; i++) {
    const res = inc.append(chunks[i]);
    full += chunks[i];
    if (i === 1) {
      assert.equal(res.rollbackTokens, 0, "Expected 0-rollback fast path after <|eot|>");
    }
    assert.deepStrictEqual(inc.getTokens(), museTok.encode(full, true));
  }
});

test("arkuna-direct: Muse-Glimmer ATEM multi-channel streaming, parallel tool calls, zero-newline slot1 continuation, and compaction", async () => {
  const museTok = getTokenizerForArch("muse_glimmer");
  const sockPath = path.join(os.tmpdir(), `arkuna_test_muse_${process.pid}_${Date.now()}.sock`);
  const sentGenCmds = [];
  let turn = 0;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=32768 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SET_REASONING_BUDGET ")) {
      sock.write("REASONING_BUDGET_SET budget=0 close_tok=-1 inject_len=0\n");
    } else if (line === "CLEAR_GRAFT_RULES") {
      sock.write("GRAFT_RULES_CLEARED\n");
    } else if (line.startsWith("ADD_GRAFT_RULE ")) {
      sock.write("GRAFT_RULE_ADDED count=1\n");
    } else if (line.startsWith("SET_SAVE_SLOT ")) {
      sock.write(`SAVE_SLOT_SET slot=${line.split(" ")[1]}\n`);
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      const n = Number.parseInt(line.split(" ")[4], 10);
      sock.write(`SLOT_SAVED slot=0 tokens=${n} added=${n} prefill_ms=8.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      sentGenCmds.push(line);
      turn++;
      let outText;
      if (turn === 1) {
        outText =
          " to=self<|message|>Need to inspect a.cpp and run tests.<|eom|>" +
          "<|start|>assistant to=commentary<|message|>Checking file and running pytest.<|eom|>" +
          '<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="path">src/a.cpp</atem:parameter>\n<atem:parameter name="limit">40</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>' +
          '<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name="bash">\n<atem:parameter name="command">pytest -q\necho done</atem:parameter>\n</atem:invoke>\n</atem:function_calls>';
      } else if (turn === 2) {
        outText = " to=self<|message|>Tests passed.<|eom|><|start|>assistant to=user<|message|>All fixed!";
      } else {
        outText = "## Goal\nFix a.cpp with Muse-Glimmer";
      }
      const outIds = museTok.encode(outText, true);
      for (const id of outIds) sock.write(`T ${id} 1\n`);
      sock.write(
        `DONE prompt_tokens=150 cached_tokens=80 output_tokens=${outIds.length} decode_tokens=${outIds.length} prefill_ms=5.0 decode_ms=10.0 prefill_tok_s=2000.0 decode_tok_s=185.0 spec_steps=4 suffix_steps=0 graft_steps=2 avg_accept=4.5 draft_len=11 finish=stop saved_slot=1 saved_pos=200 saved_mode=2 eos_tok=200008\n`,
      );
    }
  });

  try {
    const { streamArkunaDirect, compactViaSlot1 } = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => museTok,
      logDir: "off",
    });

    const tools = [
      {
        name: "read",
        description: "Read file",
        parameters: {
          type: "object",
          required: ["path"],
          properties: { path: { type: "string" }, limit: { type: "integer" } },
        },
      },
      {
        name: "bash",
        description: "Run bash",
        parameters: {
          type: "object",
          required: ["command"],
          properties: { command: { type: "string" } },
        },
      },
    ];
    const payloads = [];
    const sys = { role: "system", content: "You are an engineer.", toolsAdded: tools };
    const u1 = { role: "user", content: "Check src/a.cpp" };

    // Turn 1
    const ev1 = await collectEvents(
      streamArkunaDirect(
        { ...dummyModel, id: "Muse-Glimmer-1.5-30B-ROCmFP4" },
        { messages: [sys, u1] },
        { reasoning: "high", onPayload: (p) => payloads.push(p) },
      ),
    );
    const done1 = ev1.find((e) => e.type === "done");
    assert.ok(done1);
    assert.equal(done1.reason, "toolUse");
    assert.equal(payloads[0].draftLen, 11, "Expected D=11 on Muse-Glimmer TP=2");
    assert.ok(mock.commands.includes("SET_SAMPLING 0.600 64 0.950"));
    assert.ok(
      mock.commands.includes("SET_REASONING_BUDGET 2048 200007 198 200007 200022 140680 OPEN 19669 200023"),
      `Expected Muse-Glimmer dynamic OPEN budget cmd, got: ${mock.commands.filter((c) => c.startsWith("SET_REASONING_BUDGET"))}`,
    );
    assert.ok(mock.commands.some((c) => c.startsWith("ADD_GRAFT_RULE ")));

    const think1 = done1.message.content.find((c) => c.type === "thinking");
    const text1 = done1.message.content.find((c) => c.type === "text");
    const calls1 = done1.message.content.filter((c) => c.type === "toolCall");
    assert.equal(think1?.thinking, "Need to inspect a.cpp and run tests.");
    assert.equal(text1?.text, "Checking file and running pytest.");
    assert.equal(calls1.length, 2);
    assert.equal(calls1[0].name, "read");
    assert.deepStrictEqual(calls1[0].arguments, { path: "src/a.cpp", limit: 40 });
    assert.equal(calls1[1].name, "bash");
    assert.deepStrictEqual(calls1[1].arguments, { command: "pytest -q\necho done" });

    // Turn 2: Tool results continuation on slot 1 (must have NO leading "\n" after <|eot|>!)
    const tr1 = { role: "toolResult", toolCallId: calls1[0].id, toolName: "read", content: "int main() {}" };
    const tr2 = { role: "toolResult", toolCallId: calls1[1].id, toolName: "bash", content: "1 passed" };
    const ev2 = await collectEvents(
      streamArkunaDirect(
        { ...dummyModel, id: "Muse-Glimmer-1.5-30B-ROCmFP4" },
        { messages: [sys, u1, done1.message, tr1, tr2] },
        { reasoning: "high", onPayload: (p) => payloads.push(p) },
      ),
    );
    const done2 = ev2.find((e) => e.type === "done");
    assert.ok(done2);
    assert.equal(payloads[1].useSlot, 1);
    assert.equal(done2.message.content.find((c) => c.type === "text")?.text, "All fixed!");

    // Verify slot 1 suffix tokens start directly with <|start|> (200022), NOT "\n"!
    const slot1SuffixIds = sentGenCmds[1]
      .split(" ")
      .slice(5)
      .map((x) => Number.parseInt(x, 10));
    assert.equal(slot1SuffixIds[0], 200022, "Muse-Glimmer slot1 continuation MUST start directly with <|start|> (200022)");

    // Verify full rendered conversation token parity (slot0 + turn1 + <|eot|> + slot1Suffix === full render)
    const fullRendered =
      renderPrefixText("You are an engineer.", tools, "high", "muse_glimmer") +
      renderMessagesRange([u1, done1.message, tr1, tr2], 0, "high", "muse_glimmer");
    const expectedTailText = renderMessagesRange([tr1, tr2], 0, "high", "muse_glimmer");
    assert.deepStrictEqual(slot1SuffixIds, museTok.encode(expectedTailText, true));
    assert.ok(fullRendered.includes('<tool_output name="read">\nint main() {}\n</tool_output><|eot|>'));

    // Compaction via slot1 on Muse-Glimmer
    const compactRes = await compactViaSlot1({ firstKeptEntryId: "e1", tokensBefore: 8192 });
    assert.ok(compactRes);
    assert.equal(compactRes.summary, "## Goal\nFix a.cpp with Muse-Glimmer");
  } finally {
    await mock.close();
  }
});

test("buildToolGraftRules: Muse-Glimmer ATEM rules align with real o200k BPE boundaries across bonus-token shifts", () => {
  const museTok = getTokenizerForArch("muse_glimmer");
  const tools = [
    {
      name: "bash",
      description: "Run bash",
      parameters: {
        type: "object",
        required: ["command"],
        properties: { command: { type: "string" } },
      },
    },
  ];
  const rules = buildToolGraftRules(museTok, tools, "muse_glimmer");
  assert.ok(rules.length >= 5, `Expected >=5 boundary-safe ATEM rules, got ${rules.length}`);

  // Simulate arkuna_serve decode loop with bonus-token (+1) speculative stepping on both single-line and `\n`-prefixed multiline ATEM values
  for (const paramVal of ["pytest -q", "\npython -c 'print(1)'\n"]) {
    const streamText =
      `<|start|>assistant to=self<|message|>Run test<|eom|>` +
      `<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name="bash">\n<atem:parameter name="command">${paramVal}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>`;
    const fullIds = museTok.encode(streamText, true);

    const matchBest = (hist) => {
      let best = null;
      for (const r of rules) {
        if (hist.length < r.trigger.length) continue;
        if (best && r.trigger.length <= best.trigger.length) continue;
        const base = hist.length - r.trigger.length;
        if (r.trigger.every((v, k) => hist[base + k] === v)) best = r;
      }
      return best;
    };

    let pos = 1;
    let graftHits = 0;
    let graftedTokens = 0;
    while (pos < fullIds.length) {
      const hist = fullIds.slice(0, pos);
      const g = matchBest(hist);
      if (g) {
        graftHits++;
        // Every single drafted token MUST match the real BPE token sequence 100% losslessly!
        for (let k = 0; k < g.draft.length; k++) {
          assert.equal(
            g.draft[k],
            fullIds[pos + k],
            `Graft mismatch at k=${k} for val=${JSON.stringify(paramVal)}: drafted ${g.draft[k]} vs actual ${fullIds[pos + k]}`,
          );
        }
        graftedTokens += g.draft.length;
        // Advance by draft.length + 1 (simulating 100% draft acceptance + target bonus token!)
        pos += g.draft.length + 1;
      } else {
        pos += 1;
      }
    }
    assert.ok(graftHits >= 3, `Expected >=3 graft fires (header + param + close), got ${graftHits}`);
    assert.ok(graftedTokens >= 22, `Expected >=22 grafted boilerplate tokens per call, got ${graftedTokens}`);
  }
});

test("arkuna-direct: Muse-Glimmer dynamic reasoning budget (off / no-tools / in-stream stall splice)", async () => {
  const museTok = getTokenizerForArch("muse_glimmer");
  const sockPath = path.join(os.tmpdir(), `arkuna_test_muse_budget_${process.pid}_${Date.now()}.sock`);
  let reqNum = 0;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=32768 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SET_REASONING_BUDGET ")) {
      sock.write("REASONING_BUDGET_SET budget=0 close_tok=-1 inject_len=0 open_len=0\n");
    } else if (line === "CLEAR_GRAFT_RULES") {
      sock.write("GRAFT_RULES_CLEARED\n");
    } else if (line.startsWith("ADD_GRAFT_RULE ")) {
      sock.write("GRAFT_RULE_ADDED count=1\n");
    } else if (line.startsWith("SET_SAVE_SLOT ")) {
      sock.write(`SAVE_SLOT_SET slot=${line.split(" ")[1]}\n`);
    } else if (line.startsWith("SAVE_SLOT 0 ")) {
      const n = Number.parseInt(line.split(" ")[4], 10);
      sock.write(`SLOT_SAVED slot=0 tokens=${n} added=${n} prefill_ms=2.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ") || line.startsWith("GEN ")) {
      reqNum++;
      let outText = "";
      let extraDone = "";
      if (reqNum === 1) {
        outText = " to=user<|message|>OK";
      } else if (reqNum === 2) {
        outText = " to=user<|message|>Brief reply";
      } else {
        outText =
          " to=self<|message|>looping thought...\n<|eom|><|start|>assistant" +
          ' to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="path">src/a.cpp</atem:parameter>\n</atem:invoke>\n</atem:function_calls>';
        extraDone = " think_tokens=42 think_splice=stall";
      }
      const ids = museTok.encode(outText, true);
      for (const id of ids) sock.write(`T ${id} 1\n`);
      sock.write(
        `DONE prompt_tokens=30 cached_tokens=20 output_tokens=${ids.length} decode_tokens=${ids.length} prefill_ms=1.0 decode_ms=2.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=4 suffix_steps=0 graft_steps=0 avg_accept=2.0 draft_len=11 finish=stop saved_slot=1 saved_pos=60 saved_mode=2 eos_tok=200006${extraDone}\n`,
      );
    }
  });

  const { streamArkunaDirect } = createArkunaDirectStream({
    socketPath: sockPath,
    getTokenizer: () => museTok,
  });

  const dummyModel = {
    id: "Muse-Glimmer-1.5-30B-ROCmFP4",
    name: "Muse-Glimmer",
    api: "arkuna-direct",
    provider: "arkuna",
    reasoning: true,
    input: ["text"],
    contextWindow: 32768,
    maxTokens: 2048,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
  const tools = [
    {
      name: "read",
      description: "Read file",
      parameters: { type: "object", required: ["path"], properties: { path: { type: "string" } } },
    },
  ];
  const collect = async (s) => {
    const out = [];
    for await (const ev of s) out.push(ev);
    return out;
  };

  try {
    // 1. reasoning="off" -> disabled
    await collect(
      streamArkunaDirect(
        dummyModel,
        { messages: [{ role: "user", content: "hi" }] },
        { reasoning: "off" },
      ),
    );
    assert.ok(mock.commands.includes("SET_REASONING_BUDGET 0 -1"));

    // 2. reasoning="low" with no tools -> inject forces to=user<|message|>
    const expectNoToolsCmd =
      `SET_REASONING_BUDGET 512 200007 ${museTok.encode("\n<|eom|><|start|>assistant to=user<|message|>", true).join(" ")} ` +
      `OPEN ${museTok.encode("=self<|message|>", true).join(" ")}`;
    await collect(
      streamArkunaDirect(
        dummyModel,
        { messages: [{ role: "user", content: "answer briefly" }] },
        { reasoning: "low" },
      ),
    );
    assert.ok(
      mock.commands.includes(expectNoToolsCmd),
      `Expected no-tools cmd:\n  ${expectNoToolsCmd}\nGot:\n  ${mock.commands.filter((c) => c.startsWith("SET_REASONING_BUDGET")).join("\n  ")}`,
    );

    // 3. reasoning="high" with tools + simulated in-stream stall splice mid-to=self -> closed thinking + read toolCall
    const ev3 = await collect(
      streamArkunaDirect(
        dummyModel,
        { messages: [{ role: "system", content: "sys", tools }, { role: "user", content: "read a.cpp" }] },
        { reasoning: "high" },
      ),
    );
    const done3 = ev3.find((e) => e.type === "done");
    assert.ok(done3);
    assert.equal(done3.reason, "toolUse");
    const think3 = done3.message.content.find((c) => c.type === "thinking");
    const calls3 = done3.message.content.filter((c) => c.type === "toolCall");
    assert.equal(think3?.thinking.trim(), "looping thought...");
    assert.equal(calls3.length, 1);
    assert.equal(calls3[0].name, "read");
    assert.deepStrictEqual(calls3[0].arguments, { path: "src/a.cpp" });
  } finally {
    await mock.close();
  }
});

test("applyLeanDeliberationCompaction + encodeSlotChunkToAssistantEnd: stepped window stripping & 100% chained BPE parity", () => {
  const tools = [
    {
      name: "read",
      description: "Read file",
      parameters: { type: "object", required: ["path"], properties: { path: { type: "string" } } },
    },
  ];
  const msgs = [];
  for (let t = 1; t <= 6; t++) {
    if (t === 1) {
      msgs.push({ role: "user", content: "Inspect repository files." });
    } else {
      msgs.push({
        role: "toolResult",
        toolCallId: `c${t - 1}`,
        toolName: "read",
        content: `content of file_${t - 1}.cpp`,
      });
    }
    msgs.push({
      role: "assistant",
      content: [
        { type: "thinking", thinking: `Detailed deliberation for step ${t}: checking invariants and edge cases.` },
        { type: "toolCall", id: `c${t}`, name: "read", arguments: { path: `file_${t}.cpp` } },
      ],
    });
  }
  msgs.push({ role: "toolResult", toolCallId: "c6", toolName: "read", content: "done" });

  const cfg = { enabled: true, keepRecent: 2, windowStep: 2, minChars: 20 };

  // M = 1..3 assistant turns -> no stripping yet
  for (const m of [1, 2, 3]) {
    const slice = msgs.slice(0, m * 2 + 1);
    const res = applyLeanDeliberationCompaction(slice, cfg);
    assert.equal(res.anchorMsgCount, 0, `Expected no lean strip at M=${m}`);
    assert.equal(res.strippedTurns, 0);
  }

  // M = 4 and M = 5 -> anchor stays at first 2 assistant turns (idx 4)
  for (const m of [4, 5]) {
    const slice = msgs.slice(0, m * 2 + 1);
    const res = applyLeanDeliberationCompaction(slice, cfg);
    assert.equal(res.anchorMsgCount, 4, `Expected anchorMsgCount=4 at M=${m}`);
    assert.equal(res.strippedTurns, 2);
    // Input must never be mutated
    assert.ok(msgs[1].content.some((b) => b.type === "thinking"));
    assert.ok(!res.effectiveMsgs[1].content.some((b) => b.type === "thinking"));
    assert.ok(!res.effectiveMsgs[3].content.some((b) => b.type === "thinking"));
    assert.ok(res.effectiveMsgs[5].content.some((b) => b.type === "thinking"));
  }

  // M = 6 -> anchor steps to 4 stripped assistant turns (idx 8)
  const r6 = applyLeanDeliberationCompaction(msgs, cfg);
  assert.equal(r6.anchorMsgCount, 8);
  assert.equal(r6.strippedTurns, 4);
  assert.ok(!r6.effectiveMsgs[7].content.some((b) => b.type === "thinking"));
  assert.ok(r6.effectiveMsgs[9].content.some((b) => b.type === "thinking"));
  assert.ok(r6.effectiveMsgs[11].content.some((b) => b.type === "thinking"));

  // Default config (no cfg passed) gates Lean Compaction below 96,000 chars and activates above it
  const smallDefault = applyLeanDeliberationCompaction(msgs);
  assert.equal(smallDefault.anchorMsgCount, 0, "Default minContextChars=96000 must skip short contexts");
  const bigMsgs = [];
  for (let t = 1; t <= 10; t++) {
    bigMsgs.push(
      t === 1
        ? { role: "user", content: "Analyze huge trace:\n" + "x".repeat(92000) }
        : { role: "toolResult", toolCallId: `b${t - 1}`, toolName: "read", content: "ok" },
    );
    bigMsgs.push({
      role: "assistant",
      content: [
        { type: "thinking", thinking: `Step ${t} reasoning: ` + "r".repeat(1500) },
        { type: "toolCall", id: `b${t}`, name: "read", arguments: { path: `f${t}.py` } },
      ],
    });
  }
  bigMsgs.push({ role: "toolResult", toolCallId: "b10", toolName: "read", content: "end" });
  const bigDefault = applyLeanDeliberationCompaction(bigMsgs);
  assert.ok(bigDefault.anchorMsgCount > 0, "Default config must activate when ctx >= 96000 chars and stripped >= 4096");
  assert.ok(bigDefault.strippedChars >= 4096);

  // Check pure thinking-only assistant message gets empty text placeholder rather than empty content array
  const onlyThink = stripMessageThinking({ role: "assistant", content: [{ type: "thinking", thinking: "abc" }] });
  assert.equal(onlyThink.strippedChars, 3);
  assert.deepStrictEqual(onlyThink.msg.content, [{ type: "text", text: "" }]);

  // Verify 100% chained BPE token parity on Muse-Glimmer
  {
    const arch = "muse_glimmer";
    const tok = getTokenizerForArch(arch);
    const prefixText = renderPrefixText("You are an engineer.", tools, "high", arch);
    const slot0Ids = tok.encode(prefixText, true);
    const a1Ids = encodeSlotChunkToAssistantEnd(tok, r6.effectiveMsgs, 0, 4, true, arch);
    const a2Ids = encodeSlotChunkToAssistantEnd(tok, r6.effectiveMsgs, 4, 8, false, arch);
    const tailText = renderMessagesRange(r6.effectiveMsgs, 8, "high", arch);
    const tailIds = tok.encode(tailText, true);
    const fullIds = tok.encode(prefixText + renderMessagesRange(r6.effectiveMsgs, 0, "high", arch), true);
    assert.deepStrictEqual(
      [...slot0Ids, ...a1Ids, ...a2Ids, ...tailIds],
      fullIds,
      `Chained SAVE_SLOT anchor BPE parity mismatch on ${arch}`,
    );
  }
});

test("arkuna-direct: Lagged Lean Deliberation Compaction chains O(1) SAVE_SLOT anchors and preserves intermediate slot hits", async () => {
  const museTok = getTokenizerForArch("muse_glimmer");
  const sockPath = path.join(os.tmpdir(), `arkuna_test_lean_${process.pid}_${Date.now()}.sock`);
  const saveSlotCmds = [];
  const genCmds = [];
  let curSaveSlot = 1;
  let turnCounter = 0;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        'INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=32768 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=0 slot1_pos=0\n',
      );
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SET_REASONING_BUDGET ")) {
      sock.write("REASONING_BUDGET_SET budget=2048 close_tok=200007 inject_len=4 open_len=2\n");
    } else if (line.startsWith("SET_SAVE_SLOT ")) {
      curSaveSlot = Number.parseInt(line.split(" ")[1], 10);
      sock.write(`SAVE_SLOT_SET slot=${curSaveSlot}\n`);
    } else if (line.startsWith("SAVE_SLOT ")) {
      const parts = line.split(" ");
      const slot = Number.parseInt(parts[1], 10);
      const startSlot = Number.parseInt(parts[3], 10);
      const nTok = Number.parseInt(parts[4], 10);
      saveSlotCmds.push({ slot, startSlot, nTok });
      sock.write(`SLOT_SAVED slot=${slot} tokens=${nTok} added=${nTok} prefill_ms=3.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      turnCounter++;
      const parts = line.split(" ");
      genCmds.push({ useSlot: Number.parseInt(parts[1], 10), nTok: Number.parseInt(parts[4], 10) });
      const outIds = museTok.encode(
        ` to=self<|message|>Thinking turn ${turnCounter}: analyzing constraints and validating assumptions carefully.<|eom|> to=user<|message|>Reply ${turnCounter}`,
        true,
      );
      for (const id of outIds) sock.write(`T ${id} 1\n`);
      sock.write(
        `DONE prompt_tokens=100 cached_tokens=80 output_tokens=${outIds.length} decode_tokens=${outIds.length} prefill_ms=2.0 decode_ms=2.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=4 suffix_steps=0 graft_steps=0 avg_accept=2.0 draft_len=11 finish=stop saved_slot=${curSaveSlot} saved_pos=${100 + turnCounter * 20} saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  const { streamArkunaDirect } = createArkunaDirectStream({
    socketPath: sockPath,
    getTokenizer: () => museTok,
    leanThink: { enabled: true, keepRecent: 2, windowStep: 2, minChars: 20 },
  });

  const dummyModel = {
    id: "Muse-Glimmer-1.5-30B-ROCmFP4",
    name: "Muse-Glimmer",
    api: "arkuna-direct",
    provider: "arkuna",
    reasoning: true,
    input: ["text"],
    contextWindow: 32768,
    maxTokens: 1024,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
  const collect = async (s) => {
    const out = [];
    for await (const ev of s) out.push(ev);
    return out;
  };

  try {
    const history = [{ role: "system", content: "You are concise." }];
    const payloads = [];
    let lastSaveSlot = -1;

    // 7 sequential turns (M = 0..6 completed assistant messages before each call)
    for (let t = 1; t <= 7; t++) {
      history.push({ role: "user", content: `Step ${t}` });
      const ev = await collect(
        streamArkunaDirect(dummyModel, { messages: [...history] }, {
          reasoning: "high",
          onPayload: (p) => payloads.push(p),
        }),
      );
      const done = ev.find((e) => e.type === "done");
      assert.ok(done, `Turn ${t} failed`);
      history.push(done.message);

      if (t <= 4) {
        assert.equal(payloads[t - 1].leanAnchorCreated, false, `Turn ${t} should not create anchor yet`);
      } else if (t === 5) {
        // M = 4 -> creates Anchor 1 from slot 0 stripping Turns 1..2
        assert.equal(payloads[t - 1].leanAnchorCreated, true);
        assert.equal(payloads[t - 1].leanStrippedTurns, 2);
        const a1 = saveSlotCmds[saveSlotCmds.length - 1];
        assert.equal(a1.startSlot, 0, "Anchor 1 must chain from slot 0");
        assert.equal(payloads[t - 1].useSlot, a1.slot, "Turn 5 must GEN_FROM_SLOT Anchor 1");
      } else if (t === 6) {
        // M = 5 -> between steps! 0 new SAVE_SLOT calls and hits Turn 5's savedSlot directly!
        assert.equal(payloads[t - 1].leanAnchorCreated, false);
        assert.equal(saveSlotCmds.length, 2, "Only slot0 + Anchor 1 should have been saved by Turn 6");
        assert.equal(payloads[t - 1].useSlot, lastSaveSlot, "Turn 6 must reuse Turn 5's savedSlot at 0ms");
      } else if (t === 7) {
        // M = 6 -> creates Anchor 2 chained directly off Anchor 1 (NOT slot 0!)
        assert.equal(payloads[t - 1].leanAnchorCreated, true);
        assert.equal(payloads[t - 1].leanStrippedTurns, 4);
        assert.equal(saveSlotCmds.length, 3, "Expected slot0 + Anchor 1 + Anchor 2");
        const a1 = saveSlotCmds[1];
        const a2 = saveSlotCmds[2];
        assert.equal(a2.startSlot, a1.slot, "Anchor 2 MUST chain off Anchor 1, not slot 0");
        assert.equal(payloads[t - 1].useSlot, a2.slot, "Turn 7 must GEN_FROM_SLOT Anchor 2");
        assert.ok(a2.nTok < a1.nTok + 40, `Expected O(1) incremental Anchor 2 size, got a1=${a1.nTok}, a2=${a2.nTok}`);
      }
      lastSaveSlot = payloads[t - 1].saveSlot;
    }
  } finally {
    await mock.close();
  }
});

test("arkuna-direct: cross-process GET_SLOT_TAGS / SET_SLOT_TAG hydration reuses warm branch slot with 0 SAVE_SLOT", async () => {
  const museTok = getTokenizerForArch("muse_glimmer");
  const sockPath = path.join(os.tmpdir(), `arkuna_test_slottags_${process.pid}_${Date.now()}.sock`);
  const slotPos = new Array(8).fill(0);
  const slotTags = new Array(8).fill("-");
  let curSaveSlot = 1;
  let saveSlotCountInst2 = 0;
  let genCmdsInst2 = [];
  let phase = 1;

  const mock = await startMockArkunaServer(sockPath, (line, sock) => {
    if (line === "INFO") {
      sock.write(
        `INFO model_arch="muse_glimmer" model_name="Muse-Glimmer-1.5-30B" vocab_size=202048 max_seq_len=32768 max_state_slots=8 supports_mtp=0 has_drafter=1 hybrid_suffix=1 tp=2 slot0_pos=${slotPos[0]} slot1_pos=${slotPos[1]} slot_tags=1\n`,
      );
    } else if (line === "GET_SLOT_TAGS") {
      const items = slotPos.map((p, i) => `s${i}=${p}:${slotTags[i]}`).join(" ");
      sock.write(`SLOT_TAGS count=8 ${items}\n`);
    } else if (line.startsWith("SET_SLOT_TAG ")) {
      const parts = line.split(" ");
      const slot = Number.parseInt(parts[1], 10);
      const pos = Number.parseInt(parts[2], 10);
      const tag = parts[3];
      if (slotPos[slot] !== pos) {
        sock.write(`ERR slot_pos_mismatch actual=${slotPos[slot]}\n`);
      } else {
        slotTags[slot] = tag;
        sock.write(`SLOT_TAG_SET slot=${slot} pos=${pos}\n`);
      }
    } else if (line.startsWith("SET_SAMPLING ")) {
      sock.write("SAMPLING_SET temperature=0.600 top_k=64 top_p=0.950 seed=42 ears=0.000\n");
    } else if (line.startsWith("SET_REASONING_BUDGET ")) {
      sock.write("REASONING_BUDGET_SET budget=2048 close_tok=200007 inject_len=4 open_len=2\n");
    } else if (line.startsWith("SET_SAVE_SLOT ")) {
      curSaveSlot = Number.parseInt(line.split(" ")[1], 10);
      sock.write(`SAVE_SLOT_SET slot=${curSaveSlot}\n`);
    } else if (line.startsWith("SAVE_SLOT ")) {
      if (phase === 2) saveSlotCountInst2++;
      const parts = line.split(" ");
      const slot = Number.parseInt(parts[1], 10);
      const nTok = Number.parseInt(parts[4], 10);
      slotPos[slot] = nTok;
      slotTags[slot] = "-";
      sock.write(`SLOT_SAVED slot=${slot} tokens=${nTok} added=${nTok} prefill_ms=2.0\n`);
    } else if (line.startsWith("GEN_FROM_SLOT ")) {
      const parts = line.split(" ");
      if (phase === 2) genCmdsInst2.push({ slot: Number.parseInt(parts[1], 10), nTok: Number.parseInt(parts[4], 10) });
      const outIds = museTok.encode(" to=user<|message|>Reply OK.", true);
      for (const id of outIds) sock.write(`T ${id} 1\n`);
      const newPos = slotPos[Number.parseInt(parts[1], 10)] + Number.parseInt(parts[4], 10) + outIds.length;
      slotPos[curSaveSlot] = newPos;
      slotTags[curSaveSlot] = "-";
      sock.write(
        `DONE prompt_tokens=50 cached_tokens=40 output_tokens=${outIds.length} decode_tokens=${outIds.length} prefill_ms=2.0 decode_ms=2.0 prefill_tok_s=1000.0 decode_tok_s=200.0 spec_steps=4 suffix_steps=0 graft_steps=0 avg_accept=2.0 draft_len=11 finish=stop saved_slot=${curSaveSlot} saved_pos=${newPos} saved_mode=2 eos_tok=200006\n`,
      );
    }
  });

  const dummyModel = {
    id: "Muse-Glimmer-1.5-30B-ROCmFP4",
    api: "arkuna-direct-v1",
    provider: "arkuna-direct",
    reasoning: true,
    input: ["text"],
    contextWindow: 32768,
    maxTokens: 256,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
  const collect = async (s) => {
    const out = [];
    for await (const ev of s) out.push(ev);
    return out;
  };

  try {
    // Process 1: runs Turn 1 and populates slot 0 + slot 1 tags on server
    const inst1 = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => museTok,
      logDir: "off",
    });
    const sys = { role: "system", content: "You are concise." };
    const u1 = { role: "user", content: "Hello Turn 1" };
    const ev1 = await collect(inst1.streamArkunaDirect(dummyModel, { messages: [sys, u1] }, { reasoning: "high" }));
    const a1 = ev1.find((e) => e.type === "done").message;
    inst1.client.abort();

    // Process 2 (fresh instance, empty in-memory branchSlots): must hydrate slot 0 + slot 1 via GET_SLOT_TAGS!
    phase = 2;
    const inst2 = createArkunaDirectStream({
      socketPath: sockPath,
      getTokenizer: () => museTok,
      logDir: "off",
    });
    const ev2 = await collect(
      inst2.streamArkunaDirect(
        dummyModel,
        { messages: [sys, u1, a1, { role: "user", content: "Follow-up Turn 2" }] },
        { reasoning: "high" },
      ),
    );
    assert.ok(ev2.find((e) => e.type === "done"));
    assert.equal(saveSlotCountInst2, 0, "Instance 2 must NOT re-run SAVE_SLOT when warm tags match!");
    assert.equal(genCmdsInst2.length, 1);
    assert.equal(genCmdsInst2[0].slot, 1, "Instance 2 must resume directly from hydrated slot 1!");
    inst2.client.abort();
  } finally {
    await mock.close();
  }
});

test("text-only guard replaces ImageContent blocks with explicit placeholder for Muse-Glimmer", () => {
  const msgs = [
    {
      role: "user",
      content: [
        { type: "text", text: "Inspect this frame:" },
        { type: "image", data: "AAAA", mimeType: "image/png" },
      ],
    },
  ];
  const museBlocks = arkunaDirect.renderTurnBlocks(msgs, 0, "muse_glimmer");
  assert.equal(museBlocks.length, 1);
  assert.match(museBlocks[0].text, /Inspect this frame:/);
  assert.match(museBlocks[0].text, /\[Image omitted: Arkuna is a text-only inference engine\]/);
});
