import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TEST_SOCK = "/tmp/arkuna_test_oai.sock";

async function startServer() {
  try { fs.unlinkSync(TEST_SOCK); } catch {}
  const arch = process.env.ARKUNA_TEST_ARCH || "muse_glimmer";
  const tp = process.env.ARKUNA_TEST_TP || "2";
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

  const args = [
    "--experimental-transform-types",
    path.join(ROOT, "pi_extension/openai-server.ts"),
    "--host", "127.0.0.1",
    "--port", "0",
    "--arch", arch,
    "--model", model,
    "--mtp", mtp,
    "--tp", tp,
    ...(tp === "1" ? ["--device", process.env.ARKUNA_TEST_DEVICE || "1"] : []),
    "--max-seq-len", "8192",
    "--socket", TEST_SOCK,
  ];
  const proc = spawn("node", args, { stdio: ["ignore", "pipe", "pipe"] });
  const baseUrl = await new Promise((resolve, reject) => {
    let out = "";
    let err = "";
    const timer = setTimeout(() => reject(new Error(`Server start timeout\n${out}\n${err}`)), 180000);
    proc.stdout.on("data", (d) => {
      out += d.toString("utf-8");
      const m = out.match(/listening on (http:\/\/127\.0\.0\.1:\d+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
    proc.stderr.on("data", (d) => {
      err += d.toString("utf-8");
      if (process.env.VERBOSE === "1") process.stderr.write(d);
    });
    proc.once("exit", (c) => { clearTimeout(timer); reject(new Error(`Server exited early (${c})\n${out}\n${err}`)); });
  });
  return { proc, baseUrl, arch };
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${text}`);
  return JSON.parse(text);
}

async function main() {
  const { proc, baseUrl, arch } = await startServer();
  try {
    // 1. /health, /v1/models, /metrics
    const health = await (await fetch(`${baseUrl}/health`)).json();
    assert.equal(health.status, "ok");
    const models = await (await fetch(`${baseUrl}/v1/models`)).json();
    assert.ok(models.data.length >= 1);
    const metrics = await (await fetch(`${baseUrl}/metrics`)).json();
    assert.ok(Array.isArray(metrics.gpus) && metrics.gpus.length >= 1);
    console.log(`[oai] PASS /health, /v1/models (${health.model}), /metrics (gpus=${metrics.gpus.length})`);

    // 2. /v1/tokenize
    const tokRes = await postJson(`${baseUrl}/v1/tokenize`, { text: "Hello, Arkuna!" });
    assert.ok(Array.isArray(tokRes.tokens) && tokRes.count === tokRes.tokens.length && tokRes.count > 0);
    console.log(`[oai] PASS /v1/tokenize count=${tokRes.count}`);

    // 3. /v1/completions with stop + logprobs + min_p + repetition_penalty
    const cmpl = await postJson(`${baseUrl}/v1/completions`, {
      prompt: "Count from 1 to 10 separated by commas: 1, 2, 3,",
      max_tokens: 32,
      temperature: 0.7,
      top_k: 0,
      top_p: 0.95,
      min_p: 0.05,
      repetition_penalty: 1.05,
      logprobs: true,
      stop: ["7"],
    });
    assert.ok(cmpl.choices[0].text.length > 0);
    assert.ok(!cmpl.choices[0].text.includes("7"), `stop string '7' leaked: ${cmpl.choices[0].text}`);
    assert.ok(Array.isArray(cmpl.choices[0].logprobs?.token_logprobs) && cmpl.choices[0].logprobs.token_logprobs.length > 0);
    assert.ok(cmpl.choices[0].logprobs.token_logprobs.every((x) => Number.isFinite(x) && x <= 0.01));
    console.log(`[oai] PASS /v1/completions text=${JSON.stringify(cmpl.choices[0].text)} finish=${cmpl.choices[0].finish_reason} lp0=${cmpl.choices[0].logprobs.token_logprobs[0].toFixed(3)}`);

    // 4. /v1/chat/completions (non-streaming, thinking off)
    const chat = await postJson(`${baseUrl}/v1/chat/completions`, {
      messages: [{ role: "user", content: "Reply with the exact single word: OK" }],
      max_tokens: 32,
      temperature: 0.0,
      enable_thinking: false,
    });
    assert.ok(chat.choices[0].message.content?.toUpperCase().includes("OK"), `unexpected reply: ${JSON.stringify(chat.choices[0])}`);
    console.log(`[oai] PASS /v1/chat/completions reply=${JSON.stringify(chat.choices[0].message.content)} dec=${chat.arkuna_metrics?.decode_tok_s?.toFixed(1)} tok/s`);

    // 5. /v1/chat/completions (streaming SSE + include_usage)
    const sseRes = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "Say hello in one short sentence." }],
        max_tokens: 32,
        stream: true,
        enable_thinking: false,
        stream_options: { include_usage: true },
      }),
    });
    const sseText = await sseRes.text();
    assert.ok(sseText.includes("data: [DONE]"), "SSE missing [DONE]");
    assert.ok(sseText.includes('"usage"'), "SSE missing usage chunk");
    console.log(`[oai] PASS /v1/chat/completions SSE streaming`);

    // 5b. Shared-Prefix Mini-Thought Fork via OpenAI standard n=4 (Muse-Glimmer)
    if (arch === "muse_glimmer") {
      const forkChat = await postJson(`${baseUrl}/v1/chat/completions`, {
        messages: [{ role: "user", content: "Suggest one vivid 5-word sci-fi story title." }],
        n: 4,
        max_tokens: 32,
        temperature: 0.9,
        top_k: 40,
        top_p: 0.95,
        enable_thinking: false,
      });
      assert.equal(forkChat.choices.length, 4, `expected 4 fork choices, got ${forkChat.choices.length}`);
      assert.equal(forkChat.arkuna_metrics?.fork_branches, 4);
      const distinct = new Set(forkChat.choices.map((c) => (c.message?.content || "").trim()).filter(Boolean));
      assert.ok(distinct.size >= 2, `expected diverse fork choices, got ${distinct.size}: ${JSON.stringify(forkChat.choices)}`);
      console.log(`[oai] PASS /v1/chat/completions n=4 Shared-Prefix Fork (distinct=${distinct.size}/4, total_tok_s=${forkChat.arkuna_metrics?.total_tok_s?.toFixed(1)})`);
    }

    // 6. Optional Wave 4 Grammar tests (enabled when ARKUNA_TEST_GRAMMAR=1)
    if (process.env.ARKUNA_TEST_GRAMMAR === "1") {
      const jo = await postJson(`${baseUrl}/v1/chat/completions`, {
        messages: [{ role: "user", content: "Return a JSON object with keys city and country for Tokyo." }],
        max_tokens: 64,
        temperature: 0.0,
        enable_thinking: false,
        response_format: { type: "json_object" },
      });
      const joParsed = JSON.parse(jo.choices[0].message.content);
      assert.equal(typeof joParsed, "object");
      console.log(`[oai] PASS json_object (thinking=off): ${jo.choices[0].message.content} avg_acc=${jo.arkuna_metrics?.avg_accept}`);

      const schema = {
        type: "object",
        properties: {
          name: { type: "string" },
          score: { type: "integer" },
          status: { type: "string", enum: ["ok", "fail"] },
          tags: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 3 },
        },
        required: ["name", "score", "status", "tags"],
        additionalProperties: false,
      };
      const js = await postJson(`${baseUrl}/v1/chat/completions`, {
        messages: [{ role: "user", content: "Output JSON for name='arkuna', score=100, status='ok', tags=['gpu','hip']." }],
        max_tokens: 96,
        temperature: 0.0,
        enable_thinking: false,
        response_format: { type: "json_schema", json_schema: { name: "Eval", strict: true, schema } },
      });
      const jsParsed = JSON.parse(js.choices[0].message.content);
      assert.equal(typeof jsParsed.name, "string");
      assert.ok(Number.isInteger(jsParsed.score));
      assert.ok(["ok", "fail"].includes(jsParsed.status));
      assert.ok(Array.isArray(jsParsed.tags) && jsParsed.tags.length >= 1 && jsParsed.tags.length <= 3);
      assert.deepEqual(Object.keys(jsParsed).sort(), ["name", "score", "status", "tags"]);
      console.log(`[oai] PASS json_schema (thinking=off, spec): ${js.choices[0].message.content} avg_acc=${js.arkuna_metrics?.avg_accept}`);

      const jsThink = await postJson(`${baseUrl}/v1/chat/completions`, {
        messages: [{ role: "user", content: "Think briefly, then output JSON for name='rocm', score=42, status='ok', tags=['rdna4']." }],
        max_tokens: 256,
        temperature: 0.0,
        reasoning_effort: "low",
        response_format: { type: "json_schema", json_schema: { name: "Eval", strict: true, schema } },
      });
      const jsThinkParsed = JSON.parse(jsThink.choices[0].message.content);
      assert.deepEqual(Object.keys(jsThinkParsed).sort(), ["name", "score", "status", "tags"]);
      assert.ok(Number.isInteger(jsThinkParsed.score));
      console.log(`[oai] PASS json_schema (thinking=low, spec): ${jsThink.choices[0].message.content} avg_acc=${jsThink.arkuna_metrics?.avg_accept} think_tokens=${jsThink.arkuna_metrics?.think_tokens} splice=${jsThink.arkuna_metrics?.think_splice}`);

      // Phase 1a: Trivial reasoning_effort="low" prompt should finish cleanly without splicing
      const noSplice = await postJson(`${baseUrl}/v1/chat/completions`, {
        messages: [{ role: "user", content: "Reply with the single word PONG" }],
        max_tokens: 128,
        temperature: 0.0,
        reasoning_effort: "low",
      });
      assert.ok(noSplice.choices[0].message.content?.toUpperCase().includes("PONG"), `unexpected PONG reply: ${JSON.stringify(noSplice.choices[0])}`);
      assert.equal(noSplice.arkuna_metrics?.think_splice, "none", `unexpected splice on trivial prompt: ${JSON.stringify(noSplice.arkuna_metrics)}`);
      console.log(`[oai] PASS trivial reasoning_effort=low (no splice): ${JSON.stringify(noSplice.choices[0].message.content)} think_tokens=${noSplice.arkuna_metrics?.think_tokens}`);

      // Phase 1b: Tight thinking budget splice + json_schema
      const budgetRes = await postJson(`${baseUrl}/v1/chat/completions`, {
        messages: [{
          role: "user",
          content: "Think carefully step by step to compute 37 * 43 + 19, then output JSON for name='math', score=<result>, status='ok', tags=['budget'].",
        }],
        max_tokens: 96,
        temperature: 0.0,
        reasoning_effort: "xhigh",
        response_format: { type: "json_schema", json_schema: { name: "Eval", strict: true, schema } },
      });
      const budgetParsed = JSON.parse(budgetRes.choices[0].message.content);
      assert.deepEqual(Object.keys(budgetParsed).sort(), ["name", "score", "status", "tags"]);
      assert.ok(Number.isInteger(budgetParsed.score));
      assert.equal(budgetRes.arkuna_metrics?.think_splice, "budget", `expected budget splice, got: ${JSON.stringify(budgetRes.arkuna_metrics)}`);
      console.log(`[oai] PASS budget splice + json_schema: ${budgetRes.choices[0].message.content} think_tokens=${budgetRes.arkuna_metrics?.think_tokens} splice=${budgetRes.arkuna_metrics?.think_splice} (score=${budgetParsed.score})`);

      // Phase 1c-1: Anti-false-positive check via HTTP (numbered reasoning list must NOT trigger stall)
      const enumRes = await postJson(`${baseUrl}/v1/chat/completions`, {
        messages: [{
          role: "user",
          content: "Think through steps 1 to 5 in a brief numbered list, then output JSON for name='enum_ok', score=5, status='ok', tags=['list'].",
        }],
        max_tokens: 512,
        temperature: 0.0,
        reasoning_effort: "medium",
        response_format: { type: "json_schema", json_schema: { name: "Eval", strict: true, schema } },
      });
      let enumParsed;
      try {
        enumParsed = JSON.parse(enumRes.choices[0].message.content);
      } catch (e) {
        throw new Error(`enumRes invalid JSON: ${JSON.stringify(enumRes.choices[0])} metrics=${JSON.stringify(enumRes.arkuna_metrics)} err=${e}`);
      }
      assert.deepEqual(Object.keys(enumParsed).sort(), ["name", "score", "status", "tags"]);
      assert.equal(enumParsed.name, "enum_ok");
      assert.equal(enumParsed.score, 5);
      assert.notEqual(enumRes.arkuna_metrics?.think_splice, "stall", `unexpected false-positive stall: ${JSON.stringify(enumRes.arkuna_metrics)}`);
      console.log(`[oai] PASS numbered list (no false-positive stall): ${enumRes.choices[0].message.content} think_tokens=${enumRes.arkuna_metrics?.think_tokens} splice=${enumRes.arkuna_metrics?.think_splice}`);

      // Phase 1c-2: Deterministic real-GPU N-gram Stall early splice + json_schema over UDS TEST_SOCK
      const baseTokRes = await postJson(`${baseUrl}/v1/tokenize`, {
        messages: [{ role: "user", content: "Output JSON for name='stall_guard', score=7, status='ok', tags=['stall']." }],
        reasoning_effort: "high",
      });
      const loopTailText =
        (arch === "muse_glimmer" ? " to=self<|message|>" : "\n") +
        "Wait, let me double-check the cache line stride alignment offset invariant before proceeding.\n".repeat(6);
      const loopTailRes = await postJson(`${baseUrl}/v1/tokenize`, { text: loopTailText });
      const stallPromptIds = baseTokRes.tokens.concat(loopTailRes.tokens);
      const tokStr = async (text) => (await postJson(`${baseUrl}/v1/tokenize`, { text })).tokens;
      const closeTokIds = await tokStr(arch === "muse_glimmer" ? "<|eom|>" : "</think>");
      const openIds = arch === "muse_glimmer" ? await tokStr("=self<|message|>") : [];
      const injectIds = arch === "muse_glimmer" ? await tokStr("\n<|eom|><|start|>assistant to=user<|message|>") : closeTokIds;
      const trigIds = arch === "muse_glimmer" ? await tokStr("=user<|message|>") : closeTokIds;
      const draftLen = arch === "muse_glimmer" ? 11 : 7;

      const udsRun = await new Promise((resolve, reject) => {
        const sock = net.createConnection(TEST_SOCK);
        let buf = "";
        const waiters = [];
        const lines = [];
        const nextLine = () => {
          if (lines.length > 0) return Promise.resolve(lines.shift());
          return new Promise((res, rej) => waiters.push({ res, rej }));
        };
        sock.on("data", (d) => {
          buf += d.toString("utf-8");
          let nl;
          while ((nl = buf.indexOf("\n")) !== -1) {
            const ln = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (waiters.length > 0) waiters.shift().res(ln);
            else lines.push(ln);
          }
        });
        sock.on("error", (err) => {
          while (waiters.length > 0) waiters.shift().rej(err);
          reject(err);
        });
        const cmdExpect = async (cmd, prefix) => {
          sock.write(cmd + "\n");
          const resp = await nextLine();
          if (!resp.startsWith(prefix)) throw new Error(`Expected ${prefix} for '${cmd}', got '${resp}'`);
          return resp;
        };
        (async () => {
          await cmdExpect("SET_SAMPLING 0 64 0.95 42 0.0 0 1 0 0", "SAMPLING_SET ");
          await cmdExpect("SET_SAVE_SLOT -1", "SAVE_SLOT_SET ");
          const openPart = openIds.length ? ` OPEN ${openIds.join(" ")}` : "";
          await cmdExpect(`SET_REASONING_BUDGET 512 ${closeTokIds[0]} ${injectIds.join(" ")}${openPart}`, "REASONING_BUDGET_SET ");
          await cmdExpect(`SET_GRAMMAR_TRIGGER ${trigIds.length} ${trigIds.join(" ")}`, "GRAMMAR_TRIGGER_SET ");
          await cmdExpect(`SET_GRAMMAR json_schema ${JSON.stringify(schema)}`, "GRAMMAR_SET ");
          sock.write(`GEN ${draftLen} 256 ${stallPromptIds.length} ${stallPromptIds.join(" ")}\n`);
          const tokIds = [];
          let doneKv = {};
          while (true) {
            const ln = await nextLine();
            if (ln.startsWith("PP ")) continue;
            if (ln.startsWith("ERR ")) throw new Error(ln);
            if (ln.startsWith("T ")) {
              tokIds.push(Number.parseInt(ln.split(" ")[1], 10));
            } else if (ln.startsWith("DONE ")) {
              for (const kv of ln.slice(5).split(" ")) {
                const eq = kv.indexOf("=");
                if (eq > 0) doneKv[kv.slice(0, eq)] = kv.slice(eq + 1);
              }
              break;
            }
          }
          sock.end();
          resolve({ tokIds, doneKv });
        })().catch((e) => { sock.destroy(); reject(e); });
      });

      const stallThinkTokens = Number.parseInt(udsRun.doneKv.think_tokens || "0", 10);
      const stallDecoded = (await postJson(`${baseUrl}/v1/detokenize`, { tokens: udsRun.tokIds })).text;
      assert.equal(
        udsRun.doneKv.think_splice,
        "stall",
        `expected stall splice, got done=${JSON.stringify(udsRun.doneKv)} decoded=${JSON.stringify(stallDecoded)}`,
      );
      assert.ok(
        stallThinkTokens >= 32 && stallThinkTokens < 150,
        `expected early stall cutoff (32..149 think tokens, well below 512 budget), got ${stallThinkTokens}`,
      );
      const marker = arch === "muse_glimmer" ? "<|message|>" : "</think>";
      const mIdx = stallDecoded.lastIndexOf(marker);
      assert.ok(mIdx !== -1, `missing post-splice marker ${marker} in ${JSON.stringify(stallDecoded)}`);
      const jsonTail = stallDecoded.slice(mIdx + marker.length).replace(/(?:<\|eot\|>|<\|eom\|>|<\|end_of_text\|>|<\|im_end\|>)+$/g, "").trim();
      const stallParsed = JSON.parse(jsonTail);
      assert.deepEqual(stallParsed, { name: "stall_guard", score: 7, status: "ok", tags: ["stall"] });
      console.log(`[oai] PASS deterministic UDS stall early splice + json_schema: ${jsonTail} think_tokens=${stallThinkTokens} splice=${udsRun.doneKv.think_splice}`);
    }

    console.log(`[oai] ALL TESTS PASSED on ${arch}!`);
  } finally {
    proc.kill("SIGTERM");
    await new Promise((r) => proc.once("exit", r));
    try { fs.unlinkSync(TEST_SOCK); } catch {}
  }
}

main().catch((err) => {
  console.error("[oai] FAIL:", err);
  process.exit(1);
});
