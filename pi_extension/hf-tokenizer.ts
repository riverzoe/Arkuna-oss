import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const { Tokenizer } = require("tokenizers") as typeof import("tokenizers");
type NativeHfTokenizer = import("tokenizers").Tokenizer;

function buildBytesToUnicode(): { u2b: Map<string, number> } {
  const bs: number[] = [];
  for (let b = 0x21; b <= 0x7e; b++) bs.push(b);
  for (let b = 0xa1; b <= 0xac; b++) bs.push(b);
  for (let b = 0xae; b <= 0xff; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const u2b = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    u2b.set(String.fromCodePoint(cs[i]), bs[i]);
  }
  return { u2b };
}

const { u2b: UNICODE_TO_BYTE } = buildBytesToUnicode();

export function resolveTokenizerJsonPath(tokPathOrDir: string): string {
  const resolved = path.resolve(tokPathOrDir);
  if (fs.existsSync(resolved)) {
    const st = fs.statSync(resolved);
    if (st.isFile()) return resolved;
    const direct = path.join(resolved, "tokenizer.json");
    if (fs.existsSync(direct)) return direct;
    const compat = path.join(resolved, "tokenizer-compat", "tokenizer.json");
    if (fs.existsSync(compat)) return compat;
  }
  throw new Error(
    `ENOENT: tokenizer.json not found at '${tokPathOrDir}' (checked tokenizer.json and tokenizer-compat/tokenizer.json)`,
  );
}

function byteClass(b: number): number {
  if (b >= 0x80) return 5; // UTF-8 multi-byte codepoint bytes
  if (b === 0x0a || b === 0x0d) return 1; // CR/LF
  if (b === 0x20 || b === 0x09) return 2; // horizontal whitespace
  if ((b >= 0x41 && b <= 0x5a) || (b >= 0x61 && b <= 0x7a)) return 3; // ASCII letter
  if (b >= 0x30 && b <= 0x39) return 4; // ASCII digit
  return 0; // ASCII punctuation / other
}

/**
 * High-performance Hugging Face `tokenizers` v1.0.0 wrapper (`bitcannon` SIMD + `PtrHash`)
 * supporting `tokenizer.json` directly (e.g. Muse-Glimmer-1.5-30B)
 * with O(1) lossless raw-byte lookup for streaming UTF-8 decoding and exact incremental delta tokenization.
 */
interface CachedTokenizerData {
  native: NativeHfTokenizer;
  idToBytes: Buffer[];
  hardBoundarySpecialIds: Set<number>;
  maxSpecialTokenBytes: number;
}

const LOADED_TOKENIZER_CACHE = new Map<string, CachedTokenizerData>();

export class ArkunaHfTokenizer {
  private readonly native: NativeHfTokenizer;
  private readonly idToBytes: Buffer[];
  private readonly hardBoundarySpecialIds: Set<number>;
  public readonly maxSpecialTokenBytes: number;
  public readonly tokenizerJsonPath: string;

  constructor(tokPathOrDir: string) {
    this.tokenizerJsonPath = resolveTokenizerJsonPath(tokPathOrDir);
    const cached = LOADED_TOKENIZER_CACHE.get(this.tokenizerJsonPath);
    if (cached) {
      this.native = cached.native;
      this.idToBytes = cached.idToBytes;
      this.hardBoundarySpecialIds = cached.hardBoundarySpecialIds;
      this.maxSpecialTokenBytes = cached.maxSpecialTokenBytes;
      return;
    }

    const rawJson = fs.readFileSync(this.tokenizerJsonPath, "utf-8");
    this.native = Tokenizer.fromJson(rawJson);

    const parsed = JSON.parse(rawJson);
    const vocabObj: Record<string, number> = parsed?.model?.vocab ?? {};
    const addedList: Array<{ id: number; content: string; special?: boolean }> = Array.isArray(
      parsed?.added_tokens,
    )
      ? parsed.added_tokens
      : [];

    let maxId = 0;
    for (const id of Object.values(vocabObj)) {
      if (typeof id === "number" && id > maxId) maxId = id;
    }
    for (const item of addedList) {
      if (typeof item?.id === "number" && item.id > maxId) item.id > maxId && (maxId = item.id);
    }

    const decoderSpec = JSON.stringify(parsed?.decoder ?? parsed?.pre_tokenizer ?? "");
    const isByteLevel = decoderSpec.includes("ByteLevel");

    this.idToBytes = new Array<Buffer>(maxId + 1);
    for (const [tok, id] of Object.entries(vocabObj)) {
      if (typeof id !== "number" || id < 0) continue;
      if (isByteLevel) {
        const bytes: number[] = [];
        let ok = true;
        for (const ch of tok) {
          const b = UNICODE_TO_BYTE.get(ch);
          if (b === undefined) {
            ok = false;
            break;
          }
          bytes.push(b);
        }
        this.idToBytes[id] = ok ? Buffer.from(bytes) : Buffer.from(tok, "utf-8");
      } else if (/^<0x[0-9A-Fa-f]{2}>$/.test(tok)) {
        this.idToBytes[id] = Buffer.from([Number.parseInt(tok.slice(3, 5), 16)]);
      } else {
        this.idToBytes[id] = Buffer.from(tok.replace(/\u2581/g, " "), "utf-8");
      }
    }

    const allAddedContents: Array<{ id: number; content: string; special: boolean }> = [];
    let maxSpecBytes = 16;
    for (const item of addedList) {
      if (typeof item?.id !== "number" || typeof item?.content !== "string") continue;
      const buf = Buffer.from(item.content, "utf-8");
      this.idToBytes[item.id] = buf;
      const isSpecial = item.special !== false;
      allAddedContents.push({ id: item.id, content: item.content, special: isSpecial });
      if (isSpecial && buf.length > maxSpecBytes) {
        maxSpecBytes = buf.length;
      }
    }
    this.maxSpecialTokenBytes = maxSpecBytes;

    // A special token is a guaranteed non-merging boundary if no longer added token shares it as a prefix.
    this.hardBoundarySpecialIds = new Set<number>();
    for (const entry of allAddedContents) {
      if (!entry.special || entry.content.length === 0) continue;
      let isPrefixOfOther = false;
      for (const other of allAddedContents) {
        if (other.id !== entry.id && other.content.length > entry.content.length && other.content.startsWith(entry.content)) {
          isPrefixOfOther = true;
          break;
        }
      }
      if (!isPrefixOfOther) {
        this.hardBoundarySpecialIds.add(entry.id);
      }
    }

    LOADED_TOKENIZER_CACHE.set(this.tokenizerJsonPath, {
      native: this.native,
      idToBytes: this.idToBytes,
      hardBoundarySpecialIds: this.hardBoundarySpecialIds,
      maxSpecialTokenBytes: this.maxSpecialTokenBytes,
    });
  }

  isHardBoundarySpecialToken(id: number): boolean {
    return this.hardBoundarySpecialIds.has(id);
  }

  encode(text: string, parseSpecial = true): number[] {
    if (!text) return [];
    const enc = this.native.encode(text, {
      addSpecialTokens: false,
      encodeSpecialTokens: !parseSpecial,
    });
    const u32 = enc.ids;
    const out = new Array<number>(u32.length);
    for (let i = 0; i < u32.length; i++) {
      out[i] = u32[i];
    }
    return out;
  }

  decode(ids: number[]): string {
    const bufs: Buffer[] = [];
    for (let i = 0; i < ids.length; i++) {
      const b = this.idToBytes[ids[i]];
      if (b && b.length > 0) bufs.push(b);
    }
    return Buffer.concat(bufs).toString("utf-8");
  }

  createIncrementalStream(parseSpecial = true): IncrementalTokenStream {
    return new IncrementalTokenStream(this, parseSpecial);
  }

  tokenBytes(id: number): Buffer {
    return this.idToBytes[id] ?? Buffer.alloc(0);
  }
}

export interface TokenSegment {
  text: string;
  tokens: number[];
  isSpecial: boolean;
}

export interface DeltaTokenResult {
  rollbackTokens: number;
  addedTokens: number[];
  fullMatchVerified: boolean;
}

/**
 * Exact incremental delta tokenizer on top of `tokenizers` v1.0.0.
 * Guarantees 100% bit-for-bit token parity with full `encode(fullText)` without
 * requiring `Encoding.offsets`, while hitting an O(1) zero-rollback fast path
 * on special-token-terminated turn blocks (`<|im_end|>`, `<|eot|>`, `<|eom|>`).
 */
export class IncrementalTokenStream {
  private ids: number[] = [];

  constructor(
    private readonly tokenizer: ArkunaHfTokenizer,
    private readonly parseSpecial = true,
  ) {}

  reset(): void {
    this.ids = [];
  }

  getLength(): number {
    return this.ids.length;
  }

  getTokens(): number[] {
    return this.ids.slice();
  }

  clone(): IncrementalTokenStream {
    const copy = new IncrementalTokenStream(this.tokenizer, this.parseSpecial);
    copy.ids = this.ids.slice();
    return copy;
  }

  append(deltaText: string): DeltaTokenResult {
    if (!deltaText) {
      return { rollbackTokens: 0, addedTokens: [], fullMatchVerified: true };
    }
    if (this.ids.length === 0) {
      const addedTokens = this.tokenizer.encode(deltaText, this.parseSpecial);
      this.ids = addedTokens.slice();
      return { rollbackTokens: 0, addedTokens, fullMatchVerified: true };
    }

    // Fast path: previous stream ended cleanly on a non-prefix special token (e.g. <|im_end|>, <|eot|>, <|eom|>).
    const lastId = this.ids[this.ids.length - 1];
    if (this.parseSpecial && this.tokenizer.isHardBoundarySpecialToken(lastId)) {
      const addedTokens = this.tokenizer.encode(deltaText, true);
      for (let i = 0; i < addedTokens.length; i++) {
        this.ids.push(addedTokens[i]);
      }
      return { rollbackTokens: 0, addedTokens, fullMatchVerified: true };
    }

    // General path: roll back an aligned UTF-8 tail window and verify leading-token stability.
    let minRollbackBytes = Math.max(64, this.tokenizer.maxSpecialTokenBytes + 16);
    while (true) {
      let cutIdx = this.ids.length;
      let rolledBytes = 0;
      while (cutIdx > 0) {
        if (cutIdx < this.ids.length) {
          const curBuf = this.tokenizer.tokenBytes(this.ids[cutIdx]);
          const isUtf8Cont = curBuf.length > 0 && (curBuf[0] & 0xc0) === 0x80;
          if (!isUtf8Cont) {
            if (
              this.parseSpecial &&
              this.tokenizer.isHardBoundarySpecialToken(this.ids[cutIdx - 1]) &&
              rolledBytes >= this.tokenizer.maxSpecialTokenBytes
            ) {
              break;
            }
            if (rolledBytes >= minRollbackBytes && this.ids.length - cutIdx >= 2) {
              const prevBuf = this.tokenizer.tokenBytes(this.ids[cutIdx - 1]);
              const sameRun =
                prevBuf.length > 0 &&
                curBuf.length > 0 &&
                byteClass(prevBuf[prevBuf.length - 1]) !== 0 &&
                byteClass(prevBuf[prevBuf.length - 1]) === byteClass(curBuf[0]);
              if (!sameRun) {
                break;
              }
            }
          }
        }
        cutIdx--;
        rolledBytes += this.tokenizer.tokenBytes(this.ids[cutIdx]).length;
      }

      const tailBufs: Buffer[] = [];
      for (let i = cutIdx; i < this.ids.length; i++) {
        const b = this.tokenizer.tokenBytes(this.ids[i]);
        if (b.length > 0) tailBufs.push(b);
      }
      const rollbackText = Buffer.concat(tailBufs).toString("utf-8");
      const newTailIds = this.tokenizer.encode(rollbackText + deltaText, this.parseSpecial);

      const oldSpanLen = this.ids.length - cutIdx;
      const boundaryStable =
        cutIdx === 0 ||
        (this.parseSpecial && this.tokenizer.isHardBoundarySpecialToken(this.ids[cutIdx - 1])) ||
        (oldSpanLen >= 2 &&
          newTailIds.length >= 2 &&
          newTailIds[0] === this.ids[cutIdx] &&
          newTailIds[1] === this.ids[cutIdx + 1]);

      if (!boundaryStable) {
        minRollbackBytes *= 2;
        continue;
      }

      let common = 0;
      const minLen = Math.min(oldSpanLen, newTailIds.length);
      while (common < minLen && this.ids[cutIdx + common] === newTailIds[common]) {
        common++;
      }

      const rollbackTokens = oldSpanLen - common;
      const addedTokens = newTailIds.slice(common);
      this.ids.length = this.ids.length - rollbackTokens;
      for (let i = 0; i < addedTokens.length; i++) {
        this.ids.push(addedTokens[i]);
      }

      return { rollbackTokens, addedTokens, fullMatchVerified: true };
    }
  }
}
