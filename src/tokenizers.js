import fs from "node:fs";

/**
 * Pure-JS BERT WordPiece tokenizer for `zivie-sense-1` (`zivie-sense-1.tokenizer.json`).
 * Zero external dependencies, exact HuggingFace token-ID parity.
 */
export class WordPieceTokenizer {
  constructor(tokenizerJsonPath) {
    const parsed = JSON.parse(fs.readFileSync(tokenizerJsonPath, "utf8"));
    const vm = parsed?.model?.vocab || {};
    this.vocab = new Map();
    for (const [k, v] of Object.entries(vm)) {
      this.vocab.set(k, Number(v));
    }
    this.clsId = this.vocab.get("[CLS]") ?? 101;
    this.sepId = this.vocab.get("[SEP]") ?? 102;
    this.padId = this.vocab.get("[PAD]") ?? 0;
    this.unkId = this.vocab.get("[UNK]") ?? 100;
  }

  _basicTokenize(text) {
    const norm = String(text || "")
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase();
    const out = [];
    let cur = "";
    for (let i = 0; i < norm.length; i++) {
      const ch = norm[i];
      const code = norm.charCodeAt(i);
      const isWs = /\s/.test(ch);
      const isPunct =
        (code >= 33 && code <= 47) ||
        (code >= 58 && code <= 64) ||
        (code >= 91 && code <= 96) ||
        (code >= 123 && code <= 126) ||
        /[\p{P}\p{S}]/u.test(ch);
      if (isWs) {
        if (cur) {
          out.push(cur);
          cur = "";
        }
      } else if (isPunct) {
        if (cur) {
          out.push(cur);
          cur = "";
        }
        out.push(ch);
      } else {
        cur += ch;
      }
    }
    if (cur) out.push(cur);
    return out;
  }

  _wordpiece(word) {
    if (word.length > 100) return [this.unkId];
    const ids = [];
    let start = 0;
    while (start < word.length) {
      let end = word.length;
      let found = -1;
      while (start < end) {
        const sub = start > 0 ? "##" + word.slice(start, end) : word.slice(start, end);
        const id = this.vocab.get(sub);
        if (id !== undefined) {
          found = id;
          break;
        }
        end--;
      }
      if (found === -1) return [this.unkId];
      ids.push(found);
      start = end;
    }
    return ids;
  }

  encodeSingle(text, maxLen = 160) {
    const ids = [this.clsId];
    for (const w of this._basicTokenize(text)) {
      for (const id of this._wordpiece(w)) {
        if (ids.length >= maxLen - 1) break;
        ids.push(id);
      }
      if (ids.length >= maxLen - 1) break;
    }
    ids.push(this.sepId);
    return ids;
  }

  encodeBatch(texts, maxLen = 160) {
    const seqs = texts.map((t) => this.encodeSingle(t, maxLen));
    const seqLen = Math.max(1, ...seqs.map((s) => s.length));
    const batchSize = seqs.length;
    const inputIds = new BigInt64Array(batchSize * seqLen);
    const attentionMask = new BigInt64Array(batchSize * seqLen);
    if (this.padId !== 0) inputIds.fill(BigInt(this.padId));
    for (let i = 0; i < batchSize; i++) {
      const s = seqs[i];
      const base = i * seqLen;
      for (let j = 0; j < s.length; j++) {
        inputIds[base + j] = BigInt(s[j]);
        attentionMask[base + j] = 1n;
      }
    }
    return { inputIds, attentionMask, batchSize, seqLen };
  }
}

/**
 * Pure-JS GPT-2 / ModernBERT Byte-Level BPE tokenizer for `zivie-rerank-1`.
 */
export class ByteLevelBPETokenizer {
  constructor(tokenizerJsonPath) {
    const parsed = JSON.parse(fs.readFileSync(tokenizerJsonPath, "utf8"));
    const model = parsed?.model || {};
    this.vocab = new Map();
    for (const [k, v] of Object.entries(model.vocab || {})) {
      this.vocab.set(k, Number(v));
    }
    for (const tok of parsed?.added_tokens || []) {
      if (tok && typeof tok.content === "string" && typeof tok.id === "number") {
        this.vocab.set(tok.content, tok.id);
      }
    }

    this.clsId = this.vocab.get("[CLS]") ?? this.vocab.get("<s>") ?? 50281;
    this.sepId = this.vocab.get("[SEP]") ?? this.vocab.get("</s>") ?? 50282;
    this.padId = this.vocab.get("[PAD]") ?? this.vocab.get("<pad>") ?? 50283;
    this.unkId = this.vocab.get("[UNK]") ?? 50280;

    this.mergeRank = new Map();
    const merges = model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      if (Array.isArray(m) && m.length === 2) {
        this.mergeRank.set(`${m[0]}\u0000${m[1]}`, i);
      } else if (typeof m === "string") {
        const sp = m.indexOf(" ");
        if (sp > 0) {
          this.mergeRank.set(`${m.slice(0, sp)}\u0000${m.slice(sp + 1)}`, i);
        }
      }
    }

    this.byteEncoder = ByteLevelBPETokenizer._buildByteEncoder();
    this.splitRegex = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    this.textEncoder = new TextEncoder();
    this._bpeCache = new Map();
  }

  static _buildByteEncoder() {
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = [...bs];
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    const map = new Array(256);
    for (let i = 0; i < bs.length; i++) {
      map[bs[i]] = String.fromCodePoint(cs[i]);
    }
    return map;
  }

  clearCache() {
    this._bpeCache.clear();
  }

  _bpe(token) {
    const cached = this._bpeCache.get(token);
    if (cached) return cached;
    const word = Array.from(token);
    if (word.length <= 1) return word;
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const r = this.mergeRank.get(`${word[i]}\u0000${word[i + 1]}`);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      word[bestIdx] = word[bestIdx] + word[bestIdx + 1];
      word.splice(bestIdx + 1, 1);
    }
    if (this._bpeCache.size < 16000) this._bpeCache.set(token, word);
    return word;
  }

  _encodeRaw(text, maxTokens) {
    const out = [];
    const matches = String(text || "").match(this.splitRegex) || [];
    for (const piece of matches) {
      if (out.length >= maxTokens) break;
      const bytes = this.textEncoder.encode(piece);
      let encoded = "";
      for (let i = 0; i < bytes.length; i++) encoded += this.byteEncoder[bytes[i]];
      for (const sub of this._bpe(encoded)) {
        if (out.length >= maxTokens) break;
        out.push(this.vocab.get(sub) ?? this.unkId);
      }
    }
    return out;
  }

  encodePairBatch(query, docs, maxLen = 512) {
    const qIds = this._encodeRaw(query, Math.min(192, Math.floor(maxLen / 3)));
    const docBudget = Math.max(32, maxLen - qIds.length - 3);
    const seqs = docs.map((d) => {
      const dIds = this._encodeRaw(d, docBudget);
      return [this.clsId, ...qIds, this.sepId, ...dIds, this.sepId];
    });
    const seqLen = Math.max(1, ...seqs.map((s) => s.length));
    const batchSize = seqs.length;
    const inputIds = new BigInt64Array(batchSize * seqLen);
    const attentionMask = new BigInt64Array(batchSize * seqLen);
    inputIds.fill(BigInt(this.padId));
    for (let i = 0; i < batchSize; i++) {
      const s = seqs[i];
      const base = i * seqLen;
      for (let j = 0; j < s.length; j++) {
        inputIds[base + j] = BigInt(s[j]);
        attentionMask[base + j] = 1n;
      }
    }
    return { inputIds, attentionMask, batchSize, seqLen };
  }
}

/**
 * Pure-JS SentencePiece Unigram Viterbi tokenizer for DeBERTa-v3 (`zivie-verify-1`).
 * Reads standard HuggingFace `tokenizer.json` with `model.type === "Unigram"`.
 */
export class UnigramTokenizer {
  constructor(tokenizerJsonPath) {
    const parsed = JSON.parse(fs.readFileSync(tokenizerJsonPath, "utf8"));
    const model = parsed?.model || {};
    const entries = Array.isArray(model.vocab) ? model.vocab : [];

    this.pieces = new Map();
    this.maxPieceLen = 1;
    let minScore = 0;

    for (let id = 0; id < entries.length; id++) {
      const entry = entries[id];
      if (!Array.isArray(entry) || entry.length < 2) continue;
      const piece = String(entry[0]);
      const score = Number(entry[1]);
      if (!this.pieces.has(piece)) {
        this.pieces.set(piece, { id, score });
      }
      if (piece.length > this.maxPieceLen) this.maxPieceLen = piece.length;
      if (Number.isFinite(score) && score < minScore) minScore = score;
    }

    const added = new Map();
    for (const tok of parsed?.added_tokens || []) {
      if (tok && typeof tok.content === "string" && typeof tok.id === "number") {
        added.set(tok.content, tok.id);
      }
    }

    const findSpecial = (names, fallback) => {
      for (const n of names) {
        if (added.has(n)) return added.get(n);
        if (this.pieces.has(n)) return this.pieces.get(n).id;
      }
      return fallback;
    };

    this.padId = findSpecial(["[PAD]", "<pad>"], 0);
    this.clsId = findSpecial(["[CLS]", "<s>"], 1);
    this.sepId = findSpecial(["[SEP]", "</s>"], 2);
    this.unkId = Number.isInteger(model.unk_id) ? model.unk_id : findSpecial(["[UNK]", "<unk>"], 3);
    this.unkScore = minScore - 10.0;
  }

  _normalize(text) {
    const collapsed = String(text || "")
      .replace(/\s+/g, " ")
      .trim();
    if (!collapsed) return "";
    return "\u2581" + collapsed.replace(/ /g, "\u2581");
  }

  _encodeRaw(text, maxTokens) {
    const norm = this._normalize(text);
    const n = norm.length;
    if (n === 0) return [];

    const bestScore = new Float64Array(n + 1);
    bestScore.fill(-Infinity);
    bestScore[0] = 0;
    const bestPrev = new Int32Array(n + 1);
    const bestId = new Int32Array(n + 1);

    for (let i = 0; i < n; i++) {
      if (bestScore[i] === -Infinity) continue;
      const maxEnd = Math.min(n, i + this.maxPieceLen);
      let matched = false;
      for (let end = i + 1; end <= maxEnd; end++) {
        const sub = norm.slice(i, end);
        const hit = this.pieces.get(sub);
        if (hit !== undefined) {
          matched = true;
          const sc = bestScore[i] + hit.score;
          if (sc > bestScore[end]) {
            bestScore[end] = sc;
            bestPrev[end] = i;
            bestId[end] = hit.id;
          }
        }
      }
      if (!matched) {
        const sc = bestScore[i] + this.unkScore;
        if (sc > bestScore[i + 1]) {
          bestScore[i + 1] = sc;
          bestPrev[i + 1] = i;
          bestId[i + 1] = this.unkId;
        }
      }
    }

    const ids = [];
    let pos = n;
    while (pos > 0) {
      ids.push(bestId[pos]);
      pos = bestPrev[pos];
    }
    ids.reverse();
    return ids.length > maxTokens ? ids.slice(0, maxTokens) : ids;
  }

  encodePairBatch(premiseList, hypothesis, maxLen = 512) {
    const hIds = this._encodeRaw(hypothesis, Math.min(160, Math.floor(maxLen / 3)));
    const premBudget = Math.max(32, maxLen - hIds.length - 3);
    const seqs = premiseList.map((p) => {
      const pIds = this._encodeRaw(p, premBudget);
      return [this.clsId, ...pIds, this.sepId, ...hIds, this.sepId];
    });
    const seqLen = Math.max(1, ...seqs.map((s) => s.length));
    const batchSize = seqs.length;
    const inputIds = new BigInt64Array(batchSize * seqLen);
    const attentionMask = new BigInt64Array(batchSize * seqLen);
    if (this.padId !== 0) inputIds.fill(BigInt(this.padId));
    for (let i = 0; i < batchSize; i++) {
      const s = seqs[i];
      const base = i * seqLen;
      for (let j = 0; j < s.length; j++) {
        inputIds[base + j] = BigInt(s[j]);
        attentionMask[base + j] = 1n;
      }
    }
    return { inputIds, attentionMask, batchSize, seqLen };
  }
}
