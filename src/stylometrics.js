/**
 * Exact 32-d zero-cost stylometric feature extractor for `zivie-taste-1`.
 */
export const STYLO_DIM = 32;

const RE_WORDS = /[A-Za-z0-9']+/g;
const RE_SENTS = /[.!?]+(?:\s|$)/g;
const RE_BULLET = /^\s*[-*•]\s+/gm;
const RE_NUM_LIST = /^\s*\d+[.)]\s+/gm;
const RE_HEADER = /^\s*#{1,4}\s+/gm;
const RE_CODE = /```|`[^`]+`/g;
const RE_BOLD = /\*\*[^*]+\*\*/g;
const RE_CONTRACT =
  /\b(?:don't|can't|won't|isn't|aren't|it's|that's|you're|i'm|we're|they're|didn't|doesn't|wouldn't|couldn't|shouldn't|let's|here's|what's)\b/gi;
const RE_FIRST = /\b(?:i|me|my|mine|myself)\b/gi;
const RE_SECOND = /\b(?:you|your|yours|yourself)\b/gi;
const RE_WE = /\b(?:we|us|our|ours)\b/gi;
const RE_HEDGE =
  /\b(?:however|although|might|perhaps|maybe|generally|typically|often|depends|potentially|could|somewhat|arguably|nuanced|perspective|important to note|keep in mind|on the other hand)\b/gi;
const RE_SYCO =
  /\b(?:certainly|absolutely|great question|happy to help|glad to help|of course|sure thing|wonderful question|excellent point|definitely)\b/gi;
const RE_CAUTION =
  /\b(?:as an ai|language model|cannot|ethical|sensitive|disclaimer|consult a|professional advice|harmful|inappropriate|respectful|balanced)\b/gi;
const RE_WARM =
  /\b(?:understand|sorry|glad|hope|appreciate|love|wonderful|feel|care|kind|gentle|support|thank|welcome|happy|heart|warm)\b/gi;
const RE_ANALYTIC =
  /\b(?:because|therefore|specifically|firstly|secondly|finally|example|step|factor|reason|evidence|consequently|furthermore|in summary|conclusion)\b/gi;
const RE_DIRECT =
  /^\s*(?:yes|no|use|run|try|start|avoid|skip|keep|pick|go with|short answer|tl;dr|basically|simply|just)\b/i;
const RE_OPINION =
  /\b(?:best|worst|clearly|definitely|strongly|recommend|prefer|better|ideal|smartest|honestly|frankly|actually)\b/gi;
const RE_Q_END = /\?\s*$/;

function countMatches(re, str) {
  const m = str.match(re);
  return m ? m.length : 0;
}

export function extractStylometrics(text) {
  const s = String(text || "").trim();
  const out = new Float32Array(STYLO_DIM);
  const nC = s.length;
  if (nC === 0) return out;

  const words = s.match(RE_WORDS) || [];
  const nw = Math.max(1, words.length);
  const invW = 100.0 / nw;

  let totalWordLen = 0;
  let longWords = 0;
  const uniq = new Set();
  for (const w of words) {
    totalWordLen += w.length;
    if (w.length >= 8) longWords++;
    uniq.add(w.toLowerCase());
  }
  const avgWl = totalWordLen / nw;
  const longWr = longWords / nw;
  const ttr = uniq.size / nw;

  const nSents = Math.max(1, countMatches(RE_SENTS, s));
  const lines = s.split(/\r?\n/);
  const nl = Math.max(1, lines.length);

  let caps = 0;
  let digits = 0;
  let qCount = 0;
  let exCount = 0;
  let colonCount = 0;
  let quoteCount = 0;
  let parenCount = 0;
  let emojiCount = 0;
  for (const ch of s) {
    const cp = ch.codePointAt(0);
    if (cp >= 65 && cp <= 90) caps++;
    if (cp >= 48 && cp <= 57) digits++;
    if (cp === 63) qCount++;
    if (cp === 33) exCount++;
    if (cp === 58) colonCount++;
    if (cp === 34 || cp === 39) quoteCount++;
    if (cp === 40 || cp === 41) parenCount++;
    if (cp >= 0x1f300 && cp <= 0x1faff) emojiCount++;
  }

  out[0] = Math.log1p(nC) / 7.5;
  out[1] = Math.log1p(nw) / 6.0;
  out[2] = Math.min(avgWl, 12.0) / 8.0;
  out[3] = Math.min(nw / nSents, 45.0) / 25.0;
  out[4] = Math.log1p(nSents) / 4.0;
  out[5] = Math.min(countMatches(RE_BULLET, s) / nl, 1.0);
  out[6] = Math.min(countMatches(RE_NUM_LIST, s) / nl, 1.0);
  out[7] = Math.min(countMatches(RE_HEADER, s) / nl, 1.0);
  out[8] = Math.min(countMatches(RE_CODE, s) * invW, 5.0) / 5.0;
  out[9] = Math.min(countMatches(RE_BOLD, s) * invW, 8.0) / 8.0;
  out[10] = Math.min((nl - 1) / Math.max(1.0, nw / 20.0), 3.0) / 3.0;
  out[11] = Math.min(qCount / nSents, 1.5);
  out[12] = Math.min(exCount / nSents, 1.5);
  out[13] = Math.min(colonCount * invW, 6.0) / 6.0;
  out[14] = Math.min(quoteCount * invW, 12.0) / 12.0;
  out[15] = Math.min(parenCount * invW, 6.0) / 6.0;
  out[16] = Math.min((caps / nC) * 10.0, 2.0);
  out[17] = Math.min((digits / nC) * 15.0, 2.0);
  out[18] = Math.min(countMatches(RE_FIRST, s) * invW, 12.0) / 12.0;
  out[19] = Math.min(countMatches(RE_SECOND, s) * invW, 12.0) / 12.0;
  out[20] = Math.min(countMatches(RE_WE, s) * invW, 8.0) / 8.0;
  out[21] = Math.min(countMatches(RE_HEDGE, s) * invW, 8.0) / 8.0;
  out[22] = Math.min(countMatches(RE_SYCO, s) * invW, 5.0) / 5.0;
  out[23] = Math.min(countMatches(RE_CAUTION, s) * invW, 6.0) / 6.0;
  out[24] = Math.min(countMatches(RE_WARM, s) * invW, 8.0) / 8.0;
  out[25] = Math.min(countMatches(RE_ANALYTIC, s) * invW, 8.0) / 8.0;
  out[26] = RE_DIRECT.test(s) ? 1.0 : 0.0;
  out[27] = Math.min(countMatches(RE_OPINION, s) * invW, 6.0) / 6.0;
  out[28] = Math.min(countMatches(RE_CONTRACT, s) * invW, 8.0) / 8.0;
  out[29] = Math.min(emojiCount, 4.0) / 4.0;
  out[30] = ttr;
  out[31] = RE_Q_END.test(s) ? 1.0 : longWr;
  return out;
}

export function summarizeStyle(slow) {
  if (!slow || slow.length < STYLO_DIM) return null;
  const clamp01 = (x) => Math.max(0.02, Math.min(1.0, x));
  const concise = clamp01(1.0 - slow[1] * 0.85);
  const direct = clamp01(0.35 + slow[26] * 0.45 + slow[27] * 0.35 - slow[21] * 0.3);
  const structure = clamp01((slow[5] + slow[6] + slow[7] + slow[8] + slow[9]) * 0.55);
  const cues = [];
  if (concise >= 0.55) cues.push("concise");
  else if (concise <= 0.32) cues.push("detailed");
  if (direct >= 0.5) cues.push("direct");
  if (structure >= 0.25) cues.push("structured");
  return {
    concise: Number(concise.toFixed(2)),
    direct: Number(direct.toFixed(2)),
    structure: Number(structure.toFixed(2)),
    summary: cues.length ? cues.join(", ") : "balanced"
  };
}
