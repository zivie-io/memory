import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";

const MODULE_DIR = path.dirname(fileURLToPath(import.meta.url));

/**
 * Clean public model filenames mapped to legacy exploration filenames so both
 * published bundles and existing local exploration checkouts resolve cleanly.
 */
export const MODEL_FILES = {
  senseModel: ["zivie-sense-1.onnx", "zivie_brain_unified_int8.onnx"],
  senseTokenizer: ["zivie-sense-1.tokenizer.json", "bge_tokenizer.json"],
  episodeModel: ["zivie-episode-1.onnx", "zivie_episode1_int8.onnx"],
  lookupModel: ["zivie-lookup-1.onnx", "zivie_lookup1_int8.onnx"],
  tasteStepModel: ["zivie-taste-1-step.onnx", "zivie_taste4_step_int8.onnx"],
  tasteScorerModel: ["zivie-taste-1-scorer.onnx", "zivie_taste4_scorer_int8.onnx"],
  expandStepModel: ["zivie-expand-1-step.onnx", "vibe_proto_step.onnx"],
  expandModel: ["zivie-expand-1.onnx", "vibe_proto_expander.onnx"],
  feelManifest: ["zivie-feel-1.json", "titans_meta_vibe_v2.json"],
  feelWeights: ["zivie-feel-1.bin", "titans_meta_vibe_v2.bin"],
  rerankModel: ["zivie-rerank-1.onnx", "zivie_rerank1_149m_wo_dq_int8.onnx"],
  rerankTokenizer: ["zivie-rerank-1.tokenizer.json", "rerank_149m_tokenizer.json"],
  verifyModel: ["zivie-verify-1.onnx", "deberta_v3_xsmall_nli_70m_int8.onnx"],
  verifyTokenizer: ["zivie-verify-1.tokenizer.json"]
};

const FILE_TO_MODEL_KEY = new Map();
for (const [key, names] of Object.entries(MODEL_FILES)) {
  FILE_TO_MODEL_KEY.set(names[0], key);
}

function isRegularFile(filePath) {
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

export function normalizeModelsDirs(modelsDir) {
  if (modelsDir === undefined || modelsDir === null) return [];
  const rawList = Array.isArray(modelsDir) ? modelsDir : [modelsDir];
  const seen = new Set();
  const dirs = [];
  for (const item of rawList) {
    if (typeof item !== "string") {
      throw new TypeError("modelsDir must be a string or an array of directory path strings.");
    }
    if (item.trim() === "") continue;
    const resolved = path.resolve(item);
    if (!seen.has(resolved)) {
      seen.add(resolved);
      dirs.push(resolved);
    }
  }
  return dirs;
}

function resolveKeyInDir(dir, key) {
  const names = MODEL_FILES[key];
  if (!names) return null;
  for (const name of names) {
    const candidate = path.join(dir, name);
    if (isRegularFile(candidate)) return candidate;
  }
  return null;
}

export function resolveModelFile(modelsDir, key) {
  const names = MODEL_FILES[key];
  if (!names) return null;
  const dirs = normalizeModelsDirs(modelsDir);
  for (const dir of dirs) {
    const hit = resolveKeyInDir(dir, key);
    if (hit) return hit;
  }
  return null;
}

/**
 * Resolve a paired model + companion asset (e.g. model ONNX + tokenizer JSON,
 * or feel manifest + binary weights). Prefers the first directory containing
 * BOTH files so assets from different releases are never mixed across layers,
 * falling back to independent resolution only when no single directory holds both.
 */
export function resolveModelPair(modelsDir, keyA, keyB) {
  const dirs = normalizeModelsDirs(modelsDir);
  for (const dir of dirs) {
    const a = resolveKeyInDir(dir, keyA);
    const b = resolveKeyInDir(dir, keyB);
    if (a && b) return [a, b];
  }
  return [resolveModelFile(dirs, keyA), resolveModelFile(dirs, keyB)];
}

function realExecDir() {
  try {
    return path.dirname(fs.realpathSync(process.execPath));
  } catch {
    return path.dirname(process.execPath);
  }
}

export function getDefaultManifestPath() {
  const execDir = realExecDir();
  const candidates = [
    path.resolve(MODULE_DIR, "..", "models", "manifest.json"),
    path.resolve(execDir, "..", "models", "manifest.json"),
    path.resolve(execDir, "models", "manifest.json"),
    path.resolve(process.cwd(), "models", "manifest.json")
  ];
  for (const p of candidates) {
    if (isRegularFile(p)) return p;
  }
  return candidates[0];
}

export function loadModelManifest(manifestPath = getDefaultManifestPath()) {
  if (!isRegularFile(manifestPath)) return null;
  return JSON.parse(fs.readFileSync(manifestPath, "utf8"));
}

export function resolveModelsDir(explicitDir, repoRoot) {
  if (Array.isArray(explicitDir)) {
    const dirs = normalizeModelsDirs(explicitDir);
    if (dirs.length === 0) {
      throw new Error("Configured modelsDir array is empty.");
    }
    if (resolveModelFile(dirs, "senseModel")) {
      return dirs;
    }
    throw new Error(`Configured modelsDir does not contain zivie-sense-1.onnx: ${dirs.join(", ")}`);
  }

  if (
    explicitDir !== undefined &&
    explicitDir !== null &&
    (typeof explicitDir !== "string" || explicitDir.trim() !== "")
  ) {
    if (typeof explicitDir !== "string") {
      throw new TypeError("modelsDir must be a string or an array of directory path strings.");
    }
    const resolved = path.resolve(explicitDir);
    if (resolveModelFile(resolved, "senseModel")) {
      return resolved;
    }
    throw new Error(`Configured modelsDir does not contain zivie-sense-1.onnx: ${resolved}`);
  }

  const execDir = realExecDir();
  const candidates = [
    process.env.ZM_MODELS_DIR ? path.resolve(process.env.ZM_MODELS_DIR) : null,
    repoRoot ? path.join(repoRoot, ".zm", "models") : null,
    path.join(os.homedir(), ".zm", "models"),
    path.resolve(MODULE_DIR, "..", "models"),
    path.resolve(execDir, "models"),
    path.resolve(execDir, "..", "models"),
    path.resolve(process.cwd(), "models")
  ].filter(Boolean);

  for (const dir of candidates) {
    if (resolveModelFile(dir, "senseModel")) {
      return dir;
    }
  }
  throw new Error(
    `Could not locate zivie-mem-1 ONNX models. Run "zm models pull", set ZM_MODELS_DIR, or pass --models-dir (checked: ${candidates.join(", ")})`
  );
}

export function sha256File(filePath) {
  const h = crypto.createHash("sha256");
  const fd = fs.openSync(filePath, "r");
  try {
    const chunk = Buffer.allocUnsafe(1024 * 1024);
    while (true) {
      const n = fs.readSync(fd, chunk, 0, chunk.length, null);
      if (n <= 0) break;
      h.update(chunk.subarray(0, n));
    }
  } finally {
    fs.closeSync(fd);
  }
  return h.digest("hex");
}

export async function sha256FileAsync(filePath) {
  return new Promise((resolve, reject) => {
    const h = crypto.createHash("sha256");
    const stream = fs.createReadStream(filePath, { highWaterMark: 1024 * 1024 });
    stream.on("data", (chunk) => h.update(chunk));
    stream.on("error", reject);
    stream.on("end", () => resolve(h.digest("hex")));
  });
}

function resolveManifestEntryPath(dirs, entry, pairedResolved) {
  const key = FILE_TO_MODEL_KEY.get(entry.file);
  if (key && pairedResolved.has(key)) {
    return pairedResolved.get(key);
  }
  if (key) {
    return resolveModelFile(dirs, key);
  }
  for (const dir of dirs) {
    const candidate = path.join(dir, entry.file);
    if (isRegularFile(candidate)) return candidate;
  }
  return null;
}

function computePairedMap(dirs) {
  const map = new Map();
  const pairs = [
    ["senseModel", "senseTokenizer"],
    ["feelManifest", "feelWeights"],
    ["rerankModel", "rerankTokenizer"],
    ["verifyModel", "verifyTokenizer"]
  ];
  for (const [a, b] of pairs) {
    const [pA, pB] = resolveModelPair(dirs, a, b);
    map.set(a, pA);
    map.set(b, pB);
  }
  return map;
}

function parseVerifyOptions(manifestPathOrOpts) {
  if (typeof manifestPathOrOpts === "string") {
    return { manifestPath: manifestPathOrOpts, tiers: ["core"] };
  }
  if (manifestPathOrOpts && typeof manifestPathOrOpts === "object") {
    const manifestPath = manifestPathOrOpts.manifestPath || getDefaultManifestPath();
    const rawTiers = manifestPathOrOpts.tiers;
    let tiers = ["core"];
    if (Array.isArray(rawTiers) && rawTiers.length > 0) {
      tiers = rawTiers.includes("all") ? ["core", "rerank", "verify"] : [...new Set(rawTiers.map(String))];
    } else if (typeof rawTiers === "string" && rawTiers.trim() !== "") {
      tiers = rawTiers === "all" ? ["core", "rerank", "verify"] : [rawTiers.trim()];
    }
    return { manifestPath, tiers };
  }
  return { manifestPath: getDefaultManifestPath(), tiers: ["core"] };
}

function evaluateTierResults(manifestFound, results, requestedTiers) {
  const tierStatus = (tierName) => {
    const items = results.filter((r) => r.tier === tierName);
    return Boolean(manifestFound) && items.length > 0 && items.every((r) => r.status === "ok");
  };
  const tiers = {
    core: tierStatus("core"),
    rerank: tierStatus("rerank"),
    verify: tierStatus("verify")
  };
  const ok =
    Boolean(manifestFound) &&
    requestedTiers.length > 0 &&
    requestedTiers.every((t) => {
      const items = results.filter((r) => r.tier === t);
      return items.length > 0 && items.every((r) => r.status === "ok");
    });
  return { ok, tiers };
}

export function inspectModels(modelsDir, manifestPath = getDefaultManifestPath()) {
  const dirs = normalizeModelsDirs(modelsDir);
  const primaryDir = dirs[0] || "";
  const manifest = loadModelManifest(manifestPath);
  if (!manifest) {
    return { modelsDir: primaryDir, modelsDirs: dirs, manifestFound: false, files: [] };
  }
  const pairedResolved = computePairedMap(dirs);
  const files = manifest.files.map((entry) => {
    const resolvedPath = resolveManifestEntryPath(dirs, entry, pairedResolved);
    const present = Boolean(resolvedPath);
    const actualBytes = present ? fs.statSync(resolvedPath).size : 0;
    return {
      file: entry.file,
      model: entry.model,
      tier: entry.tier,
      role: entry.role,
      present,
      resolvedPath,
      expectedBytes: entry.bytes,
      actualBytes,
      expectedSha256: entry.sha256,
      optionalUrl: entry.optionalUrl || null
    };
  });
  return {
    modelsDir: primaryDir,
    modelsDirs: dirs,
    manifestFound: true,
    release: manifest.release,
    defaultBaseUrl: manifest.defaultBaseUrl,
    files
  };
}

export function verifyModels(modelsDir, manifestPathOrOpts = getDefaultManifestPath()) {
  const { manifestPath, tiers: requestedTiers } = parseVerifyOptions(manifestPathOrOpts);
  const info = inspectModels(modelsDir, manifestPath);
  const results = info.files.map((item) => {
    if (!item.present || !item.resolvedPath) {
      return { ...item, status: "missing", actualSha256: null };
    }
    const actualSha256 = sha256File(item.resolvedPath);
    if (item.expectedSha256 && actualSha256 !== item.expectedSha256) {
      return { ...item, status: "mismatch", actualSha256 };
    }
    return { ...item, status: "ok", actualSha256 };
  });
  const { ok, tiers } = evaluateTierResults(info.manifestFound, results, requestedTiers);
  return { ...info, ok, tiers, files: results };
}

export async function verifyModelsAsync(modelsDir, manifestPathOrOpts = getDefaultManifestPath()) {
  const { manifestPath, tiers: requestedTiers } = parseVerifyOptions(manifestPathOrOpts);
  const info = inspectModels(modelsDir, manifestPath);
  const results = [];
  for (const item of info.files) {
    if (!item.present || !item.resolvedPath) {
      results.push({ ...item, status: "missing", actualSha256: null });
      continue;
    }
    const actualSha256 = await sha256FileAsync(item.resolvedPath);
    if (item.expectedSha256 && actualSha256 !== item.expectedSha256) {
      results.push({ ...item, status: "mismatch", actualSha256 });
    } else {
      results.push({ ...item, status: "ok", actualSha256 });
    }
  }
  const { ok, tiers } = evaluateTierResults(info.manifestFound, results, requestedTiers);
  return { ...info, ok, tiers, files: results };
}

async function streamResponseToTempAndHash(res, tmpPath, { onChunk, signal } = {}) {
  const hash = crypto.createHash("sha256");
  let bytesDownloaded = 0;

  if (!res.body) {
    const ab = await res.arrayBuffer();
    const buf = Buffer.from(ab);
    hash.update(buf);
    fs.writeFileSync(tmpPath, buf);
    bytesDownloaded = buf.byteLength;
    onChunk?.(bytesDownloaded);
    return { sha256: hash.digest("hex"), bytes: bytesDownloaded };
  }

  const out = fs.createWriteStream(tmpPath);
  const readable = Readable.fromWeb(res.body);
  try {
    for await (const rawChunk of readable) {
      if (signal?.aborted) {
        throw new Error("Model download aborted.");
      }
      const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk);
      hash.update(chunk);
      bytesDownloaded += chunk.byteLength;
      if (!out.write(chunk)) {
        await new Promise((resolve, reject) => {
          out.once("drain", resolve);
          out.once("error", reject);
        });
      }
      onChunk?.(bytesDownloaded);
    }
    await new Promise((resolve, reject) => {
      out.once("finish", resolve);
      out.once("error", reject);
      out.end();
    });
    return { sha256: hash.digest("hex"), bytes: bytesDownloaded };
  } catch (err) {
    out.destroy();
    throw err;
  }
}

export async function pullModels({
  targetDir = path.join(os.homedir(), ".zm", "models"),
  tiers = ["core"],
  baseUrl,
  fromDir,
  manifestPath = getDefaultManifestPath(),
  signal,
  onProgress
} = {}) {
  const manifest = loadModelManifest(manifestPath);
  if (!manifest) {
    throw new Error(`Model manifest not found at ${manifestPath}`);
  }
  const resolvedTarget = path.resolve(targetDir);
  fs.mkdirSync(resolvedTarget, { recursive: true });
  const tierSet = new Set(tiers.includes("all") ? ["core", "rerank", "verify"] : tiers);
  const resolvedBase = (baseUrl || process.env.ZM_MODELS_BASE_URL || manifest.defaultBaseUrl || "").replace(/\/+$/, "");

  const selected = manifest.files.filter((f) => tierSet.has(f.tier));
  const summary = [];

  for (const entry of selected) {
    if (signal?.aborted) {
      throw new Error("Model pull aborted.");
    }
    const dest = path.join(resolvedTarget, entry.file);
    if (isRegularFile(dest) && entry.sha256 && (await sha256FileAsync(dest)) === entry.sha256) {
      summary.push({ file: entry.file, action: "cached", bytes: fs.statSync(dest).size });
      continue;
    }

    const tmp = `${dest}.tmp-${process.pid}-${Date.now()}`;
    if (fromDir) {
      const src = path.join(path.resolve(fromDir), entry.file);
      if (!isRegularFile(src)) {
        throw new Error(`Source file not found in --from ${fromDir}: ${entry.file}`);
      }
      try {
        fs.copyFileSync(src, tmp);
        const got = await sha256FileAsync(tmp);
        if (entry.sha256 && got !== entry.sha256) {
          throw new Error(`SHA-256 mismatch for ${entry.file}: expected ${entry.sha256}, got ${got}`);
        }
        fs.renameSync(tmp, dest);
      } catch (err) {
        try {
          if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
        } catch {
          // Ignore cleanup errors.
        }
        throw err;
      }
      summary.push({ file: entry.file, action: "copied", bytes: fs.statSync(dest).size });
      onProgress?.({ file: entry.file, action: "copied" });
      continue;
    }

    const url = entry.optionalUrl || `${resolvedBase}/${entry.file}`;
    onProgress?.({ file: entry.file, action: "downloading", url, bytesDownloaded: 0, totalBytes: entry.bytes || null });
    const res = await fetch(url, { redirect: "follow", signal });
    if (!res.ok) {
      throw new Error(`Failed to download ${entry.file} from ${url} (HTTP ${res.status})`);
    }
    const contentLenHeader = Number(res.headers.get("content-length") || 0);
    const totalBytes = contentLenHeader > 0 ? contentLenHeader : entry.bytes || null;
    try {
      let lastReport = 0;
      const { sha256: got, bytes } = await streamResponseToTempAndHash(res, tmp, {
        signal,
        onChunk: (bytesDownloaded) => {
          const now = Date.now();
          if (onProgress && (now - lastReport >= 250 || (totalBytes && bytesDownloaded >= totalBytes))) {
            lastReport = now;
            onProgress({ file: entry.file, action: "progress", url, bytesDownloaded, totalBytes });
          }
        }
      });
      if (entry.sha256 && got !== entry.sha256) {
        throw new Error(`SHA-256 mismatch for ${entry.file}: expected ${entry.sha256}, got ${got}`);
      }
      fs.renameSync(tmp, dest);
      summary.push({ file: entry.file, action: "downloaded", bytes });
    } catch (err) {
      try {
        if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
      } catch {
        // Ignore cleanup errors.
      }
      throw err;
    }
  }

  return { targetDir: resolvedTarget, files: summary };
}
