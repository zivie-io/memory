import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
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

export function resolveModelFile(modelsDir, key) {
  const names = MODEL_FILES[key];
  if (!names) return null;
  for (const name of names) {
    const candidate = path.join(modelsDir, name);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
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
    if (fs.existsSync(p)) return p;
  }
  return candidates[0];
}

export function loadModelManifest(manifestPath = getDefaultManifestPath()) {
  if (!fs.existsSync(manifestPath)) return null;
  return JSON.parse(fs.readFileSync(manifestPath, "utf8"));
}

export function resolveModelsDir(explicitDir, repoRoot) {
  if (explicitDir !== undefined && explicitDir !== null && String(explicitDir).trim() !== "") {
    const resolved = path.resolve(String(explicitDir));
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
  h.update(fs.readFileSync(filePath));
  return h.digest("hex");
}

export function inspectModels(modelsDir, manifestPath = getDefaultManifestPath()) {
  const manifest = loadModelManifest(manifestPath);
  if (!manifest) {
    return { modelsDir, manifestFound: false, files: [] };
  }
  const files = manifest.files.map((entry) => {
    const fullPath = path.join(modelsDir, entry.file);
    const present = fs.existsSync(fullPath);
    const actualBytes = present ? fs.statSync(fullPath).size : 0;
    return {
      file: entry.file,
      model: entry.model,
      tier: entry.tier,
      role: entry.role,
      present,
      expectedBytes: entry.bytes,
      actualBytes,
      expectedSha256: entry.sha256,
      optionalUrl: entry.optionalUrl || null
    };
  });
  return { modelsDir, manifestFound: true, release: manifest.release, defaultBaseUrl: manifest.defaultBaseUrl, files };
}

export function verifyModels(modelsDir, manifestPath = getDefaultManifestPath()) {
  const info = inspectModels(modelsDir, manifestPath);
  const results = info.files.map((item) => {
    if (!item.present) {
      return { ...item, status: "missing", actualSha256: null };
    }
    const actualSha256 = sha256File(path.join(modelsDir, item.file));
    if (item.expectedSha256 && actualSha256 !== item.expectedSha256) {
      return { ...item, status: "mismatch", actualSha256 };
    }
    return { ...item, status: "ok", actualSha256 };
  });
  const core = results.filter((r) => r.tier === "core");
  const ok = Boolean(info.manifestFound) && core.length > 0 && core.every((r) => r.status === "ok");
  return { ...info, ok, files: results };
}

export async function pullModels({
  targetDir = path.join(os.homedir(), ".zm", "models"),
  tiers = ["core"],
  baseUrl,
  fromDir,
  manifestPath = getDefaultManifestPath(),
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
    const dest = path.join(resolvedTarget, entry.file);
    if (fs.existsSync(dest) && entry.sha256 && sha256File(dest) === entry.sha256) {
      summary.push({ file: entry.file, action: "cached", bytes: fs.statSync(dest).size });
      continue;
    }

    if (fromDir) {
      const src = path.join(path.resolve(fromDir), entry.file);
      if (!fs.existsSync(src)) {
        throw new Error(`Source file not found in --from ${fromDir}: ${entry.file}`);
      }
      fs.copyFileSync(src, dest);
      const got = sha256File(dest);
      if (entry.sha256 && got !== entry.sha256) {
        fs.unlinkSync(dest);
        throw new Error(`SHA-256 mismatch for ${entry.file}: expected ${entry.sha256}, got ${got}`);
      }
      summary.push({ file: entry.file, action: "copied", bytes: fs.statSync(dest).size });
      onProgress?.({ file: entry.file, action: "copied" });
      continue;
    }

    const url = entry.optionalUrl || `${resolvedBase}/${entry.file}`;
    onProgress?.({ file: entry.file, action: "downloading", url });
    const res = await fetch(url, { redirect: "follow" });
    if (!res.ok) {
      throw new Error(`Failed to download ${entry.file} from ${url} (HTTP ${res.status})`);
    }
    const ab = await res.arrayBuffer();
    const tmp = `${dest}.tmp-${process.pid}`;
    fs.writeFileSync(tmp, Buffer.from(ab));
    const got = sha256File(tmp);
    if (entry.sha256 && got !== entry.sha256) {
      fs.unlinkSync(tmp);
      throw new Error(`SHA-256 mismatch for ${entry.file}: expected ${entry.sha256}, got ${got}`);
    }
    fs.renameSync(tmp, dest);
    summary.push({ file: entry.file, action: "downloaded", bytes: fs.statSync(dest).size });
  }

  return { targetDir: resolvedTarget, files: summary };
}
