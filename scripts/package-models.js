#!/usr/bin/env bun
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadModelManifest, sha256File } from "../src/models.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const MODELS_DIR = path.join(ROOT, "models");
const OUT_DIR = path.join(ROOT, "release-artifacts");
const MANIFEST_PATH = path.join(MODELS_DIR, "manifest.json");

const manifest = loadModelManifest(MANIFEST_PATH);
if (!manifest) throw new Error(`Manifest not found at ${MANIFEST_PATH}`);

fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

const checksumLines = [];
let copied = 0;

for (const entry of manifest.files) {
  const src = path.join(MODELS_DIR, entry.file);
  if (!fs.existsSync(src)) {
    console.log(`Skipping absent optional file: ${entry.file}`);
    continue;
  }
  const dst = path.join(OUT_DIR, entry.file);
  fs.copyFileSync(src, dst);
  const hash = sha256File(dst);
  const size = fs.statSync(dst).size;
  entry.bytes = size;
  entry.sha256 = hash;
  checksumLines.push(`${hash}  ${entry.file}`);
  copied++;
}

fs.writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2) + "\n");
fs.copyFileSync(MANIFEST_PATH, path.join(OUT_DIR, "manifest.json"));
fs.writeFileSync(path.join(OUT_DIR, "SHA256SUMS.txt"), checksumLines.join("\n") + "\n");

console.log(`Packaged ${copied} model files into ${OUT_DIR}`);
console.log("Upload with: gh release create models-v1 release-artifacts/* --title \"zivie-mem-1 models v1\"");
