#!/usr/bin/env bun
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BUNDLES_DIR = path.join(ROOT, "benchmarks", "bundles");
const OUT_DIR = path.join(ROOT, "release-artifacts", "benchmarks");
const MANIFEST_PATH = path.join(BUNDLES_DIR, "manifest.json");

if (!fs.existsSync(MANIFEST_PATH)) {
  throw new Error(`Benchmark bundle manifest not found at ${MANIFEST_PATH}`);
}

const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8"));
fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

function sha256File(p) {
  const h = crypto.createHash("sha256");
  h.update(fs.readFileSync(p));
  return h.digest("hex");
}

const checksumLines = [];
let copied = 0;

for (const entry of manifest.bundles || []) {
  const src = path.join(BUNDLES_DIR, entry.file);
  if (!fs.existsSync(src)) {
    console.log(`Skipping absent bundle: ${entry.file}`);
    continue;
  }
  const dst = path.join(OUT_DIR, entry.file);
  fs.copyFileSync(src, dst);
  const hash = sha256File(dst);
  const bytes = fs.statSync(dst).size;
  entry.bytes = bytes;
  entry.mb = Number((bytes / (1024 * 1024)).toFixed(2));
  entry.sha256 = hash;
  checksumLines.push(`${hash}  ${entry.file}`);
  copied++;
}

fs.writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2) + "\n");
fs.copyFileSync(MANIFEST_PATH, path.join(OUT_DIR, "manifest.json"));
fs.writeFileSync(path.join(BUNDLES_DIR, "SHA256SUMS.txt"), checksumLines.join("\n") + "\n");
fs.writeFileSync(path.join(OUT_DIR, "SHA256SUMS.txt"), checksumLines.join("\n") + "\n");

console.log(`Packaged ${copied} benchmark bundles into ${OUT_DIR}`);
console.log(
  'Upload with: gh release create benchmarks-v1 release-artifacts/benchmarks/* --title "zivie-mem-1 benchmark bundles v1"'
);
