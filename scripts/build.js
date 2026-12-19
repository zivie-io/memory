#!/usr/bin/env bun
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIST = path.join(ROOT, "dist");
const RUNTIME_DIR = path.join(DIST, "runtime");
const OUT_BIN = path.join(DIST, process.platform === "win32" ? "zm.exe" : "zm");

fs.rmSync(DIST, { recursive: true, force: true });
fs.mkdirSync(RUNTIME_DIR, { recursive: true });

console.log(`Building standalone zm binary (${process.platform}/${process.arch})...`);

// 1. Compile the zm CLI binary with ONNX Runtime kept external
execFileSync(
  "bun",
  [
    "build",
    path.join(ROOT, "bin", "zm.js"),
    "--compile",
    "--external",
    "onnxruntime-node",
    "--external",
    "node:sqlite",
    "--outfile",
    OUT_BIN
  ],
  { stdio: "inherit", cwd: ROOT }
);

// 2. Bundle onnxruntime-node + onnxruntime-common JS into a single dist/runtime/ort.cjs
//    and copy only the current platform's native N-API binding + shared library beside it.
const ortPkgDir = path.join(ROOT, "node_modules", "onnxruntime-node");
const nativeDir = path.join(ortPkgDir, "bin", "napi-v6", process.platform, process.arch);
if (!fs.existsSync(nativeDir)) {
  throw new Error(`Missing onnxruntime-node native binding for ${process.platform}/${process.arch} at ${nativeDir}`);
}

const nativeFiles = fs.readdirSync(nativeDir);
const hasMacSoname = nativeFiles.includes("libonnxruntime.1.dylib");
const hasLinuxSoname = nativeFiles.includes("libonnxruntime.so.1");
for (const f of nativeFiles) {
  if (hasMacSoname && /^libonnxruntime\.1\.\d+\.\d+\.dylib$/.test(f)) continue;
  if (hasLinuxSoname && /^libonnxruntime\.so\.1\.\d+\.\d+$/.test(f)) continue;
  fs.cpSync(path.join(nativeDir, f), path.join(RUNTIME_DIR, f), { recursive: true });
}

// Create a tiny wrapper entry that points onnxruntime-node's binding loader at ./onnxruntime_binding.node
const ortBundlePath = path.join(RUNTIME_DIR, "ort.cjs");
const ortEntry = path.join(ortPkgDir, "dist", "index.js");

const built = await Bun.build({
  entrypoints: [ortEntry],
  target: "node",
  format: "cjs",
  minify: false,
  plugins: [
    {
      name: "external-ort-binding",
      setup(build) {
        build.onResolve({ filter: /onnxruntime_binding\.node$/ }, () => ({
          path: "./onnxruntime_binding.node",
          external: true
        }));
      }
    }
  ]
});
if (!built.success) {
  for (const log of built.logs) console.error(log);
  throw new Error("Failed to bundle dist/runtime/ort.cjs");
}
let ortCode = await built.outputs[0].text();
// Replace dynamic require(`../bin/napi-v6/${process.platform}/${process.arch}/onnxruntime_binding.node`)
ortCode = ortCode.replace(
  /require\(`[^`]*onnxruntime_binding\.node`\)/g,
  'require("./onnxruntime_binding.node")'
);
fs.writeFileSync(ortBundlePath, ortCode);

const manifestSrc = path.join(ROOT, "models", "manifest.json");
if (fs.existsSync(manifestSrc)) {
  fs.mkdirSync(path.join(DIST, "models"), { recursive: true });
  fs.copyFileSync(manifestSrc, path.join(DIST, "models", "manifest.json"));
}

const binSize = (fs.statSync(OUT_BIN).size / (1024 * 1024)).toFixed(1);
console.log(`Built ${OUT_BIN} (${binSize} MiB) with self-contained ${process.platform}/${process.arch} ONNX Runtime in dist/runtime/.`);
console.log(`Symlink onto PATH with: ln -sf "${OUT_BIN}" /usr/local/bin/zm`);
