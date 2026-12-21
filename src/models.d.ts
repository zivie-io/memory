export const MODEL_FILES: Record<string, string[]>;
export function resolveModelFile(modelsDir: string, key: string): string | null;
export function resolveModelsDir(explicitDir?: string, repoRoot?: string): string;
export function getDefaultManifestPath(): string;
export function loadModelManifest(manifestPath?: string): Record<string, unknown> | null;
export function sha256File(filePath: string): string;
export function inspectModels(
  modelsDir: string,
  manifestPath?: string
): {
  modelsDir: string;
  manifestFound: boolean;
  release?: string;
  defaultBaseUrl?: string;
  files: Array<Record<string, unknown>>;
};
export function verifyModels(
  modelsDir: string,
  manifestPath?: string
): {
  modelsDir: string;
  manifestFound: boolean;
  ok: boolean;
  release?: string;
  defaultBaseUrl?: string;
  files: Array<Record<string, unknown>>;
};
export function pullModels(opts?: {
  targetDir?: string;
  tiers?: string[];
  baseUrl?: string;
  fromDir?: string;
  manifestPath?: string;
  onProgress?: (event: Record<string, unknown>) => void;
}): Promise<{ targetDir: string; files: Array<Record<string, unknown>> }>;
