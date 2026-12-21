export type ModelsDirInput = string | string[];
export type ModelTier = "core" | "rerank" | "verify";
export type ModelTierFilter = ModelTier | "all";

export interface ModelFileInspection {
  file: string;
  model: string;
  tier: ModelTier | string;
  role: string;
  present: boolean;
  resolvedPath: string | null;
  expectedBytes: number | null;
  actualBytes: number;
  expectedSha256: string | null;
  optionalUrl: string | null;
}

export interface ModelFileVerification extends ModelFileInspection {
  status: "ok" | "missing" | "mismatch";
  actualSha256: string | null;
}

export interface VerifyModelsOptions {
  manifestPath?: string;
  tiers?: ModelTierFilter | ModelTierFilter[];
}

export interface VerifyModelsResult {
  modelsDir: string;
  modelsDirs: string[];
  manifestFound: boolean;
  ok: boolean;
  tiers: {
    core: boolean;
    rerank: boolean;
    verify: boolean;
  };
  release?: string;
  defaultBaseUrl?: string;
  files: ModelFileVerification[];
}

export const MODEL_FILES: Record<string, string[]>;
export function normalizeModelsDirs(modelsDir?: ModelsDirInput | null): string[];
export function resolveModelFile(modelsDir: ModelsDirInput, key: string): string | null;
export function resolveModelPair(modelsDir: ModelsDirInput, keyA: string, keyB: string): [string | null, string | null];
export function resolveModelsDir(explicitDir: string[], repoRoot?: string): string[];
export function resolveModelsDir(explicitDir?: string | null, repoRoot?: string): string;
export function resolveModelsDir(explicitDir?: ModelsDirInput | null, repoRoot?: string): string | string[];
export function getDefaultManifestPath(): string;
export function loadModelManifest(manifestPath?: string): Record<string, unknown> | null;
export function sha256File(filePath: string): string;
export function sha256FileAsync(filePath: string): Promise<string>;
export function inspectModels(
  modelsDir: ModelsDirInput,
  manifestPath?: string
): {
  modelsDir: string;
  modelsDirs: string[];
  manifestFound: boolean;
  release?: string;
  defaultBaseUrl?: string;
  files: ModelFileInspection[];
};
export function verifyModels(
  modelsDir: ModelsDirInput,
  manifestPathOrOpts?: string | VerifyModelsOptions
): VerifyModelsResult;
export function verifyModelsAsync(
  modelsDir: ModelsDirInput,
  manifestPathOrOpts?: string | VerifyModelsOptions
): Promise<VerifyModelsResult>;
export interface AbortSignalLike {
  readonly aborted: boolean;
}

export function pullModels(opts?: {
  targetDir?: string;
  tiers?: ModelTierFilter[];
  baseUrl?: string;
  fromDir?: string;
  manifestPath?: string;
  signal?: AbortSignalLike;
  onProgress?: (event: Record<string, unknown>) => void;
}): Promise<{ targetDir: string; files: Array<Record<string, unknown>> }>;
