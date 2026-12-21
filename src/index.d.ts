import type {
  ModelsDirInput,
  ModelFileInspection,
  ModelFileVerification,
  VerifyModelsOptions,
  VerifyModelsResult
} from "./models.js";

export type MaybePromise<T> = T | Promise<T>;
export type TimestampInput = string | number | Date;
export type JsonMeta = Record<string, unknown>;
export type EmbeddingInput = Float32Array | Uint8Array | number[];
export type { ModelsDirInput, ModelFileInspection, ModelFileVerification, VerifyModelsOptions, VerifyModelsResult };

export interface ZivieMemoryConfig {
  localToneGuard?: boolean;
  rerank?: "off" | "auto" | "always";
  verify?: "off" | "auto" | "always";
  loading?: "lazy" | "eager";
  idleUnloadMs?: number;
}

export interface MemoryRecord {
  id: string;
  sessionId?: string;
  kind: string;
  entity: string;
  fact: string;
  scope?: string;
  meta?: JsonMeta;
  supersedes?: string[];
  isActive?: boolean | number;
  isBoundary?: boolean;
  isPrivacyBlock?: boolean;
  createdAt: string;
  embedding: EmbeddingInput;
}

export interface FeelSignalRecord {
  id?: number;
  sessionId?: string;
  speaker: string;
  target: string;
  valence: number;
  cue?: string;
  scope?: string;
  meta?: JsonMeta;
  createdAt: string;
}

/**
 * Session pointer record. Session IDs are unique per store (prefix with scope
 * if storing per-scope sessions, e.g. `issue-42-s1`).
 */
export interface SessionPointerRecord {
  id: string;
  title?: string;
  summary?: string;
  transcriptPath?: string;
  scope?: string;
  meta?: JsonMeta;
  createdAt: string;
  embedding: EmbeddingInput;
}

export interface StyleTurnRecord {
  id?: number;
  sessionId?: string;
  scope?: string;
  text: string;
  createdAt: string;
  embedding: EmbeddingInput;
}

export interface StoreCounts {
  activeMemories: number;
  totalMemories: number;
  feelSignals: number;
  vibeSignals: number;
  sessions: number;
  styleTurns: number;
}

export interface ForgetResult {
  removedMemories: number;
  removedFeels: number;
  removedVibes: number;
  removedSessions?: number;
  removedStyleTurns?: number;
}

export interface StoreFilterOptions {
  activeOnly?: boolean;
  scope?: string | string[];
  kinds?: string | string[];
  since?: TimestampInput;
}

export interface UpsertMemoryInput extends MemoryRecord {
  _isGeneratedId?: boolean;
  insertOnly?: boolean;
  allowCrossScopeSupersedes?: boolean;
}

export interface ForgetOptions {
  scope?: string | string[];
  mode?: "auto" | "id" | "topic";
}

export interface MemoryStoreAdapter {
  dbPath?: string | null;
  nextMemoryId(): MaybePromise<string>;
  upsertMemory(record: UpsertMemoryInput): MaybePromise<void>;
  loadMemories(opts?: StoreFilterOptions): MaybePromise<MemoryRecord[]>;
  loadPrivacyBlocks?(opts?: { scope?: string | string[] }): MaybePromise<MemoryRecord[]>;
  ftsSearchMemories(
    query: string,
    limit?: number,
    opts?: { scope?: string | string[]; kinds?: string | string[]; since?: TimestampInput }
  ): MaybePromise<Map<string, number> | Record<string, number> | Array<[string, number]>>;
  forgetByIdOrTopic(idOrTopic: string, opts?: ForgetOptions): MaybePromise<ForgetResult>;
  insertFeelSignal(sig: FeelSignalRecord): MaybePromise<void>;
  loadFeelSignals(opts?: { scope?: string | string[]; since?: TimestampInput }): MaybePromise<FeelSignalRecord[]>;
  upsertSession(session: SessionPointerRecord): MaybePromise<void>;
  loadSessions(opts?: { scope?: string | string[]; since?: TimestampInput }): MaybePromise<SessionPointerRecord[]>;
  insertStyleTurn(turn: StyleTurnRecord): MaybePromise<void>;
  loadStyleTurns(): MaybePromise<StyleTurnRecord[]>;
  counts(): MaybePromise<StoreCounts>;
  transaction?<T>(fn: () => T): MaybePromise<T>;
  close?(): MaybePromise<void>;
}

export interface OrtLike {
  InferenceSession: unknown;
  Tensor: unknown;
  env?: object;
}

export interface MemoryRuntimeConfig {
  loading?: "lazy" | "eager";
  rerank?: "off" | "auto" | "always";
  verify?: "off" | "auto" | "always";
  idleUnloadMs?: number;
}

export interface MemoryRuntimeOptions {
  modelsDir: ModelsDirInput;
  ort?: OrtLike | null;
  ortPath?: string | null;
  config?: MemoryRuntimeConfig;
}

export interface CreateSharedRuntimeOptions {
  dir?: string;
  modelsDir?: ModelsDirInput;
  ort?: OrtLike | null;
  ortPath?: string | null;
  config?: MemoryRuntimeConfig;
}

export interface ModelFingerprint {
  sensePath: string | null;
  senseSize: number | null;
  senseMtimeMs: number | null;
  senseSha256: string | null;
  feelSha256: string | null;
  rerankSha256: string | null;
  verifySha256: string | null;
}

export interface SetModelsDirResult {
  modelsDirs: string[];
  coreReloaded: boolean;
  senseModelChanged: boolean;
  specialistsChanged: boolean;
  specialistsReset: boolean;
}

type ZivieMemoryStoreSource = { dbPath: string; store?: null } | { store: MemoryStoreAdapter; dbPath?: string | null };

type ZivieMemoryRuntimeSource =
  | { runtime: MemoryRuntime; modelsDir?: never; ort?: never; ortPath?: never }
  | { runtime?: null; modelsDir: ModelsDirInput; ort?: OrtLike | null; ortPath?: string | null };

export type ZivieMemoryOptions = ZivieMemoryStoreSource &
  ZivieMemoryRuntimeSource & {
    config?: ZivieMemoryConfig;
  };

type CreateZivieMemoryRuntimeSource =
  | { runtime: MemoryRuntime; modelsDir?: never; ort?: never; ortPath?: never }
  | { runtime?: null; modelsDir?: ModelsDirInput; ort?: OrtLike | null; ortPath?: string | null };

export type CreateZivieMemoryOptions = CreateZivieMemoryRuntimeSource & {
  dir?: string;
  dbPath?: string | null;
  store?: MemoryStoreAdapter | null;
  config?: ZivieMemoryConfig;
};

export interface SaveMemoryInput {
  id?: string;
  kind?: string;
  entity?: string;
  fact?: string;
  text?: string;
  scope?: string;
  meta?: JsonMeta;
  createdAt?: TimestampInput;
  supersedes?: string[];
  allowCrossScopeSupersedes?: boolean;
}

export interface SaveFeelInput {
  speaker?: string;
  target: string;
  valence: number;
  cue?: string;
  scope?: string;
  meta?: JsonMeta;
  createdAt?: TimestampInput;
}

export interface SaveInput {
  memories?: SaveMemoryInput[];
  feels?: SaveFeelInput[];
  vibes?: SaveFeelInput[];
  session?: string;
  summary?: string;
  transcriptPath?: string;
  userTurns?: string[];
  scope?: string;
  meta?: JsonMeta;
}

export interface RecordPointerInput {
  sessionId?: string;
  title?: string;
  transcriptPath?: string;
  summary?: string;
  userTurns?: string[];
  scope?: string;
  meta?: JsonMeta;
}

export interface RecallStageEvent {
  stage: string;
  phase: "start" | "end";
  elapsedMs: number;
  ms?: number;
  [key: string]: unknown;
}

/**
 * Pure, non-reentrant candidate filter callback. Must not await lifecycle operations
 * (`unloadAll`, `setModelsDir`, `dispose`, `close`) on the same runtime.
 */
export type RecallFilterCallback = (
  item: Record<string, unknown>,
  type: "memory" | "session" | "feel"
) => MaybePromise<boolean>;

export interface RecallOptions {
  limit?: number;
  rerank?: "off" | "auto" | "always";
  verify?: "off" | "auto" | "always";
  scope?: string | string[];
  kinds?: string | string[];
  since?: TimestampInput;
  filter?: RecallFilterCallback;
  onStage?: (event: RecallStageEvent) => void;
}

export interface GetFeelsOptions {
  topic?: string;
  includeHistory?: boolean;
  scope?: string | string[];
  since?: TimestampInput;
  filter?: (item: FeelImpression, type: "feel") => boolean;
}

export interface FeelHistoryEntry {
  at: string;
  sessionId: string;
  valence: number;
  gridValence: number;
  rawValence: number;
  cue: string;
  theta: number;
  scope: string;
  meta: JsonMeta;
}

export interface FeelImpression {
  speaker: string;
  target: string;
  valence: number;
  rawValence: number;
  baseline: number;
  updates: number;
  retainedUpdates: number;
  cue: string;
  scope: string;
  meta: JsonMeta;
  lastUpdatedAt: string;
  activeSlots: number[];
  history?: FeelHistoryEntry[];
}

export interface FeelGridSnapshot {
  nSlots: number;
  kActive: number;
  dimsPerSlot: number;
  bytes: number;
  momentumBytes: number;
  totalBytes: number;
  scopeMode: "instance";
  activeSlotCount: number;
  occupancyRatio: number;
  maxMagnitude: number;
  slotMagnitudes: number[];
  slotValences: number[];
  activeSlots: Array<{ slot: number; magnitude: number; valence: number }>;
  holoM?: Float32Array;
  holoS?: Float32Array;
}

export interface LoadedModelsStatus {
  core: boolean;
  sense: boolean;
  episode: boolean;
  lookup: boolean;
  tasteStep: boolean;
  tasteScorer: boolean;
  expandStep: boolean;
  expand: boolean;
  rerank: boolean;
  verify: boolean;
}

export interface RecallResult {
  question: string;
  guarded: boolean;
  boundariesTriggered: Array<{ id: string; reason: "privacy_redacted" }>;
  memories: Array<{
    id: string;
    kind: string;
    entity: string;
    fact: string;
    scope: string;
    meta: JsonMeta;
    sessionId: string;
    createdAt: string;
    score: number;
    directCos: number;
    assocCos: number;
    ftsScore: number;
    rerankLogit?: number;
  }>;
  feels: Array<{
    speaker: string;
    target: string;
    valence: number;
    cue: string;
    scope: string;
    meta: JsonMeta;
    updates: number;
    retainedUpdates: number;
    lastUpdatedAt: string;
    activeSlots: number[];
    relevance: number;
  }>;
  vibes: RecallResult["feels"];
  style: Record<string, unknown> | null;
  sessionPointer: {
    id: string;
    title: string;
    summary: string;
    transcriptPath: string;
    scope: string;
    meta: JsonMeta;
    createdAt: string;
  } | null;
  neighborSessions: Array<NonNullable<RecallResult["sessionPointer"]>>;
  temporalWiden: boolean;
  missingDetailProb: number;
  needsTranscriptLookup: boolean;
  reranked: boolean;
  verified: boolean;
  verification: { sufficient: boolean; maxEntailProb: number } | null;
  timingsMs: Record<string, number>;
  trace: {
    guarded: boolean;
    isPatternQuery: boolean;
    filters: {
      scope: string[] | null;
      kinds: string[] | null;
      since: string | null;
      hasCustomFilter: boolean;
    };
    candidates: {
      loaded: number;
      afterPrivacy: number;
      afterFilter: number;
      ftsHits: number;
      eligibleFtsHits: number;
      rerankShortlist: number;
      returned: number;
    };
    stages: Record<string, Record<string, unknown>>;
    modelsLoaded: LoadedModelsStatus;
  };
}

export const STORE_REQUIRED_METHODS: readonly string[];
export const PRIVACY_MARKER: string;
export const BOUNDARY_MARKER: string;
export function validateStore(store: unknown): MemoryStoreAdapter;
export function isPrivacyMemory(kind?: string, fact?: string): boolean;
export function isBoundaryMemory(kind?: string, fact?: string): boolean;
export function containsPrivacyMarker(text?: string): boolean;
export function normalizeScope(scope?: string | null): string;
export function cloneJsonMeta(meta?: unknown): JsonMeta;
export function resolveModelsDir(explicitDir: string[], repoRoot?: string): string[];
export function resolveModelsDir(explicitDir?: string | null, repoRoot?: string): string;
export function resolveModelsDir(explicitDir?: ModelsDirInput | null, repoRoot?: string): string | string[];

export class MemoryStore implements MemoryStoreAdapter {
  dbPath: string;
  ftsAvailable: boolean;
  constructor(dbPath: string);
  close(): void;
  transaction<T>(fn: () => T): T;
  static packEmbedding(arr: Float32Array | number[]): Uint8Array;
  static unpackEmbedding(blob: Uint8Array): Float32Array;
  nextMemoryId(): string;
  upsertMemory(mem: UpsertMemoryInput): void;
  loadMemories(opts?: StoreFilterOptions): MemoryRecord[];
  loadPrivacyBlocks(opts?: { scope?: string | string[] }): MemoryRecord[];
  ftsSearchMemories(
    query: string,
    limit?: number,
    opts?: { scope?: string | string[]; kinds?: string | string[]; since?: TimestampInput }
  ): Map<string, number>;
  forgetByIdOrTopic(idOrTopic: string, opts?: ForgetOptions): ForgetResult;
  insertFeelSignal(sig: FeelSignalRecord): void;
  loadFeelSignals(opts?: { scope?: string | string[]; since?: TimestampInput }): FeelSignalRecord[];
  insertVibeSignal(sig: FeelSignalRecord): void;
  loadVibeSignals(opts?: { scope?: string | string[]; since?: TimestampInput }): FeelSignalRecord[];
  upsertSession(session: SessionPointerRecord): void;
  loadSessions(opts?: { scope?: string | string[]; since?: TimestampInput }): SessionPointerRecord[];
  insertStyleTurn(turn: StyleTurnRecord): void;
  loadStyleTurns(): StyleTurnRecord[];
  counts(): StoreCounts;
}

export class FeelGrid {
  nSlots: number;
  kActive: number;
  holoM: Float32Array;
  holoS: Float32Array;
  constructor(manifestPath: string, binPath: string);
  reset(): void;
  cloneEmpty(): FeelGrid;
  replaceWeightsFrom(template: FeelGrid): void;
  imprint(
    eSp: Float32Array,
    eTg: Float32Array,
    y9: Float32Array,
    writeSig: number,
    isDecayed?: number
  ): {
    theta: number;
    activeSlots: number[];
    gatedOut: boolean;
  };
  read(eSp: Float32Array, eTg: Float32Array): { valence: number; axes: number[]; activeSlots: number[] };
  snapshot(opts?: { includeWeights?: boolean; threshold?: number }): FeelGridSnapshot;
}

export const Vibe1Grid: typeof FeelGrid;

export class MemoryRuntime {
  readonly modelsDir: string;
  readonly modelsDirs: string[];
  readonly closing: boolean;
  readonly disposed: boolean;
  readonly clientCount: number;
  ort: OrtLike;
  wordPiece: WordPieceTokenizer;
  config: Required<MemoryRuntimeConfig>;
  constructor(opts: MemoryRuntimeOptions);
  init(): Promise<this>;
  createFeelGrid(): FeelGrid;
  getModelFingerprint(): ModelFingerprint;
  ensureCoreLoaded(): Promise<this>;
  ensureRerankerLoaded(): Promise<boolean>;
  ensureVerifierLoaded(): Promise<boolean>;
  getLoadedModels(): LoadedModelsStatus;
  setModelsDir(modelsDir: ModelsDirInput): Promise<SetModelsDirResult>;
  unloadSpecialists(): Promise<void>;
  unloadAll(): Promise<void>;
  close(): Promise<void>;
  dispose(): Promise<void>;
}

export function createSharedRuntime(opts?: CreateSharedRuntimeOptions): Promise<MemoryRuntime>;

export class ZivieMemory {
  dbPath: string | null;
  readonly modelsDir: string;
  readonly modelsDirs: string[];
  readonly runtime: MemoryRuntime;
  config: Required<ZivieMemoryConfig>;
  store: MemoryStoreAdapter;
  feelGrid: FeelGrid;
  vibeGrid: FeelGrid;
  coldStartMs: number;
  readonly statesLoaded: boolean;
  constructor(opts: ZivieMemoryOptions);
  init(): Promise<this>;
  getModelFingerprint(): ModelFingerprint;
  ensureCoreLoaded(): Promise<this>;
  invalidateStates(): void;
  refresh(): Promise<{ trackedFeels: number; styleTurns: number }>;
  getLoadedModels(): LoadedModelsStatus;
  unloadSpecialists(): Promise<void>;
  unloadAll(): Promise<void>;
  close(opts?: { closeStore?: boolean }): Promise<void>;
  dispose(opts?: { closeStore?: boolean }): Promise<void>;
  ensureRerankerLoaded(): Promise<boolean>;
  ensureVerifierLoaded(): Promise<boolean>;
  encode(
    texts: string[],
    maxLen?: number
  ): Promise<
    Array<{
      embedding: Float32Array;
      valence: number;
      writeSig: number;
      toneLabel: string;
      halfLifeDays: number;
      lookupProb: number;
      widenProb: number;
      axes: number[];
    }>
  >;
  rebuildStates(): Promise<void>;
  save(input?: SaveInput): Promise<{
    savedMemories: Array<{
      id: string;
      kind: string;
      entity: string;
      fact: string;
      scope: string;
      meta: JsonMeta;
      supersedes: string[];
    }>;
    skippedDuplicates: number;
    savedFeels: Array<{
      speaker: string;
      target: string;
      valence: number;
      cue: string;
      scope: string;
      meta: JsonMeta;
    }>;
    savedVibes: Array<{
      speaker: string;
      target: string;
      valence: number;
      cue: string;
      scope: string;
      meta: JsonMeta;
    }>;
    recordedStyleTurns: number;
    sessionRecorded: boolean;
  }>;
  recordPointer(input?: RecordPointerInput): Promise<{
    sessionId: string;
    title: string;
    scope: string;
    meta: JsonMeta;
    transcriptPath: string;
    summary: string;
    userTurnsIndexed: number;
    sessionRecorded: boolean;
  }>;
  rerank(query: string, docs: string[]): Promise<number[]>;
  verify(
    query: string,
    passages: string[],
    opts?: { threshold?: number }
  ): Promise<{
    available: boolean;
    sufficient: boolean | null;
    maxEntailProb: number | null;
    passages: Array<{ index: number; entailProb: number | null; logOdds: number | null; text: string }>;
  }>;
  scoreTaste(query: string, candidates: string[]): Promise<Array<{ index: number; score: number; text: string }>>;
  getFeels(filterTopic?: string | GetFeelsOptions, opts?: GetFeelsOptions): FeelImpression[];
  getVibes(filterTopic?: string | GetFeelsOptions, opts?: GetFeelsOptions): FeelImpression[];
  getFeelGridSnapshot(opts?: {
    includeWeights?: boolean;
    includeHistory?: boolean;
    threshold?: number;
    scope?: string | string[];
    since?: TimestampInput;
    filter?: (item: FeelImpression, type: "feel") => boolean;
  }): FeelGridSnapshot & { impressions: FeelImpression[] };
  forget(
    idOrTopic: string | { id?: string; topic?: string; scope?: string | string[] },
    opts?: ForgetOptions
  ): Promise<ForgetResult>;
  recall(question: string, opts?: RecallOptions): Promise<RecallResult>;
}

export function createZivieMemory(opts?: CreateZivieMemoryOptions): Promise<ZivieMemory>;

export class WordPieceTokenizer {
  constructor(tokenizerPath: string);
  encodeSingle(text: string, maxLen?: number): number[];
  encodeBatch(
    texts: string[],
    maxLen?: number
  ): { inputIds: BigInt64Array; attentionMask: BigInt64Array; batchSize: number; seqLen: number };
}

export class ByteLevelBPETokenizer {
  constructor(tokenizerPath: string);
  clearCache(): void;
  encodePairBatch(
    query: string,
    docs: string[],
    maxLen?: number
  ): { inputIds: BigInt64Array; attentionMask: BigInt64Array; batchSize: number; seqLen: number };
}

export class UnigramTokenizer {
  constructor(tokenizerPath: string);
  encodePairBatch(
    premises: string[],
    hypothesis: string,
    maxLen?: number
  ): { inputIds: BigInt64Array; attentionMask: BigInt64Array; batchSize: number; seqLen: number };
}

export const STYLO_DIM: number;
export function extractStylometrics(text: string): Float32Array;
export function summarizeStyle(vec: Float32Array): Record<string, unknown> | null;

export {
  MODEL_FILES,
  normalizeModelsDirs,
  resolveModelFile,
  resolveModelPair,
  loadModelManifest,
  sha256File,
  sha256FileAsync,
  inspectModels,
  verifyModels,
  verifyModelsAsync,
  pullModels
} from "./models.js";
