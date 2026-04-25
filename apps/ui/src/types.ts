// TypeScript mirrors of the Rust document types.
//
// Hand-written today to avoid pulling in a JSON-Schema → TypeScript
// generator on the studio's first slice. The Rust types live in
// `crates/crucible-core/src/{audit,pipeline,eval,drift,promotion}.rs`;
// whenever they change, the schema CI step catches drift in the
// JSON, but **this file must be updated by hand**. Generation
// lands in a follow-up.
//
// Field names here match the canonical JSON shape (camelCase).
// `Option<T>` becomes `T | undefined`; `Vec<T>` becomes `T[]`;
// `BTreeMap<String, V>` becomes `Record<string, V>`.

// ---------------------------------------------------------------------------
// Top-level dispatcher — one of the five document types
// ---------------------------------------------------------------------------

export type LoadedDocument =
  | { kind: "auditPack"; pack: AuditPack; signature?: AuditSignature }
  | { kind: "pipeline"; pipeline: Pipeline }
  | { kind: "evalSet"; evalSet: EvalSet }
  | { kind: "driftDoc"; driftDoc: DriftDoc }
  | { kind: "promotionRule"; promotionRule: PromotionRule };

export type DocKind = LoadedDocument["kind"];

/// Errors surfaced from the Rust IPC commands. Variants match
/// `StudioError` in `src-tauri/src/lib.rs`.
export type StudioError =
  | { kind: "io"; path: string; message: string }
  | { kind: "unrecognised"; path: string; message: string }
  | { kind: "validate"; path: string; message: string };

// ---------------------------------------------------------------------------
// Audit pack
// ---------------------------------------------------------------------------

export interface AuditPack {
  schemaVersion: string;
  packId: string;
  createdAt: string;

  modelRef: ModelRef;
  evalSetRef: EvalSetRef;

  promotionDecision: PromotionDecision;

  driftTrigger?: DriftReport;

  dataProvenance?: DataProvenance;
  trainingConfig?: TrainingConfig;
  promotionHistory?: PromotionRecord[];
  revertInstructions?: RevertInstructions;

  extensions?: Record<string, unknown>;
}

export interface ModelRef {
  name: string;
  base: string;
  version: string;
  format: string;
  adapter?: string;
}

export interface EvalSetRef {
  id: string;
  version: string;
}

export type PromotionDecision =
  | { decision: "promote"; reasons: Reason[] }
  | { decision: "reject"; reasons: Reason[] }
  | { decision: "needsReview"; reasons: Reason[] };

export interface Reason {
  metric?: string;
  check: CheckKind;
  outcome: CheckOutcome;
  detail: string;
}

export type CheckKind =
  | { kind: "mustBeat"; delta: number; confidence: number }
  | { kind: "mustNotRegress"; tolerance: number }
  | { kind: "minEvalSize"; required: number };

export type CheckOutcome = "passed" | "failed" | "insufficient";

export interface DriftReport {
  scores: DriftScore[];
  tripped: boolean;
  insufficient: boolean;
}

export interface DriftScore {
  signalId: string;
  kindLabel: string;
  value?: number;
  threshold: number;
  outcome: "ok" | "tripped" | "insufficient";
  detail: string;
}

export interface DataProvenance {
  datasets: DatasetRef[];
}

export interface DatasetRef {
  id: string;
  version: string;
  contentDigest: string;
  sampleCount: number;
  redactedFields?: string[];
  consentBasis?: string;
  capturedAt: string;
}

export interface TrainingConfig {
  runId: string;
  baseModel: string;
  adapter: AdapterSpec;
  epochs: number;
  batchSize: number;
  seedMaterial: string;
  totalSteps: number;
  modelDigest: string;
  modelUri: string;
}

export interface AdapterSpec {
  kind: string;
  r: number;
  alpha: number;
}

export interface PromotionRecord {
  packId: string;
  createdAt: string;
  decision: string;
  modelDigest?: string;
  parentPackId?: string;
}

export interface RevertInstructions {
  previousChampionPackId: string;
  previousChampionModelUri: string;
  previousChampionDigest: string;
  aliasSwapCommand: string;
  notes?: string;
}

export interface AuditSignature {
  algorithm: string;
  publicKey: string;
  digest: string;
  signature: string;
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

export interface Pipeline {
  schemaVersion: string;
  id: string;
  name: string;
  description?: string;
  parameters?: Parameter[];
  triggers?: Trigger[];
  nodes: Node[];
  edges?: Edge[];
  metadata?: unknown;
}

export interface Parameter {
  name: string;
  type: string;
  default?: unknown;
  description?: string;
  required?: boolean;
}

export interface Node {
  id: string;
  kind: string;
  name?: string;
  position?: Position;
  config?: unknown;
}

export interface Position {
  x: number;
  y: number;
}

export interface Edge {
  id: string;
  from: PortRef;
  to: PortRef;
}

export interface PortRef {
  node: string;
  port: string;
}

export type Trigger =
  | { kind: "cron"; cron: string }
  | {
      kind: "driftSignal";
      signal: string;
      dataset: string;
      threshold: number;
      window: string;
      cooldown?: string;
    }
  | { kind: "manual" }
  | { kind: "webhook"; url: string };

// ---------------------------------------------------------------------------
// Eval set
// ---------------------------------------------------------------------------

export interface EvalSet {
  schemaVersion: string;
  id: string;
  name: string;
  description?: string;
  metrics: Record<string, Metric>;
  goldens: Golden[];
}

export interface Golden {
  id: string;
  input: unknown;
  expected: unknown;
  metrics?: string[];
  metadata?: unknown;
}

export type Metric =
  | { kind: "exactMatch"; on: string; caseInsensitive?: boolean }
  | { kind: "setMembership"; on: string }
  | { kind: "regex"; on: string; pattern: string }
  | { kind: "embeddingSimilarity"; on: string; threshold: number }
  | {
      kind: "llmJudge";
      rubric: string;
      scale?: string;
      threshold?: number;
    }
  | { kind: "rouge"; variant: string; on?: string; threshold: number }
  | { kind: "bleu"; on?: string; threshold: number }
  | { kind: "bertScore"; threshold: number }
  | { kind: "toolCallMatch"; matchArgs?: boolean };

// ---------------------------------------------------------------------------
// Drift document
// ---------------------------------------------------------------------------

export interface DriftDoc {
  schemaVersion: string;
  id: string;
  name: string;
  description?: string;
  signals: DriftSignal[];
}

// `kind` is flattened from DriftKind into the signal struct on the
// Rust side, so the JSON has `kind: "embeddingMmd" | …` at the same
// level as `id`, `dataset`, etc. The TS shape mirrors that.
export type DriftSignal = DriftSignalBase &
  (
    | { kind: "embeddingMmd"; bandwidth?: number }
    | { kind: "evalScorePsi"; bins: number }
    | { kind: "nullRate" }
    | { kind: "feedbackScore" }
  );

interface DriftSignalBase {
  id: string;
  dataset: string;
  threshold: number;
  window?: string;
  cooldown?: string;
}

// ---------------------------------------------------------------------------
// Promotion rule
// ---------------------------------------------------------------------------

export interface PromotionRule {
  schemaVersion: string;
  mustBeatOn?: MustBeat[];
  mustNotRegressOn?: MustNotRegress[];
  minEvalSize: number;
  onWin: Action;
  onLose: Action;
}

export interface MustBeat {
  metric: string;
  delta: number;
  confidence: number;
}

export interface MustNotRegress {
  metric: string;
  tolerance: number;
}

export type Action =
  | { action: "promote" }
  | { action: "reject" }
  | { action: "queueForReview" }
  | { action: "notify"; channel: string };
