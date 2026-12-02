export type EntityType = "Chemical" | "Disease";
export type ModelId = "zheng" | "bert";

export interface Entity {
  start: number;
  end: number;
  text: string;
  type: EntityType;
  ids: string[];
}

export interface Doc {
  pmid: string;
  title: string;
  abstract: string;
  entities: Entity[];
  cids: string[][];
  gold: boolean;
  src: string;
  annot?: "file" | "pubtator3" | "none" | "demo";
}

export interface ParseResponse {
  doc: Doc;
  count: number;
  index: number;
  others: { pmid: string; title: string }[];
}

export interface Chip {
  t: string;
  pos: string;
  norm?: string;
  type?: EntityType;
  ids?: string[];
  tag?: string;
  rm?: boolean;
}

export interface SentenceInfo {
  i: number;
  a: number;
  b: number;
  chips: Chip[];
}

export interface EntityRow {
  id: string;
  name: string;
  n: number;
  sents: number[];
}

export type TokenClass = "" | "c" | "d" | "mc" | "md" | "num";

export interface PairInfo {
  key: string;
  chem: string;
  dis: string;
  chem_name: string;
  dis_name: string;
  span: number;
  delta: number;
  gold: boolean | null;
  mentions: number;
  rows: [string, string, TokenClass][][];
  dims: { n: number; L: number; Lt: number; truncated: boolean };
}

export interface Analysis {
  doc: Doc;
  text_len: number;
  title_len: number;
  words: number;
  backend: string;
  sentences: SentenceInfo[];
  chemicals: EntityRow[];
  diseases: EntityRow[];
  pairs: PairInfo[];
  k_default: number;
  threshold_default: number;
}

export interface ModelStatus {
  id: ModelId;
  name: string;
  available: boolean;
  detail: string;
  device: string;
}

export interface ModelsResponse {
  models: ModelStatus[];
  defaults: { K: number; threshold: number };
}

export interface PairDecision {
  prob: number;
  in_k: boolean;
  model_yes: boolean;
  rule1_added: boolean;
  rule2_removed: boolean;
  final: boolean;
}

export type PRF = [number, number, number];

export interface Metrics {
  gold: number;
  no_rules: PRF;
  rule1: PRF;
  final: PRF;
}

export interface Decisions {
  pairs: Record<string, PairDecision>;
  k: number;
  threshold: number;
  metrics?: Metrics;
}

export interface ModelResult extends Decisions {
  probs: Record<string, number>;
  seconds: number;
  warnings: string[];
}

export type Predictions = Partial<Record<ModelId, ModelResult>>;
