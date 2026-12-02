import type { ReactNode } from "react";

export type Tone =
  | "input"
  | "embed"
  | "lstm"
  | "lstm2"
  | "cnn"
  | "title"
  | "concat"
  | "head"
  | "bert"
  | "marker";

interface LayerCardProps {
  tone: Tone;
  title: ReactNode;
  /** Input tensor shape, e.g. "[n × L × 110]". Omit for a pure data card. */
  input?: string;
  /** Output tensor shape. */
  output?: string;
  /** One-line French explanation. */
  children?: ReactNode;
  /** Optional illustration (real tokens, marked text...). */
  illustration?: ReactNode;
}

/** A layer of the model: colored name, input/output shape chips, short explanation and optional illustration. */
export function LayerCard({ tone, title, input, output, children, illustration }: LayerCardProps) {
  return (
    <div className={`blk layer tone-${tone}`} tabIndex={0}>
      <b className={`model-title tone-${tone}`}>{title}</b>
      {(input || output) && (
        <div className="io">
          {input && (
            <span className="shape shape-in" title="Entrée">
              <small>entrée</small> {input}
            </span>
          )}
          {input && output && <span className="io-arrow" aria-hidden="true">→</span>}
          {output && (
            <span className="shape shape-out" title="Sortie">
              <small>sortie</small> {output}
            </span>
          )}
        </div>
      )}
      {children && <p className="layer-desc">{children}</p>}
      {illustration && <div className="layer-ill">{illustration}</div>}
    </div>
  );
}

/** Arrow between two layers, colored like the producing layer and labeled with the tensor it carries. */
export function FlowArrow({ tone, shape }: { tone: Tone; shape?: string }) {
  return (
    <div className={`ar flow arrow-${tone}`} aria-hidden="true">
      <span className="flow-line">↓</span>
      {shape && <span className="flow-shape">{shape}</span>}
    </div>
  );
}
