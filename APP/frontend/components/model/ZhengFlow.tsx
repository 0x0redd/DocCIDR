import type { PairInfo } from "@/lib/types";
import { FlowArrow, LayerCard } from "./LayerCard";

export type Phase = 1 | 2;

/** First sentence that carries one of the pair's mentions (falls back to the first non-empty sentence). */
function pickSentence(pair: PairInfo | undefined) {
  if (!pair) return undefined;
  const marked = pair.rows.find((r) => r.some((t) => t[2] === "mc" || t[2] === "md"));
  return marked ?? pair.rows.find((r) => r.length > 0);
}

export default function ZhengFlow({ pair, phase }: { pair: PairInfo | undefined; phase: Phase }) {
  const n = pair ? String(pair.dims.n) : "n";
  const L = pair ? String(pair.dims.L) : "L";
  const Lt = pair ? String(pair.dims.Lt) : "Lt";
  const sent = pickSentence(pair);
  const shown = sent?.slice(0, 16) ?? [];
  const sample = shown.find((t) => t[2] === "mc" || t[2] === "md") ?? shown[0];

  if (phase === 1) {
    return (
      <div className="flow-col">
        <LayerCard
          tone="input"
          title="Jetons de la phrase"
          input={`${n} phrases`}
          output={`[${n} × ${L}] mots + [${n} × ${L}] POS`}
          illustration={
            shown.length > 0 && (
              <div className="toks" aria-label="Première phrase de la paire">
                {shown.map(([w, pos, cls], i) => (
                  <span key={i} className={`k ${cls === "num" ? "" : cls}`}>
                    {w}
                    <sub>{pos}</sub>
                  </span>
                ))}
                {sent && sent.length > shown.length && <span className="k">…</span>}
              </div>
            )
          }
        >
          Chaque phrase est découpée en mots (avec leur étiquette grammaticale) et complétée jusqu’à {L} jetons ; les mentions de la paire sont repérées en couleur.
        </LayerCard>
        <FlowArrow tone="input" shape={`ids [${n} × ${L}]`} />
        <LayerCard
          tone="embed"
          title="Embeddings mot ‖ POS"
          input={`[${n} × ${L}]`}
          output={`[${n} × ${L} × 110]`}
          illustration={
            sample && (
              <div className="embed-eq">
                <span className={`k ${sample[2] === "num" ? "" : sample[2]}`}>{sample[0]}</span>
                <span>→ 100</span>
                <span>⊕</span>
                <span className="k">{sample[1]}</span>
                <span>→ 10</span>
                <span>= 110</span>
              </div>
            )
          }
        >
          Chaque mot devient un vecteur de 100 valeurs (embedding), chaque étiquette POS un vecteur de 10 ; on les colle bout à bout.
        </LayerCard>
        <FlowArrow tone="embed" shape={`[${n} × ${L} × 110]`} />
        <LayerCard tone="lstm" title="BiLSTM₁ · phrase" input={`[${n} × ${L} × 110]`} output={`S′ [${n} × 220]`}>
          Une passe avant et une arrière de 110 unités lisent chaque phrase ; leurs états finaux sont concaténés (2 × 110 = 220) : un vecteur par phrase.
        </LayerCard>
        <FlowArrow tone="lstm" shape={`S′ [${n} × 220]`} />
        <div className="handoff">→ phase 2 : S′ [{n} × 220] entre dans les trois branches</div>
      </div>
    );
  }

  return (
    <div className="flow-col">
      <div className="handoff handoff-in">S′ [{n} × 220] issu de la phase 1 · titre : [{Lt} × 110]</div>
      <FlowArrow tone="lstm" shape={`S′ [${n} × 220]`} />
      <div className="branches" role="group" aria-label="Trois branches parallèles">
        <LayerCard tone="lstm2" title="BiLSTM₂ · phrases" input={`[${n} × 220]`} output="D′l [440]">
          Lit la suite des phrases et résume l’ordre du document (2 × 220 = 440).
        </LayerCard>
        <LayerCard tone="cnn" title="CNN · contexte" input={`[${n} × 220]`} output="D′c [300]">
          Fenêtre de 5 phrases, 300 filtres, puis max-pooling sur le document.
        </LayerCard>
        <LayerCard tone="title" title="BiLSTM₃ · titre" input={`[${Lt} × 110]`} output="D′t [220]">
          Le titre passe par ses propres embeddings puis un BiLSTM (2 × 110 = 220).
        </LayerCard>
      </div>
      <div className="join" aria-hidden="true">
        <span className="arrow-lstm2">↓ 440</span>
        <span className="arrow-cnn">↓ 300</span>
        <span className="arrow-title">↓ 220</span>
      </div>
      <LayerCard tone="concat" title="Concaténation" input="440 + 300 + 220" output="[960]">
        Les trois résumés sont mis bout à bout : D′ = [D′l ; D′c ; D′t].
      </LayerCard>
      <FlowArrow tone="concat" shape="[960]" />
      <LayerCard tone="head" title="Softmax" input="[960]" output="[2] : P(CID), P(non CID)">
        Dropout 0,5 puis couche dense à 2 sorties ; la paire est retenue si P(CID) ≥ seuil.
      </LayerCard>
    </div>
  );
}
