import { useMemo } from "react";
import type { Doc, PairInfo } from "@/lib/types";
import { excerpt, markedSegments } from "@/lib/marked";
import { FlowArrow, LayerCard } from "./LayerCard";
import type { Phase } from "./ZhengFlow";

export default function BertFlow({ pair, doc, phase }: { pair: PairInfo | undefined; doc: Doc | undefined; phase: Phase }) {
  const segs = useMemo(
    () => (pair && doc ? excerpt(markedSegments(doc, pair.chem, pair.dis)) : []),
    [pair, doc],
  );

  if (phase === 1) {
    return (
      <div className="flow-col">
        <LayerCard
          tone="marker"
          title="Texte marqué"
          input="titre + résumé"
          output="texte avec 4 marqueurs"
          illustration={
            segs.length > 0 && (
              <p className="marked" aria-label="Extrait du texte marqué">
                {segs.map((s, i) => (
                  <span key={i} className={`mk mk-${s.k}`}>
                    {s.t}
                  </span>
                ))}
              </p>
            )
          }
        >
          Les mentions de la paire sont entourées de [CHEM] … [/CHEM] et [DIS] … [/DIS] pour que le modèle sache quelles entités comparer.
        </LayerCard>
        <FlowArrow tone="marker" shape="texte" />
        <LayerCard tone="embed" title="Tokenisation WordPiece" input="texte" output="ids [T], T ≤ 512">
          Le texte est découpé en sous-mots du vocabulaire PubMedBERT ; les quatre marqueurs sont des jetons spéciaux. Au-delà de 512 jetons, le texte est tronqué.
        </LayerCard>
        <FlowArrow tone="embed" shape="ids [T]" />
        <LayerCard tone="bert" title="Encodeur PubMedBERT" input="ids [T]" output="états [T × 768]">
          12 couches d’auto-attention : chaque jeton reçoit un vecteur de 768 valeurs qui tient compte de tout le texte.
        </LayerCard>
        <FlowArrow tone="bert" shape="états [T × 768]" />
        <div className="handoff">→ phase 2 : états [T × 768] sont regroupés en trois vecteurs</div>
      </div>
    );
  }

  return (
    <div className="flow-col">
      <div className="handoff handoff-in">États [T × 768] issus de la phase 1</div>
      <FlowArrow tone="bert" shape="états [T × 768]" />
      <div className="branches" role="group" aria-label="Trois vecteurs extraits">
        <LayerCard tone="bert" title="[CLS]" input="[T × 768]" output="[768]">
          Résumé global du texte.
        </LayerCard>
        <LayerCard tone="marker" title="Moyenne [CHEM]" input="[T × 768]" output="[768]">
          Moyenne des états sur les jetons de la substance.
        </LayerCard>
        <LayerCard tone="title" title="Moyenne [DIS]" input="[T × 768]" output="[768]">
          Moyenne des états sur les jetons de la maladie.
        </LayerCard>
      </div>
      <div className="join" aria-hidden="true">
        <span className="arrow-bert">↓ 768</span>
        <span className="arrow-marker">↓ 768</span>
        <span className="arrow-title">↓ 768</span>
      </div>
      <LayerCard tone="concat" title="Concaténation" input="3 × 768" output="[2304]">
        Les trois vecteurs sont mis bout à bout : le vecteur de la paire.
      </LayerCard>
      <FlowArrow tone="concat" shape="[2304]" />
      <LayerCard tone="head" title="Tête de classification" input="[2304]" output="[2] : P(CID), P(non CID)">
        Dropout → 2304 → 768 → ReLU → Dropout → 2, puis softmax.
      </LayerCard>
    </div>
  );
}
