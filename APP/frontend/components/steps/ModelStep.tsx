"use client";

import { useState } from "react";
import BertFlow from "@/components/model/BertFlow";
import ZhengFlow, { type Phase } from "@/components/model/ZhengFlow";
import type { Doc, PairInfo } from "@/lib/types";

const PHASES: { id: Phase; label: string; zheng: string; bert: string }[] = [
  {
    id: 1,
    label: "1 · Du texte aux représentations",
    zheng: "Du texte aux vecteurs de phrases",
    bert: "Du texte marqué aux états contextuels",
  },
  {
    id: 2,
    label: "2 · Des représentations à la prédiction",
    zheng: "Des vecteurs de phrases à la prédiction",
    bert: "Des états à la prédiction",
  },
];

export default function ModelStep({ pair, doc }: { pair: PairInfo | undefined; doc: Doc | undefined }) {
  const [phase, setPhase] = useState<Phase>(1);
  const current = PHASES[phase - 1];

  return (
    <section className="band" id="s6">
      <div className="wrap">
        <h2>6. Passage dans le modèle</h2>
        <p className="lead">
          Formes calculées pour la paire choisie{pair ? <> — <b>{pair.chem_name}</b> → <b>{pair.dis_name}</b></> : ""}
          {" "}(<code>n</code> phrases, <code>L</code> jetons par phrase, <code>Lt</code> jetons du titre, <code>T</code> jetons PubMedBERT).
          Survolez une couche pour repérer son entrée et sa sortie.
        </p>

        <div className="seg phase-stepper" role="group" aria-label="Phase du modèle">
          {PHASES.map((p) => (
            <button key={p.id} type="button" aria-pressed={phase === p.id} onClick={() => setPhase(p.id)}>
              {p.label}
            </button>
          ))}
        </div>

        <div className="model-legend" aria-label="Légende des couches">
          <span><i className="legend-dot dot-embed" /> Embeddings</span>
          <span><i className="legend-dot dot-lstm" /> BiLSTM</span>
          <span><i className="legend-dot dot-cnn" /> CNN</span>
          <span><i className="legend-dot dot-title" /> Titre</span>
          <span><i className="legend-dot dot-bert" /> PubMedBERT</span>
          <span><i className="legend-dot dot-head" /> Classification</span>
        </div>

        <div className="grid2 model-grid">
          <div className="arch">
            <div className="arch-title title-zheng">
              <span>Zheng et al. 2018</span>
              <small>{current.zheng}</small>
            </div>
            <ZhengFlow pair={pair} phase={phase} />
          </div>
          <div className="arch">
            <div className="arch-title title-bert">
              <span>PubMedBERT (Contribution A)</span>
              <small>{current.bert}</small>
            </div>
            <BertFlow pair={pair} doc={doc} phase={phase} />
          </div>
        </div>
      </div>
    </section>
  );
}
