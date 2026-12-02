"use client";

import { useState } from "react";
import Highlight from "@/components/Highlight";
import type { Analysis, Chip } from "@/lib/types";

const STEPS: [string, string][] = [
  ["Segmentation", "Le texte est découpé en phrases par Stanford CoreNLP, comme dans le papier. Le titre est S0 (une seule phrase). Une mention n'est jamais coupée."],
  ["Tokenisation et POS", "Chaque phrase devient une suite de jetons, chacun avec son étiquette morpho-syntaxique (POS) calculée par CoreNLP. Une mention de plusieurs jetons sera remplacée d'un bloc à l'étape suivante."],
  ["Mentions → MeSH", "Chaque mention est remplacée par son identifiant MeSH, préfixé C_ (chimique) ou D_ (maladie). Des synonymes deviennent le même jeton."],
  ["Minuscules et <num>", "Les mots passent en minuscules et toute suite de chiffres devient <num> : les valeurs exactes (doses, âges) n'aident pas à décider d'une relation et gonflent le vocabulaire."],
  ["Parenthèses", "Les groupes entre parenthèses ou crochets sans aucune entité sont supprimés : ce sont surtout des doses, unités et valeurs de laboratoire. Pour une paire donnée, le modèle retire aussi ceux qui ne contiennent pas ses marqueurs (étape 5)."],
];

function ChipView({ c, stage }: { c: Chip; stage: number }) {
  if (c.type) {
    const cls = c.type === "Chemical" ? "c" : "d";
    return (
      <span className={`k ${cls}${stage === 3 ? " chg" : ""}${stage === 5 && c.rm ? " rm" : ""}`}>
        {stage >= 3 ? c.tag : c.t}
      </span>
    );
  }
  const num = c.norm === "<num>";
  const text = stage >= 4 ? c.norm : c.t;
  return (
    <span className={`k${stage === 4 && num ? " chg" : ""}${stage === 5 && c.rm ? " rm" : ""}`} title={c.pos}>
      {text}
      {stage === 2 && <sub>{c.pos}</sub>}
    </span>
  );
}

export default function PreprocessStep({ a }: { a: Analysis }) {
  const [stage, setStage] = useState(1);
  const all = a.sentences.flatMap((s) => s.chips);
  const counts = [
    `${a.sentences.length} phrases`,
    `${all.length} jetons`,
    `${all.filter((c) => c.type).length} mentions remplacées`,
    `${all.filter((c) => !c.type && c.norm === "<num>").length} jetons numériques remplacés`,
    `${all.filter((c) => c.rm).length} jetons supprimés`,
  ];
  const text = `${a.doc.title} ${a.doc.abstract}`;
  return (
    <section className="band" id="s3">
      <div className="wrap">
        <h2>3. Prétraitement, étape par étape</h2>
        <p className="lead">
          Les transformations du papier (section 2.2), appliquées à chaque phrase. Les jetons modifiés à
          une étape sont encadrés ; les jetons supprimés sont barrés.
        </p>
        <div className="seg">
          {STEPS.map(([name], i) => (
            <button key={name} type="button" aria-pressed={stage === i + 1} onClick={() => setStage(i + 1)}>
              {i + 1}. {name}
            </button>
          ))}
        </div>
        <p className="cap">
          {STEPS[stage - 1][1]} <span className="tag">{counts[stage - 1]}</span>
        </p>
        <div>
          {a.sentences.map((s) => (
            <div className="sent" key={s.i}>
              <div className="sid">S{s.i}{s.i === 0 ? " · titre" : ""}</div>
              <div>
                {stage === 1 ? (
                  <div className="paper" style={{ fontSize: 16 }}>
                    <Highlight text={text} entities={a.doc.entities} a={s.a} b={s.b} />
                  </div>
                ) : (
                  <div className="toks">
                    {s.chips.map((c, j) => <ChipView key={j} c={c} stage={stage} />)}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
