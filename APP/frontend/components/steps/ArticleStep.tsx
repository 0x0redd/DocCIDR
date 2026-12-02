import type { Analysis } from "@/lib/types";

export default function ArticleStep({ a }: { a: Analysis }) {
  const d = a.doc;
  return (
    <section className="band" id="s1">
      <div className="wrap">
        <h2>1. Titre et résumé extraits</h2>
        <p className="lead">
          Le titre devient la phrase S0. Le texte analysé est « titre + espace + résumé », comme dans le
          corpus CDR : les positions des annotations PubTator s&apos;y rapportent.
        </p>
        <div className="meta">
          <span>PMID <b>{d.pmid || "non indiqué"}</b></span>
          <span>Source <b>{d.src}</b></span>
          <span><b>{a.words}</b> mots</span>
          <span><b>{a.sentences.length}</b> phrases (titre compris)</span>
          <span>Découpage <b>{a.backend === "corenlp" ? "Stanford CoreNLP" : a.backend}</b></span>
        </div>
        <div className="paper">
          <h3>{d.title}</h3>
          <p>{d.abstract || <em>Pas de résumé dans ce fichier.</em>}</p>
        </div>
      </div>
    </section>
  );
}
