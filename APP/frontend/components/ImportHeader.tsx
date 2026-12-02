"use client";

import { useRef, useState } from "react";

interface Props {
  busy: boolean;
  loaded: boolean;
  status: { msg: string; err: boolean };
  onPmid: (pmid: string) => void;
  onText: (text: string, name: string) => void;
  onDemo: () => void;
  others: { pmid: string; title: string }[];
  index: number;
  onIndex: (i: number) => void;
}

export default function ImportHeader({ busy, loaded, status, onPmid, onText, onDemo, others, index, onIndex }: Props) {
  const [pmid, setPmid] = useState("");
  const [paste, setPaste] = useState(false);
  const [txt, setTxt] = useState("");
  const [over, setOver] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const readFile = async (f: File) => onText(await f.text(), f.name);

  return (
    <header id="top" className={`band top${loaded ? " is-loaded" : ""}`}>
      <div className="wrap hero-inner">
        <div className="hero-topline">
          <span className="hero-brand">DocCIDR</span>
          <span className="hero-kicker">Biomedical NLP · BioCreative V CDR</span>
        </div>

        <div className="hero-copy">
          <p className="eyebrow">Du résumé PubMed à la relation chimique–maladie</p>
          <h1>Trouver la relation CID dans l’article.</h1>
          <p className="hero-lead">
            Chargez un article, inspectez les annotations MeSH et le prétraitement de Zheng et al. (2018),
            puis comparez les prédictions de <strong>Zheng LSTM + CNN</strong> et de <strong>PubMedBERT</strong>.
          </p>
          <div className="hero-pipeline" aria-label="Pipeline">
            <span>PMID</span><i>→</i><span>MeSH</span><i>→</i><span>CoreNLP</span><i>→</i><span>Zheng / BERT</span>
          </div>
        </div>

        <div className="imp">
          <div
            className={`drop${over ? " on" : ""}`}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) void readFile(f); }}
          >
            <form className="row" onSubmit={(e) => { e.preventDefault(); if (pmid.trim()) onPmid(pmid.trim()); }}>
              <label htmlFor="pmid" className="sr">PMID</label>
              <input id="pmid" type="text" inputMode="numeric" placeholder="PMID, ex. 2394811" value={pmid}
                onChange={(e) => setPmid(e.target.value)} />
              <button className="btn pri" type="submit" disabled={busy || !pmid.trim()}>Charger depuis PubTator3</button>
            </form>
            <div className="row">
              <label className="btn" htmlFor="file">Choisir un fichier</label>
              <input id="file" ref={fileRef} type="file" accept=".txt,.xml,.nbib,.pubtator,.bioc" className="hide"
                onChange={(e) => { const f = e.target.files?.[0]; if (f) void readFile(f); e.target.value = ""; }} />
              <button className="btn" type="button" onClick={() => setPaste((v) => !v)}>Coller un texte</button>
              <button className="btn" type="button" onClick={onDemo} disabled={busy}>Charger l’exemple</button>
            </div>
            <div>ou glissez-déposez ici un fichier PubTator, PubMed (MEDLINE), PubMed XML ou BioC XML.</div>
            {paste && (
              <div>
                <textarea value={txt} onChange={(e) => setTxt(e.target.value)}
                  placeholder="Collez un fichier PubTator, ou bien : titre sur la 1re ligne, résumé ensuite" />
                <div className="row" style={{ marginTop: 8 }}>
                  <button className="btn pri" type="button" disabled={busy || !txt.trim()}
                    onClick={() => onText(txt, "texte collé")}>Analyser</button>
                </div>
              </div>
            )}
            {others.length > 1 && (
              <div className="row">
                <label htmlFor="docSel">Article du fichier</label>
                <select id="docSel" value={index} onChange={(e) => onIndex(Number(e.target.value))}
                  style={{ maxWidth: "100%" }}>
                  {others.map((o, i) => <option key={i} value={i}>{o.pmid} · {o.title}</option>)}
                </select>
              </div>
            )}
            <div className={`status${status.err ? " err" : ""}`} role="status">{busy ? "Chargement…" : status.msg}</div>
          </div>
          <div className="help">
            <b>Obtenir un article</b>
            <ol>
              <li><b>PMID.</b> Tapez le numéro PubMed : titre, résumé et annotations MeSH viennent de l’API <a href="https://www.ncbi.nlm.nih.gov/research/pubtator3/" target="_blank" rel="noreferrer">PubTator3</a>.</li>
              <li><b>Fichier PubTator, BioC XML.</b> Contiennent déjà les annotations (export de PubTator3).</li>
              <li><b>PubMed (MEDLINE ou XML) ou texte.</b> Titre et résumé seulement : sans annotation, il n’y a pas de paire à classer.</li>
              <li><b>Corpus CDR.</b> Un bloc de <span className="mono">CDR_TestSet.PubTator.txt</span> inclut les relations CID : l’outil calcule alors précision, rappel et F1.</li>
            </ol>
          </div>
        </div>
      </div>
    </header>
  );
}
