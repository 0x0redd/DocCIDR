import type { Analysis, PairInfo } from "@/lib/types";

interface Props {
  a: Analysis;
  pair: PairInfo | undefined;
  filtered: boolean;
  onSelect: (key: string) => void;
}

export default function InputStep({ a, pair, filtered, onSelect }: Props) {
  const shape: [string, string][] = pair
    ? [
        [`[${pair.dims.n} × ${pair.dims.L}]`, "phrases du résumé × longueur max (après marqueurs, tronquée à 30 × 120)"],
        [`[${pair.dims.Lt}]`, "jetons du titre"],
        ["100 + 10 = 110", "dimension par jeton : word2vec + POS"],
        [`[${pair.dims.n} × ${pair.dims.L} × 110]`, "tenseur d'entrée du document"],
      ]
    : [];
  return (
    <section className="band" id="s5">
      <div className="wrap">
        <h2>5. Ce que reçoit le réseau pour une paire</h2>
        <p className="lead">
          Le même document, après prétraitement, avec des marqueurs <span className="mono">ch_start … ch_end</span> et{" "}
          <span className="mono">ds_start … ds_end</span> autour des mentions de la paire choisie uniquement. Les autres
          entités gardent leur identifiant, sans marqueur. PubMedBERT reçoit à la place le texte brut avec
          <span className="mono"> [CHEM] [DIS]</span> autour des mêmes mentions.
        </p>
        <div className="row" style={{ marginBottom: 14 }}>
          <label className="inl" htmlFor="pairSel">Paire</label>
          <select id="pairSel" value={pair?.key ?? ""} onChange={(e) => onSelect(e.target.value)}>
            {a.pairs.map((p) => (
              <option key={p.key} value={p.key}>{p.chem_name} → {p.dis_name} ({p.key})</option>
            ))}
          </select>
        </div>
        {!pair ? (
          <p className="mut">Aucune paire.</p>
        ) : (
          <>
            {filtered && (
              <div className="note">
                Cette paire est écartée par le filtre K en validation et en test : elle serait prédite négative
                sans passer par le réseau.
              </div>
            )}
            {pair.dims.truncated && (
              <div className="note">Ce document dépasse 30 phrases ou 120 jetons par phrase : le surplus est coupé à l&apos;encodage.</div>
            )}
            {pair.rows.map((r, i) => (
              <div className="sent" key={i}>
                <div className="sid">S{i}{i === 0 ? " · titre" : ""}</div>
                <div className="toks">
                  {r.map(([w, pos, cls], j) => (
                    <span key={j} className={`k ${cls === "num" ? "" : cls}`} title={pos}>{w}</span>
                  ))}
                </div>
              </div>
            ))}
            <div className="stats" style={{ marginTop: 18 }}>
              {shape.map(([b, s]) => (
                <div className="stat" key={s}><b className="mono">{b}</b><span>{s}</span></div>
              ))}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
