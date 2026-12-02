import Highlight from "@/components/Highlight";
import type { Analysis, EntityRow } from "@/lib/types";

const SOURCES: Record<string, string> = {
  file: "Annotations lues dans le fichier.",
  pubtator3: "Annotations automatiques de PubTator3 (identifiants MeSH). Elles peuvent contenir des erreurs.",
  none: "Ce fichier ne contient pas d'annotations : sans entités il n'y a aucune paire à classer. Entrez un PMID (PubTator3) ou importez l'export PubTator du même article.",
  demo: "Annotations de l'exemple, fixées à la main.",
};

function EntTable({ list, label, cls }: { list: EntityRow[]; label: string; cls: "c" | "d" }) {
  if (!list.length) {
    return (
      <div>
        <h3 className="sub">{label}</h3>
        <p className="mut">Aucune.</p>
      </div>
    );
  }
  return (
    <div>
      <h3 className="sub">{label} ({list.length})</h3>
      <table>
        <thead>
          <tr><th>MeSH</th><th>Forme la plus fréquente</th><th className="n">Mentions</th><th>Phrases</th></tr>
        </thead>
        <tbody>
          {list.map((x) => (
            <tr key={x.id}>
              <td><span className={`k ${cls}`}>{x.id}</span></td>
              <td>{x.name}</td>
              <td className="n">{x.n}</td>
              <td className="mono">{x.sents.map((i) => `S${i}`).join(" ")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function EntitiesStep({ a }: { a: Analysis }) {
  const d = a.doc;
  const text = `${d.title} ${d.abstract}`;
  const warn = d.annot === "none" || d.annot === "pubtator3";
  return (
    <section className="band" id="s2">
      <div className="wrap">
        <h2>2. Annotations : chimiques et maladies</h2>
        <p className="lead">
          Chaque mention est reliée à un identifiant MeSH. Le modèle raisonne sur les identifiants :
          plusieurs mentions du même identifiant forment une seule entité.
        </p>
        <div className="legend">
          <span><span className="sw" style={{ background: "var(--chem)" }} />Chimique</span>
          <span><span className="sw" style={{ background: "var(--dis)" }} />Maladie</span>
        </div>
        <div className={warn ? "note" : "cap"}>{SOURCES[d.annot ?? "file"]}</div>
        <div className="paper">
          <h3><Highlight text={text} entities={d.entities} a={0} b={d.title.length} /></h3>
          <p><Highlight text={text} entities={d.entities} a={d.title.length + 1} b={text.length} /></p>
        </div>
        <div className="grid2" style={{ marginTop: 24 }}>
          <EntTable list={a.chemicals} label="Chimiques" cls="c" />
          <EntTable list={a.diseases} label="Maladies" cls="d" />
        </div>
      </div>
    </section>
  );
}
