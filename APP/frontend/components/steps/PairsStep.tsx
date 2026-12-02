import type { Analysis, PairInfo } from "@/lib/types";

interface Props {
  a: Analysis;
  sel: string | null;
  onSelect: (key: string) => void;
  kOn: boolean;
  K: number;
  setKOn: (v: boolean) => void;
  setK: (v: number) => void;
}

export default function PairsStep({ a, sel, onSelect, kOn, K, setKOn, setK }: Props) {
  const filt = (p: PairInfo) => kOn && p.span > K;
  const P = a.pairs;
  const byKey = new Map(P.map((p) => [p.key, p]));
  const n = P.length;
  const intra = P.filter((p) => p.delta === 0).length;
  const dropped = P.filter(filt).length;
  const pos = P.filter((p) => p.gold).length;
  const stats: [string | number, string][] = [
    [n, `paires candidates (${a.chemicals.length} × ${a.diseases.length})`],
    [intra, "intra-phrase"],
    [n - intra, "inter-phrases"],
    [dropped, "écartées par le filtre K"],
    [a.doc.gold ? pos : "?", a.doc.gold ? "relations CID annotées" : "étiquettes inconnues (pas de CID dans le fichier)"],
  ];
  return (
    <section className="band" id="s4">
      <div className="wrap">
        <h2>4. Paires candidates</h2>
        <p className="lead">
          Chaque chimique est associé à chaque maladie. Δ est le plus petit écart, en phrases, entre une
          mention du chimique et une mention de la maladie (Δ = 0 : intra-phrase). L&apos;empan Δ + 1 compte
          les phrases consécutives nécessaires ; le filtre K écarte les paires d&apos;empan supérieur à K.
          Cliquez sur une case pour l&apos;ouvrir à l&apos;étape 5.
        </p>
        <div className="row" style={{ marginBottom: 12 }}>
          <label className="inl">
            <input type="checkbox" checked={kOn} onChange={(e) => setKOn(e.target.checked)} />
            Appliquer le filtre de distance (validation et test)
          </label>
          <label className="inl">
            K =
            <input
              type="number" min={1} max={30} value={K}
              onChange={(e) => setK(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
            />
          </label>
        </div>
        <div className="stats">
          {stats.map(([b, s]) => (
            <div className="stat" key={s}><b>{b}</b><span>{s}</span></div>
          ))}
        </div>
        {!n ? (
          <p className="note">Il faut au moins un chimique et une maladie annotés pour former des paires.</p>
        ) : (
          <div className="scroll">
            <table className="mx">
              <thead>
                <tr>
                  <th />
                  {a.diseases.map((d) => (
                    <th scope="col" key={d.id}>
                      <span className="k d">{d.id}</span>
                      <div style={{ fontWeight: 400 }}>{d.name}</div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {a.chemicals.map((c) => (
                  <tr key={c.id}>
                    <th scope="row">
                      <span className="k c">{c.id}</span>
                      <div style={{ fontWeight: 400 }}>{c.name}</div>
                    </th>
                    {a.diseases.map((d) => {
                      const p = byKey.get(`${c.id}|${d.id}`);
                      if (!p) return <td key={d.id} className="mut">—</td>;
                      const f = filt(p);
                      return (
                        <td key={d.id}>
                          <button
                            type="button"
                            className={`cell${p.gold ? " pos" : ""}${f ? " flt" : ""}${sel === p.key ? " sel" : ""}`}
                            onClick={() => { onSelect(p.key); document.getElementById("s5")?.scrollIntoView(); }}
                          >
                            Δ = {p.delta} · {p.delta === 0 ? "intra" : "inter"}
                            <br />
                            {f ? "écartée" : p.gold === null ? "étiquette ?" : p.gold ? <b>CID</b> : "négatif"}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}
