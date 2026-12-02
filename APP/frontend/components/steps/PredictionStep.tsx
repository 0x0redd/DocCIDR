import type {
  Analysis, ModelId, ModelsResponse, ModelResult, PairInfo, PRF, Predictions,
} from "@/lib/types";

export type Choice = "zheng" | "bert" | "both";

interface Props {
  a: Analysis;
  models: ModelsResponse | null;
  modelsError: string | null;
  choice: Choice;
  setChoice: (c: Choice) => void;
  K: number;
  kOn: boolean;
  setK: (v: number) => void;
  setKOn: (v: boolean) => void;
  threshold: number;
  setThreshold: (v: number) => void;
  onRun: () => void;
  running: boolean;
  error: string | null;
  preds: Predictions | null;
}

const fr = (x: number) => x.toFixed(1).replace(".", ",");
const pr = (x: number) => x.toFixed(2).replace(".", ",");
const LABEL: Record<ModelId, string> = { zheng: "Zheng LSTM + CNN", bert: "PubMedBERT" };

export function choiceModels(c: Choice): ModelId[] {
  return c === "both" ? ["zheng", "bert"] : [c];
}

function Decision({ r, pair, hasGold }: { r: ModelResult | undefined; pair: PairInfo; hasGold: boolean }) {
  const d = r?.pairs[pair.key];
  if (!d) return <td className="mut">—</td>;
  if (!d.in_k) return <td className="mut">écartée (K)</td>;
  const mark = hasGold ? (
    d.final === !!pair.gold ? <span className="ok"> ✓</span> : <span className="bad"> ✗</span>
  ) : null;
  return (
    <td>
      {d.final ? <span className="ok">CID</span> : "non"}
      {d.rule1_added && <> <span className="tag r1">règle 1</span></>}
      {d.rule2_removed && <> <span className="tag r2">retirée : règle 2</span></>}
      {mark}
    </td>
  );
}

function Metrics({ id, r }: { id: ModelId; r: ModelResult }) {
  if (!r.metrics) return null;
  const rows: [string, PRF][] = [
    ["Modèle + seuil + filtre K", r.metrics.no_rules],
    ["+ règle 1", r.metrics.rule1],
    ["+ règle 2 (final)", r.metrics.final],
  ];
  return (
    <div className="metrics" style={{ marginBottom: 18 }}>
      <h3 className="sub">
        <span className={`tag ${id === "zheng" ? "z" : "b"}`}>{LABEL[id]}</span>{" "}
        précision, rappel et F1 sur cet article ({r.metrics.gold} CID annoté{r.metrics.gold > 1 ? "s" : ""})
      </h3>
      <table>
        <thead><tr><th>Étape</th><th className="n">Précision</th><th className="n">Rappel</th><th className="n">F1</th></tr></thead>
        <tbody>
          {rows.map(([name, [p, rc, f]], i) => (
            <tr key={name}>
              <td>{name}</td>
              <td className="n">{fr(p)}</td>
              <td className="n">{fr(rc)}</td>
              <td className="n">{i === 2 ? <b>{fr(f)}</b> : fr(f)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function PredictionStep(p: Props) {
  const { a, models, preds } = p;
  const avail = (id: ModelId) => models?.models.find((m) => m.id === id);
  const options: { id: Choice; label: string; sub: string; ok: boolean }[] = [
    { id: "zheng", label: "Zheng LSTM + CNN", sub: avail("zheng")?.available === false ? avail("zheng")!.detail : "CPU · reproduit le papier", ok: avail("zheng")?.available ?? false },
    { id: "bert", label: "PubMedBERT", sub: avail("bert")?.available === false ? avail("bert")!.detail : `${avail("bert")?.device ?? "GPU"} · Contribution A`, ok: avail("bert")?.available ?? false },
    { id: "both", label: "Les deux", sub: "compare les deux modèles", ok: (avail("zheng")?.available ?? false) && (avail("bert")?.available ?? false) },
  ];
  const ran = (preds ? Object.keys(preds) : []) as ModelId[];
  const hasGold = a.doc.gold;
  const keff = p.kOn ? p.K : 1000;
  const sorted = [...a.pairs].sort((x, y) => {
    const best = (q: PairInfo) => Math.max(...ran.map((m) => preds?.[m]?.probs[q.key] ?? -1), -1);
    return best(y) - best(x);
  });
  const chosenOk = options.find((o) => o.id === p.choice)?.ok;

  return (
    <section className="band" id="s7">
      <div className="wrap">
        <h2>7. Prédiction et post-traitement</h2>
        <p className="lead">
          Choisissez le modèle, le seuil et le filtre K. Chaque paire reçoit une probabilité P(CID) ;
          la règle 1 (aucune relation trouvée : on garde le chimique × la maladie les plus mentionnés) et
          la règle 2 (on retire une maladie plus générale qu&apos;une autre de l&apos;article, sauf si elle est dans le
          titre) sont appliquées ensuite, avec les numéros d&apos;arbre MeSH.
        </p>

        <div className="models" role="radiogroup" aria-label="Modèle">
          {options.map((o) => (
            <div
              key={o.id} role="radio" aria-checked={p.choice === o.id} tabIndex={o.ok ? 0 : -1}
              className={`mcard${o.ok ? "" : " off"}`}
              onClick={() => o.ok && p.setChoice(o.id)}
              onKeyDown={(e) => { if (o.ok && (e.key === " " || e.key === "Enter")) { e.preventDefault(); p.setChoice(o.id); } }}
            >
              <input type="radio" readOnly checked={p.choice === o.id} disabled={!o.ok} tabIndex={-1} aria-hidden="true" />
              <div><b>{o.label}</b><small>{o.sub}</small></div>
            </div>
          ))}
        </div>
        {p.modelsError && <div className="note">Liste des modèles indisponible : {p.modelsError}</div>}

        <div className="row" style={{ marginBottom: 14 }}>
          <label className="inl">
            Seuil {pr(p.threshold)}
            <input type="range" min={0.05} max={0.95} step={0.05} value={p.threshold}
              onChange={(e) => p.setThreshold(Number(e.target.value))} />
          </label>
          <label className="inl">
            <input type="checkbox" checked={p.kOn} onChange={(e) => p.setKOn(e.target.checked)} /> Filtre K
          </label>
          <label className="inl">
            K = <input type="number" min={1} max={30} value={p.K}
              onChange={(e) => p.setK(Math.max(1, Math.min(30, Number(e.target.value) || 1)))} />
          </label>
          <button type="button" className="btn go" onClick={p.onRun}
            disabled={p.running || !a.pairs.length || !chosenOk}>
            {p.running ? <><span className="spinner" /> Calcul en cours…</> : "Lancer la prédiction"}
          </button>
        </div>
        {!a.pairs.length && <p className="note">Aucune paire candidate : il faut au moins un chimique et une maladie annotés.</p>}
        {p.error && <div className="note" role="alert">{p.error}</div>}
        {p.running && <p className="cap mut">Le premier appel charge le modèle en mémoire (quelques secondes, plus pour PubMedBERT).</p>}

        {preds && ran.length > 0 && (
          <>
            {ran.flatMap((m) => preds[m]?.warnings ?? []).map((w) => <div className="note" key={w}>{w}</div>)}
            <p className="cap mut">
              {ran.map((m) => `${LABEL[m]} : ${preds[m]!.seconds} s`).join(" · ")} · seuil {pr(p.threshold)} ·{" "}
              {p.kOn ? `K = ${p.K}` : "pas de filtre K"}
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Paire</th>
                    <th className="n">Empan</th>
                    {ran.map((m) => (
                      <th key={m} colSpan={2}><span className={`tag ${m === "zheng" ? "z" : "b"}`}>{LABEL[m]}</span></th>
                    ))}
                    {hasGold && <th>Vérité</th>}
                  </tr>
                  <tr>
                    <th /><th />
                    {ran.flatMap((m) => [<th key={`${m}p`} className="n">P(CID)</th>, <th key={`${m}d`}>Décision</th>])}
                    {hasGold && <th />}
                  </tr>
                </thead>
                <tbody>
                  {sorted.map((q) => (
                    <tr key={q.key}>
                      <td>
                        {q.chem_name} → {q.dis_name}
                        <div className="mono mut">{q.key}</div>
                      </td>
                      <td className="n">{q.span}{q.span > keff ? " ⛔" : ""}</td>
                      {ran.flatMap((m) => [
                        <td key={`${m}p`} className="n">{preds[m]?.probs[q.key] === undefined ? "—" : pr(preds[m]!.probs[q.key])}</td>,
                        <Decision key={`${m}d`} r={preds[m]} pair={q} hasGold={hasGold} />,
                      ])}
                      {hasGold && <td>{q.gold ? "CID" : "non"}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div style={{ marginTop: 20 }}>
              {hasGold
                ? ran.map((m) => <Metrics key={m} id={m} r={preds[m]!} />)
                : <p className="mut" style={{ fontSize: 14 }}>Pas de relations CID dans le fichier : impossible de calculer précision et rappel.</p>}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
