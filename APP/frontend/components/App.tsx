"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ImportHeader from "./ImportHeader";
import ArticleStep from "./steps/ArticleStep";
import EntitiesStep from "./steps/EntitiesStep";
import PreprocessStep from "./steps/PreprocessStep";
import PairsStep from "./steps/PairsStep";
import InputStep from "./steps/InputStep";
import ModelStep from "./steps/ModelStep";
import PredictionStep, { choiceModels, type Choice } from "./steps/PredictionStep";
import { analyze, decide, getModels, parseArticle, predict } from "@/lib/api";
import { demoDoc } from "@/lib/demo";
import type { Analysis, Doc, ModelsResponse, ParseResponse, Predictions } from "@/lib/types";

type Source = { pmid: string } | { text: string; name: string } | { demo: true };

const NAV = ["1 Article", "2 Entités", "3 Prétraitement", "4 Paires", "5 Entrée", "6 Modèle", "7 Prédiction"];

export default function App() {
  const [status, setStatus] = useState({ msg: "", err: false });
  const [busy, setBusy] = useState(false);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [others, setOthers] = useState<ParseResponse["others"]>([]);
  const [index, setIndex] = useState(0);
  const source = useRef<Source | null>(null);

  const [sel, setSel] = useState<string | null>(null);
  const [kOn, setKOn] = useState(true);
  const [K, setK] = useState(4);
  const [threshold, setThreshold] = useState(0.5);

  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [choice, setChoice] = useState<Choice>("zheng");
  const [preds, setPreds] = useState<Predictions | null>(null);
  const [running, setRunning] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);
  const predsRef = useRef<Predictions | null>(null);
  useEffect(() => { predsRef.current = preds; }, [preds]);

  // Which models can run (checked once; the server may still be starting, hence the retry button via reload).
  useEffect(() => {
    getModels()
      .then((m) => {
        setModels(m);
        const ok = (id: string) => m.models.find((x) => x.id === id)?.available;
        setChoice(ok("zheng") && ok("bert") ? "both" : ok("bert") ? "bert" : "zheng");
        setK(m.defaults.K);
        setThreshold(m.defaults.threshold);
      })
      .catch((e: Error) => setModelsError(e.message));
  }, []);

  const runAnalysis = useCallback(async (doc: Doc, msg: string) => {
    setBusy(true);
    setStatus({ msg: "Prétraitement en cours (CoreNLP)…", err: false });
    try {
      const a = await analyze(doc);
      setAnalysis(a);
      setPreds(null);
      setPredError(null);
      setSel((a.pairs.find((p) => p.gold) ?? a.pairs[0])?.key ?? null);
      setStatus({ msg, err: false });
    } catch (e) {
      setStatus({ msg: (e as Error).message, err: true });
    } finally {
      setBusy(false);
    }
  }, []);

  const load = useCallback(async (src: Source, idx = 0) => {
    source.current = src;
    setBusy(true);
    setStatus({ msg: "Lecture de l'article…", err: false });
    try {
      if ("demo" in src) {
        setOthers([]); setIndex(0);
        await runAnalysis(demoDoc(), "Exemple chargé.");
        return;
      }
      const res = "pmid" in src
        ? await parseArticle({ pmid: src.pmid })
        : await parseArticle({ text: src.text, index: idx });
      setOthers(res.others);
      setIndex(res.index);
      const label = "pmid" in src ? `PMID ${src.pmid} chargé depuis PubTator3.` : `« ${src.name} » chargé.`;
      await runAnalysis(res.doc, label);
    } catch (e) {
      setStatus({ msg: (e as Error).message, err: true });
      setBusy(false);
    }
  }, [runAnalysis]);

  const keff = kOn ? K : 1000;

  const run = async () => {
    if (!analysis) return;
    setRunning(true);
    setPredError(null);
    try {
      const res = await predict(analysis.doc, choiceModels(choice), keff, threshold);
      setPreds(res.models);
    } catch (e) {
      setPredError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  // K, threshold and rules do not need the networks again: only /api/decide is called.
  useEffect(() => {
    const current = predsRef.current;
    if (!analysis || !current) return;
    const probs = Object.fromEntries(Object.entries(current).map(([m, r]) => [m, r!.probs]));
    const timer = setTimeout(() => {
      decide(analysis.doc, probs, keff, threshold)
        .then((res) => setPreds((prev) => {
          if (!prev) return prev;
          const next: Predictions = { ...prev };
          for (const [m, d] of Object.entries(res.models)) {
            const old = next[m as keyof Predictions];
            if (old) next[m as keyof Predictions] = { ...old, ...d, probs: old.probs };
          }
          return next;
        }))
        .catch((e: Error) => setPredError(e.message));
    }, 300);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keff, threshold]);

  const pair = useMemo(() => analysis?.pairs.find((p) => p.key === sel), [analysis, sel]);

  return (
    <>
      <ImportHeader
        busy={busy} loaded={Boolean(analysis)} status={status} others={others} index={index}
        onPmid={(pmid) => void load({ pmid })}
        onText={(text, name) => void load({ text, name })}
        onDemo={() => void load({ demo: true })}
        onIndex={(i) => { const s = source.current; if (s && "text" in s) void load(s, i); }}
      />
      <nav className="scroll" aria-label="Étapes">
        {NAV.map((label, i) => <a key={label} href={`#s${i + 1}`}>{label}</a>)}
      </nav>
      <main>
        {!analysis ? (
          <section className="band">
            <div className="wrap">
              <p className="lead">
                Aucun article chargé. Tapez un PMID, déposez un fichier ou chargez l&apos;exemple pour afficher les sept étapes.
              </p>
              {modelsError && (
                <div className="note">
                  Serveur Django injoignable ({modelsError}). Lancez-le avec{" "}
                  <span className="mono">python manage.py runserver --noreload 8000</span> dans <span className="mono">APP/backend</span>.
                </div>
              )}
            </div>
          </section>
        ) : (
          <>
            <ArticleStep a={analysis} />
            <EntitiesStep a={analysis} />
            <PreprocessStep key={`${analysis.doc.pmid}-${analysis.sentences.length}`} a={analysis} />
            <PairsStep a={analysis} sel={sel} onSelect={setSel} kOn={kOn} K={K} setKOn={setKOn} setK={setK} />
            <InputStep a={analysis} pair={pair} filtered={!!pair && kOn && pair.span > K} onSelect={setSel} />
            <ModelStep pair={pair} doc={analysis.doc} />
            <PredictionStep
              a={analysis} models={models} modelsError={modelsError} choice={choice} setChoice={setChoice}
              K={K} kOn={kOn} setK={setK} setKOn={setKOn} threshold={threshold} setThreshold={setThreshold}
              onRun={() => void run()} running={running} error={predError} preds={preds}
            />
          </>
        )}
      </main>
    </>
  );
}
