import type { Doc, Entity } from "./types";

const TITLE = "Lidocaine-induced cardiac arrest in an elderly patient with ventricular arrhythmia.";
const ABSTRACT =
  "A 67-year-old man received 100 mg of intravenous lidocaine for ventricular arrhythmia after surgery. " +
  "Within 5 minutes he developed severe bradycardia followed by cardiac arrest. " +
  "Resuscitation with epinephrine (1 mg) was successful. " +
  "The patient had a history of hypotension (blood pressure 85/50 mmHg) treated with fluids. " +
  "Serum lidocaine levels were elevated (8.2 microg/ml) (normal range 1.5-5). " +
  "We conclude that lidocaine can cause bradycardia and cardiac arrest at therapeutic doses, especially in elderly patients.";

const MENTIONS: [string, Entity["type"], string][] = [
  ["lidocaine", "Chemical", "D008012"],
  ["epinephrine", "Chemical", "D004837"],
  ["ventricular arrhythmia", "Disease", "D001145"],
  ["bradycardia", "Disease", "D001919"],
  ["cardiac arrest", "Disease", "D006323"],
  ["hypotension", "Disease", "D007022"],
];

function findAll(text: string, mention: string): [number, number][] {
  const esc = mention.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(`(?<![A-Za-z0-9])${esc}(?![A-Za-z0-9])`, "gi");
  const out: [number, number][] = [];
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) out.push([m.index, m.index + m[0].length]);
  return out;
}

export function demoDoc(): Doc {
  const text = `${TITLE} ${ABSTRACT}`;
  const entities: Entity[] = [];
  for (const [mention, type, id] of MENTIONS) {
    for (const [start, end] of findAll(text, mention)) {
      entities.push({ start, end, text: text.slice(start, end), type, ids: [id] });
    }
  }
  return {
    pmid: "DEMO",
    title: TITLE,
    abstract: ABSTRACT,
    entities,
    cids: [["D008012", "D001919"], ["D008012", "D006323"]],
    gold: true,
    src: "exemple rédigé pour la démonstration (annotations et relations CID fixées à la main)",
    annot: "demo",
  };
}
