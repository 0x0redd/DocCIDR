import type { Doc } from "./types";

export type MarkedKind = "text" | "chem" | "dis" | "mark-c" | "mark-d";

export interface MarkedSegment {
  t: string;
  k: MarkedKind;
}

/**
 * Port of `marked_text` (APP/backend/cid/bert_model.py): title + " " + abstract, with every mention of the
 * candidate pair wrapped in [CHEM] ... [/CHEM] or [DIS] ... [/DIS]. Overlapping mentions are skipped.
 */
export function markedSegments(doc: Doc, chem: string, dis: string): MarkedSegment[] {
  const text = `${doc.title} ${doc.abstract}`;
  const out: MarkedSegment[] = [];
  let cursor = 0;
  const ents = [...doc.entities].sort((a, b) => a.start - b.start);
  for (const e of ents) {
    if (e.start < cursor) continue;
    let open: string;
    let close: string;
    let kind: MarkedKind;
    let mark: MarkedKind;
    if (e.type === "Chemical" && e.ids.includes(chem)) {
      [open, close, kind, mark] = ["[CHEM]", "[/CHEM]", "chem", "mark-c"];
    } else if (e.type === "Disease" && e.ids.includes(dis)) {
      [open, close, kind, mark] = ["[DIS]", "[/DIS]", "dis", "mark-d"];
    } else {
      continue;
    }
    if (e.start > cursor) out.push({ t: text.slice(cursor, e.start), k: "text" });
    out.push({ t: open, k: mark }, { t: text.slice(e.start, e.end), k: kind }, { t: close, k: mark });
    cursor = e.end;
  }
  if (cursor < text.length) out.push({ t: text.slice(cursor), k: "text" });
  return out;
}

/** Short window of the marked text, starting a little before the first marker and about `max` characters long. */
export function excerpt(segs: MarkedSegment[], max = 340, lead = 70): MarkedSegment[] {
  const first = segs.findIndex((s) => s.k !== "text");
  if (first < 0) return segs.slice(0, 1).map((s) => ({ ...s, t: s.t.slice(0, max) }));
  const out: MarkedSegment[] = [];
  let used = 0;
  for (let i = Math.max(0, first - 1); i < segs.length && used < max; i++) {
    let s = segs[i];
    if (i === first - 1 && s.k === "text" && s.t.length > lead) {
      s = { ...s, t: "… " + s.t.slice(s.t.length - lead) };
    }
    if (used + s.t.length > max) s = { ...s, t: s.t.slice(0, max - used) + (s.k === "text" ? " …" : "") };
    out.push(s);
    used += s.t.length;
  }
  return out;
}
