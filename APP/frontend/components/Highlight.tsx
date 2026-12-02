import type { Entity } from "@/lib/types";

/** Text between a and b with every entity wrapped in a <mark> (teal chemicals, coral diseases). */
export default function Highlight({
  text, entities, a, b,
}: { text: string; entities: Entity[]; a: number; b: number }) {
  const parts: React.ReactNode[] = [];
  let i = a;
  for (const e of entities) {
    if (e.start < a || e.end > b || e.start < i) continue;
    parts.push(text.slice(i, e.start));
    parts.push(
      <mark key={e.start} className={e.type === "Chemical" ? "c" : "d"}>
        {text.slice(e.start, e.end)}
        <sub>{e.ids.join("+")}</sub>
      </mark>,
    );
    i = e.end;
  }
  parts.push(text.slice(i, b));
  return <>{parts}</>;
}
