import type {
  Analysis, Decisions, Doc, ModelId, ModelsResponse, ParseResponse, Predictions,
} from "./types";

async function post<T>(path: string, body: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Serveur Django injoignable. Lancez : python manage.py runserver --noreload 8000");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error ?? `Erreur ${res.status}`);
  return data as T;
}

export async function getModels(): Promise<ModelsResponse> {
  const res = await fetch("/api/models");
  if (!res.ok) throw new Error(`Erreur ${res.status}`);
  return res.json();
}

export const parseArticle = (input: { pmid?: string; text?: string; index?: number }) =>
  post<ParseResponse>("/api/articles/parse", input);

export const analyze = (doc: Doc) => post<Analysis>("/api/analyze", { doc });

export const predict = (doc: Doc, models: ModelId[], K: number, threshold: number) =>
  post<{ models: Predictions }>("/api/predict", {
    doc, model: models.length === 2 ? "both" : models[0], K, threshold,
  });

export const decide = (
  doc: Doc, probs: Record<string, Record<string, number>>, K: number, threshold: number,
) => post<{ models: Record<string, Decisions> }>("/api/decide", { doc, probs, K, threshold });
