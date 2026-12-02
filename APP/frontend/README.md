# Frontend

Next.js (App Router, TypeScript) UI for the CID classifier. See [`../README.md`](../README.md) for the full setup.

```powershell
npm install
npm run dev        # http://localhost:3000, /api/* is proxied to the Django API (CID_API_URL, default http://127.0.0.1:8000)
npm run build
```

- `components/steps/` : the seven step components (Article, Entities, Preprocess, Pairs, Input, Model, Prediction)
- `components/ImportHeader.tsx` : PMID, file, paste and demo input
- `lib/api.ts`, `lib/types.ts` : typed client of the Django endpoints
- `app/globals.css` : design tokens ported from `../Pipeline CID PubMed.html`
