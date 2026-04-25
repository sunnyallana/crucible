# Apps

Desktop and web frontends.

## Shipped

- **`ui/`** — Crucible Studio (Tauri 2 + Vite + React + TypeScript).
  Read-only viewers for all five Crucible document types: audit
  pack, pipeline, eval set, drift document, promotion rule.
  Multi-document sidebar; auto-detection by content sniffing.
  See `ui/README.md`.

## Planned

The `PLAN.md` §12 layout calls for a richer canvas (React Flow
pipeline designer + property inspector + eval workbench). The
read-only viewer matrix shipped today gives a regulated-industry
buyer a credible review tool; editing surfaces follow.

Next sessions:
- **Editing forms** — schema-driven from `schemas/*.json`. One
  doc type's form lands the pattern for the rest.
- **React Flow canvas** for `.crucible.yaml` pipeline graphs.
  Tables today; canvas is the Phase 3 capstone.
- **Eval workbench** — golden diff view, score histograms,
  judge-output inspection.
- **Audit-pack diff** — compare two packs (e.g. across a lineage
  chain) side by side.
