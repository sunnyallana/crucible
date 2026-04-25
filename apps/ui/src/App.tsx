import { useCallback, useEffect, useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";

import type { DocKind, LoadedDocument, StudioError } from "./types";
import { AuditPackView } from "./components/AuditPackView";
import { PipelineView } from "./components/PipelineView";
import { EvalSetView } from "./components/EvalSetView";
import { DriftDocView } from "./components/DriftDocView";
import { PromotionRuleView } from "./components/PromotionRuleView";

type LoadedEntry = {
  /// Filesystem path the document came from. Doubles as the React key.
  path: string;
  document: LoadedDocument;
};

type LoadState =
  | { status: "idle" }
  | { status: "loading"; path: string }
  | { status: "error"; path: string; error: string };

export default function App() {
  const [loaded, setLoaded] = useState<LoadedEntry[]>([]);
  const [activePath, setActivePath] = useState<string | null>(null);
  const [state, setState] = useState<LoadState>({ status: "idle" });

  const loadDocument = useCallback(async (path: string) => {
    setState({ status: "loading", path });
    try {
      const document = await invoke<LoadedDocument>("read_document", { path });
      setLoaded((prev) => {
        const next = prev.filter((e) => e.path !== path);
        next.push({ path, document });
        return next;
      });
      setActivePath(path);
      setState({ status: "idle" });
    } catch (err) {
      setState({ status: "error", path, error: formatError(err) });
    }
  }, []);

  // VITE_AUTOLOAD: comma-separated list of file paths to open on
  // boot. Useful for `npm run tauri dev` smoke tests.
  useEffect(() => {
    const dev = import.meta.env.VITE_AUTOLOAD;
    if (typeof dev === "string" && dev.length > 0) {
      const paths = dev.split(",").map((s) => s.trim()).filter(Boolean);
      void Promise.allSettled(paths.map((p) => loadDocument(p)));
    }
  }, [loadDocument]);

  const onOpen = useCallback(async () => {
    const picked = await openDialog({
      multiple: false,
      filters: [
        { name: "Crucible document", extensions: ["json", "yaml", "yml"] },
        { name: "Audit pack (JSON)", extensions: ["json"] },
        { name: "Pipeline / eval / drift / model (YAML)", extensions: ["yaml", "yml"] },
      ],
    });
    if (typeof picked === "string") {
      await loadDocument(picked);
    }
  }, [loadDocument]);

  const onClose = useCallback(
    (path: string) => {
      setLoaded((prev) => {
        const next = prev.filter((e) => e.path !== path);
        if (path === activePath) {
          setActivePath(next.length > 0 ? (next[next.length - 1] ?? null).path : null);
        }
        return next;
      });
    },
    [activePath],
  );

  const active = useMemo(
    () => loaded.find((e) => e.path === activePath) ?? null,
    [loaded, activePath],
  );

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-brand">
          <span className="topbar-mark">⚒</span>
          <div>
            <div className="topbar-title">Crucible Studio</div>
            <div className="topbar-sub">Document viewer · v0.1.0</div>
          </div>
        </div>
        <div className="topbar-actions">
          <button className="btn" onClick={onOpen}>
            Open document…
          </button>
        </div>
      </header>

      <div className="layout">
        {loaded.length > 0 && (
          <Sidebar
            entries={loaded}
            activePath={activePath}
            onSelect={setActivePath}
            onClose={onClose}
          />
        )}

        <main className="content">
          {state.status === "loading" && (
            <div className="banner banner-info">Reading {shortPath(state.path)}…</div>
          )}
          {state.status === "error" && (
            <div className="banner banner-error">
              <div className="banner-title">Couldn't read document</div>
              <div className="banner-detail">
                <span className="mono">{shortPath(state.path)}</span> — {state.error}
              </div>
            </div>
          )}
          {!active && state.status !== "loading" && state.status !== "error" && (
            <EmptyState onOpen={onOpen} />
          )}
          {active && <ActiveView entry={active} />}
        </main>
      </div>

      <footer className="footer">
        <span className="mono">crucible.studio/v1</span>
        <span className="footer-sep">·</span>
        <span>Article 11 Annex IV · SR 11-7 · ISO 42001</span>
      </footer>
    </div>
  );
}

function ActiveView({ entry }: { entry: LoadedEntry }) {
  const doc = entry.document;
  switch (doc.kind) {
    case "auditPack":
      return (
        <AuditPackView
          path={entry.path}
          pack={doc.pack}
          signature={doc.signature ?? null}
        />
      );
    case "pipeline":
      return <PipelineView path={entry.path} pipeline={doc.pipeline} />;
    case "evalSet":
      return <EvalSetView path={entry.path} evalSet={doc.evalSet} />;
    case "driftDoc":
      return <DriftDocView path={entry.path} doc={doc.driftDoc} />;
    case "promotionRule":
      return <PromotionRuleView path={entry.path} rule={doc.promotionRule} />;
  }
}

function Sidebar({
  entries,
  activePath,
  onSelect,
  onClose,
}: {
  entries: LoadedEntry[];
  activePath: string | null;
  onSelect: (path: string) => void;
  onClose: (path: string) => void;
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-head">Open documents</div>
      <ul className="sidebar-list">
        {entries.map((e) => (
          <li
            key={e.path}
            className={`sidebar-item${e.path === activePath ? " sidebar-item-active" : ""}`}
          >
            <button className="sidebar-row" onClick={() => onSelect(e.path)}>
              <span className={`sidebar-kind sidebar-kind-${e.document.kind}`}>
                {kindLabel(e.document.kind)}
              </span>
              <span className="sidebar-name">{titleOf(e)}</span>
              <span className="sidebar-path mono">{basename(e.path)}</span>
            </button>
            <button
              className="sidebar-close"
              onClick={() => onClose(e.path)}
              aria-label={`Close ${e.path}`}
              title="Close"
            >
              ✕
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}

function EmptyState({ onOpen }: { onOpen: () => void }) {
  return (
    <div className="empty">
      <div className="empty-card">
        <h1 className="empty-title">No documents open</h1>
        <p className="empty-body">
          Open any Crucible document and the studio renders a typed
          view: signed <strong>audit packs</strong> for regulator
          inspection; <strong>pipeline</strong>, <strong>eval set</strong>,
          {" "}<strong>drift</strong>, and <strong>promotion rule</strong>{" "}
          documents for authoring review. JSON for packs, YAML for the
          rest. The right viewer is picked automatically.
        </p>
        <button className="btn btn-primary" onClick={onOpen}>
          Open document…
        </button>
      </div>
    </div>
  );
}

function titleOf(e: LoadedEntry): string {
  const d = e.document;
  switch (d.kind) {
    case "auditPack":
      return d.pack.modelRef.name;
    case "pipeline":
      return d.pipeline.name;
    case "evalSet":
      return d.evalSet.name;
    case "driftDoc":
      return d.driftDoc.name;
    case "promotionRule":
      return `Rule schema ${d.promotionRule.schemaVersion}`;
  }
}

function kindLabel(k: DocKind): string {
  switch (k) {
    case "auditPack":
      return "PACK";
    case "pipeline":
      return "PIPE";
    case "evalSet":
      return "EVAL";
    case "driftDoc":
      return "DRIFT";
    case "promotionRule":
      return "RULE";
  }
}

function basename(path: string): string {
  const parts = path.split(/[/\\]/);
  return parts[parts.length - 1] ?? path;
}

function shortPath(path: string): string {
  if (path.length <= 60) return path;
  return `…${path.slice(-58)}`;
}

function formatError(err: unknown): string {
  if (typeof err === "string") return err;
  if (err && typeof err === "object" && "message" in err) {
    const e = err as StudioError;
    return e.message ?? `${e.kind} error`;
  }
  return JSON.stringify(err);
}
