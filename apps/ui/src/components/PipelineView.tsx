import type { Pipeline, Trigger } from "../types";
import { PipelineCanvas } from "./PipelineCanvas";

export function PipelineView({ path, pipeline }: { path: string; pipeline: Pipeline }) {
  return (
    <div className="pack">
      <DocHeader
        eyebrow={`Pipeline · ${pipeline.schemaVersion}`}
        title={pipeline.name}
        meta={[pipeline.id]}
        path={path}
        rightBadge={
          <span className="badge badge-doc">
            {pipeline.nodes.length} nodes · {pipeline.edges?.length ?? 0} edges
          </span>
        }
      />

      {pipeline.description && (
        <Section title="Description">
          <p className="prose">{pipeline.description}</p>
        </Section>
      )}

      {pipeline.parameters && pipeline.parameters.length > 0 && (
        <Section title="Parameters" subtitle="Resolved at run time from the run context">
          <table className="grid">
            <thead>
              <tr>
                <th>Name</th>
                <th>Type</th>
                <th>Required</th>
                <th>Default</th>
                <th>Description</th>
              </tr>
            </thead>
            <tbody>
              {pipeline.parameters.map((p) => (
                <tr key={p.name}>
                  <td className="mono">{p.name}</td>
                  <td className="mono">{p.type}</td>
                  <td>{p.required ? "yes" : <span className="muted">no</span>}</td>
                  <td className="mono">
                    {p.default !== undefined ? JSON.stringify(p.default) : <span className="muted">—</span>}
                  </td>
                  <td>{p.description ?? <span className="muted">—</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Section>
      )}

      {pipeline.triggers && pipeline.triggers.length > 0 && (
        <Section title="Triggers" subtitle="What fires the pipeline without a human clicking Run">
          <div className="trigger-list">
            {pipeline.triggers.map((t, i) => (
              <TriggerRow key={i} trigger={t} />
            ))}
          </div>
        </Section>
      )}

      <Section
        title="Graph"
        subtitle="Topologically ranked left-to-right; explicit positions honored when present"
      >
        <PipelineCanvas nodes={pipeline.nodes} edges={pipeline.edges ?? []} />
      </Section>

      <Section title="Nodes" subtitle="Operator instances + their config — table view">
        <table className="grid">
          <thead>
            <tr>
              <th>ID</th>
              <th>Kind</th>
              <th>Name</th>
              <th>Config (excerpt)</th>
            </tr>
          </thead>
          <tbody>
            {pipeline.nodes.map((n) => (
              <tr key={n.id}>
                <td className="mono">{n.id}</td>
                <td className="mono">{n.kind}</td>
                <td>{n.name ?? <span className="muted">—</span>}</td>
                <td className="mono excerpt">
                  {n.config !== undefined && n.config !== null ? (
                    JSON.stringify(n.config).slice(0, 80)
                  ) : (
                    <span className="muted">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
    </div>
  );
}

function TriggerRow({ trigger }: { trigger: Trigger }) {
  switch (trigger.kind) {
    case "cron":
      return (
        <div className="trigger">
          <span className="trigger-kind">cron</span>
          <code className="cmd">{trigger.cron}</code>
        </div>
      );
    case "driftSignal":
      return (
        <div className="trigger">
          <span className="trigger-kind">drift</span>
          <div className="trigger-body">
            <span className="mono">{trigger.signal}</span> on{" "}
            <span className="mono">{trigger.dataset}</span> · threshold{" "}
            <span className="mono">{trigger.threshold}</span> · window{" "}
            <span className="mono">{trigger.window}</span>
            {trigger.cooldown && (
              <>
                {" "}· cooldown <span className="mono">{trigger.cooldown}</span>
              </>
            )}
          </div>
        </div>
      );
    case "manual":
      return (
        <div className="trigger">
          <span className="trigger-kind">manual</span>
          <span className="muted">human-initiated only</span>
        </div>
      );
    case "webhook":
      return (
        <div className="trigger">
          <span className="trigger-kind">webhook</span>
          <code className="cmd">{trigger.url}</code>
        </div>
      );
  }
}

// ---------------------------------------------------------------------------
// Shared bits — exported so the other viewers can reuse them
// ---------------------------------------------------------------------------

export function DocHeader({
  eyebrow,
  title,
  meta,
  path,
  rightBadge,
}: {
  eyebrow: string;
  title: string;
  meta?: string[];
  path: string;
  rightBadge?: React.ReactNode;
}) {
  return (
    <header className="pack-head">
      <div>
        <div className="pack-eyebrow">{eyebrow}</div>
        <h1 className="pack-title">{title}</h1>
        {meta && meta.length > 0 && (
          <div className="pack-meta">
            {meta.map((m, i) => (
              <span key={i}>
                {i > 0 && <span className="dot">·</span>}
                <span className={i === 0 ? "" : "mono"}>{m}</span>
              </span>
            ))}
          </div>
        )}
      </div>
      {rightBadge && <div className="pack-status">{rightBadge}</div>}
      <div className="pack-path mono">{path}</div>
    </header>
  );
}

export function Section({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="section">
      <header className="section-head">
        <h2 className="section-title">{title}</h2>
        {subtitle && <div className="section-subtitle">{subtitle}</div>}
      </header>
      <div className="section-body">{children}</div>
    </section>
  );
}
