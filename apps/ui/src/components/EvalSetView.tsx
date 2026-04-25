import type { EvalSet, Metric } from "../types";
import { DocHeader, Section } from "./PipelineView";

export function EvalSetView({ path, evalSet }: { path: string; evalSet: EvalSet }) {
  const metricCount = Object.keys(evalSet.metrics).length;
  return (
    <div className="pack">
      <DocHeader
        eyebrow={`Eval set · ${evalSet.schemaVersion}`}
        title={evalSet.name}
        meta={[evalSet.id]}
        path={path}
        rightBadge={
          <span className="badge badge-doc">
            {evalSet.goldens.length} goldens · {metricCount} metrics
          </span>
        }
      />

      {evalSet.description && (
        <Section title="Description">
          <p className="prose">{evalSet.description}</p>
        </Section>
      )}

      <Section
        title="Metrics"
        subtitle="The catalog goldens reference. Each ships with its own scoring contract."
      >
        <div className="metric-list">
          {Object.entries(evalSet.metrics).map(([id, m]) => (
            <MetricRow key={id} id={id} metric={m} />
          ))}
        </div>
      </Section>

      <Section title="Goldens" subtitle="Test cases. Order is presentation-only.">
        <table className="grid">
          <thead>
            <tr>
              <th>ID</th>
              <th>Input (excerpt)</th>
              <th>Expected (excerpt)</th>
              <th>Metrics</th>
            </tr>
          </thead>
          <tbody>
            {evalSet.goldens.map((g) => (
              <tr key={g.id}>
                <td className="mono">{g.id}</td>
                <td className="mono excerpt">{excerpt(g.input)}</td>
                <td className="mono excerpt">{excerpt(g.expected)}</td>
                <td className="mono">
                  {g.metrics && g.metrics.length > 0 ? (
                    g.metrics.join(", ")
                  ) : (
                    <span className="muted">all</span>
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

function MetricRow({ id, metric }: { id: string; metric: Metric }) {
  const supported = ["exactMatch", "setMembership", "regex", "toolCallMatch", "rouge", "bleu"];
  const isSupported = supported.includes(metric.kind);
  return (
    <div className="metric">
      <div className="metric-head">
        <span className="metric-id mono">{id}</span>
        <span className={`badge ${isSupported ? "badge-signed" : "badge-unsigned"}`}>
          {metric.kind}
          {!isSupported && " · unimplemented"}
        </span>
      </div>
      <div className="metric-body">{metricSummary(metric)}</div>
    </div>
  );
}

function metricSummary(m: Metric): React.ReactNode {
  switch (m.kind) {
    case "exactMatch":
      return (
        <KV label="Field" value={m.on} mono extra={m.caseInsensitive ? "case-insensitive" : undefined} />
      );
    case "setMembership":
      return <KV label="Field" value={m.on} mono />;
    case "regex":
      return (
        <>
          <KV label="Field" value={m.on} mono />
          <KV label="Pattern" value={m.pattern} mono />
        </>
      );
    case "embeddingSimilarity":
      return (
        <>
          <KV label="Field" value={m.on} mono />
          <KV label="Threshold" value={m.threshold.toString()} mono />
        </>
      );
    case "llmJudge":
      return (
        <>
          <KV label="Rubric" value={m.rubric} mono />
          {m.scale && <KV label="Scale" value={m.scale} mono />}
          {m.threshold !== undefined && (
            <KV label="Threshold" value={m.threshold.toString()} mono />
          )}
        </>
      );
    case "rouge":
      return (
        <>
          <KV label="Variant" value={m.variant} mono />
          {m.on && <KV label="Field" value={m.on} mono />}
          <KV label="Threshold" value={m.threshold.toString()} mono />
        </>
      );
    case "bleu":
      return (
        <>
          {m.on && <KV label="Field" value={m.on} mono />}
          <KV label="Threshold" value={m.threshold.toString()} mono />
        </>
      );
    case "bertScore":
      return <KV label="Threshold" value={m.threshold.toString()} mono />;
    case "toolCallMatch":
      return (
        <KV
          label="Args check"
          value={m.matchArgs ? "name + args" : "name only"}
        />
      );
  }
}

function KV({
  label,
  value,
  mono,
  extra,
}: {
  label: string;
  value: string;
  mono?: boolean;
  extra?: string;
}) {
  return (
    <div className="kv">
      <span className="kv-label">{label}</span>
      <span className={`kv-value${mono ? " mono" : ""}`}>
        {value}
        {extra && <span className="muted"> · {extra}</span>}
      </span>
    </div>
  );
}

function excerpt(v: unknown): string {
  const s = typeof v === "string" ? v : JSON.stringify(v);
  if (s.length <= 80) return s;
  return s.slice(0, 77) + "…";
}
