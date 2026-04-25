import type { DriftDoc, DriftSignal } from "../types";
import { DocHeader, Section } from "./PipelineView";

export function DriftDocView({ path, doc }: { path: string; doc: DriftDoc }) {
  return (
    <div className="pack">
      <DocHeader
        eyebrow={`Drift document · ${doc.schemaVersion}`}
        title={doc.name}
        meta={[doc.id]}
        path={path}
        rightBadge={
          <span className="badge badge-doc">{doc.signals.length} signals</span>
        }
      />

      {doc.description && (
        <Section title="Description">
          <p className="prose">{doc.description}</p>
        </Section>
      )}

      <Section
        title="Signals"
        subtitle="Each signal has its own kernel + threshold. A signal trips when its computed value exceeds the threshold."
      >
        <table className="grid">
          <thead>
            <tr>
              <th>ID</th>
              <th>Kind</th>
              <th>Dataset</th>
              <th>Threshold</th>
              <th>Window</th>
              <th>Cooldown</th>
              <th>Params</th>
            </tr>
          </thead>
          <tbody>
            {doc.signals.map((s) => (
              <tr key={s.id}>
                <td className="mono">{s.id}</td>
                <td className="mono">{s.kind}</td>
                <td className="mono">{s.dataset}</td>
                <td className="mono">{s.threshold.toFixed(4)}</td>
                <td className="mono">{s.window ?? <span className="muted">—</span>}</td>
                <td className="mono">{s.cooldown ?? <span className="muted">—</span>}</td>
                <td className="mono">{params(s)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
    </div>
  );
}

function params(s: DriftSignal): React.ReactNode {
  switch (s.kind) {
    case "embeddingMmd":
      return s.bandwidth !== undefined ? (
        `bandwidth=${s.bandwidth}`
      ) : (
        <span className="muted">median heuristic</span>
      );
    case "evalScorePsi":
      return `bins=${s.bins}`;
    case "nullRate":
    case "feedbackScore":
      return <span className="muted">—</span>;
  }
}
