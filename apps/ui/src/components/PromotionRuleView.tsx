import type { Action, PromotionRule } from "../types";
import { DocHeader, Section } from "./PipelineView";

export function PromotionRuleView({
  path,
  rule,
}: {
  path: string;
  rule: PromotionRule;
}) {
  const beats = rule.mustBeatOn ?? [];
  const guards = rule.mustNotRegressOn ?? [];
  return (
    <div className="pack">
      <DocHeader
        eyebrow={`Promotion rule · ${rule.schemaVersion}`}
        title="Champion → challenger contract"
        meta={[`min eval size ${rule.minEvalSize}`]}
        path={path}
        rightBadge={
          <span className="badge badge-doc">
            {beats.length} must-beat · {guards.length} guardrails
          </span>
        }
      />

      <Section
        title="Must-beat"
        subtitle="Challenger must pass each of these. Confidence is the lower bound of a paired-bootstrap CI on the per-golden score difference."
      >
        {beats.length === 0 ? (
          <p className="muted">No must-beat checks declared.</p>
        ) : (
          <table className="grid">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Δ</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>
              {beats.map((b, i) => (
                <tr key={i}>
                  <td className="mono">{b.metric}</td>
                  <td className="mono">{b.delta}</td>
                  <td className="mono">{b.confidence}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <Section
        title="Must-not-regress"
        subtitle="Guardrails — point comparison on the mean. Even when must-beat passes, a guardrail trip rejects."
      >
        {guards.length === 0 ? (
          <p className="muted">No guardrails declared.</p>
        ) : (
          <table className="grid">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Tolerance</th>
              </tr>
            </thead>
            <tbody>
              {guards.map((g, i) => (
                <tr key={i}>
                  <td className="mono">{g.metric}</td>
                  <td className="mono">{g.tolerance}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <Section
        title="Outcome routing"
        subtitle="What the orchestrator does on each terminal decision."
      >
        <div className="kv">
          <span className="kv-label">On promote</span>
          <span className="kv-value mono">{describeAction(rule.onWin)}</span>
        </div>
        <div className="kv">
          <span className="kv-label">On reject</span>
          <span className="kv-value mono">{describeAction(rule.onLose)}</span>
        </div>
      </Section>
    </div>
  );
}

function describeAction(a: Action): string {
  switch (a.action) {
    case "promote":
      return "swap challenger in (blue/green alias)";
    case "reject":
      return "drop the challenger, keep current champion";
    case "queueForReview":
      return "queue for human approver";
    case "notify":
      return `notify channel ${a.channel}`;
  }
}
