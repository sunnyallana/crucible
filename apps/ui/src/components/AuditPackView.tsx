import { useCallback, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";

import type {
  AuditPack,
  AuditSignature,
  DriftScore,
  LoadedDocument,
  PromotionDecision,
  Reason,
} from "../types";
import { AuditPackDiff } from "./AuditPackDiff";

interface Props {
  path: string;
  pack: AuditPack;
  signature: AuditSignature | null;
}

interface CompareTarget {
  path: string;
  pack: AuditPack;
  signature: AuditSignature | null;
}

export function AuditPackView({ path, pack, signature }: Props) {
  const [compare, setCompare] = useState<CompareTarget | null>(null);
  const [error, setError] = useState<string | null>(null);

  const onCompare = useCallback(async () => {
    setError(null);
    const picked = await openDialog({
      multiple: false,
      filters: [{ name: "Audit pack", extensions: ["json"] }],
    });
    if (typeof picked !== "string") return;
    try {
      const doc = await invoke<LoadedDocument>("read_document", { path: picked });
      if (doc.kind !== "auditPack") {
        setError(`Picked file isn't an audit pack — got ${doc.kind}`);
        return;
      }
      setCompare({ path: picked, pack: doc.pack, signature: doc.signature ?? null });
    } catch (err) {
      setError(formatErr(err));
    }
  }, []);

  if (compare) {
    return (
      <AuditPackDiff
        left={{ path, pack, signature }}
        right={compare}
        onClose={() => setCompare(null)}
      />
    );
  }

  return (
    <div className="pack">
      <PackHeader
        pack={pack}
        signature={signature}
        path={path}
        onCompare={onCompare}
      />
      {error && (
        <div className="banner banner-error">
          <div className="banner-detail">{error}</div>
        </div>
      )}

      <div className="pack-grid">
        <Section title="Model">
          <KV label="Name" value={pack.modelRef.name} />
          <KV label="Base" value={pack.modelRef.base} mono />
          <KV label="Version" value={pack.modelRef.version} mono />
          <KV label="Format" value={pack.modelRef.format} mono />
          {pack.modelRef.adapter && (
            <KV label="Adapter" value={pack.modelRef.adapter} mono />
          )}
        </Section>

        <Section title="Eval set">
          <KV label="ID" value={pack.evalSetRef.id} mono />
          <KV label="Version" value={pack.evalSetRef.version} mono />
        </Section>
      </div>

      <PromotionSection decision={pack.promotionDecision} />

      {pack.driftTrigger && <DriftSection drift={pack.driftTrigger} />}

      {pack.dataProvenance && pack.dataProvenance.datasets.length > 0 && (
        <Section title="Data provenance" subtitle="Article 11 Annex IV — data and data governance">
          {pack.dataProvenance.datasets.map((ds, i) => (
            <div className="dataset" key={i}>
              <div className="dataset-head">
                <span className="dataset-id">{ds.id}</span>
                <span className="dataset-version mono">{ds.version}</span>
              </div>
              <KV label="Content digest" value={ds.contentDigest} mono />
              <KV label="Sample count" value={ds.sampleCount.toLocaleString()} mono />
              <KV label="Captured" value={ds.capturedAt} mono />
              {ds.consentBasis && <KV label="Consent" value={ds.consentBasis} />}
              {ds.redactedFields && ds.redactedFields.length > 0 && (
                <KV
                  label="Redacted fields"
                  value={ds.redactedFields.join(", ")}
                  mono
                />
              )}
            </div>
          ))}
        </Section>
      )}

      {pack.trainingConfig && (
        <Section
          title="Training config"
          subtitle="Article 11 Annex IV — training process; deterministic record"
        >
          <KV label="Run ID" value={pack.trainingConfig.runId} mono />
          <KV label="Base model" value={pack.trainingConfig.baseModel} mono />
          <KV
            label="Adapter"
            value={`${pack.trainingConfig.adapter.kind}, r=${pack.trainingConfig.adapter.r}, α=${pack.trainingConfig.adapter.alpha}`}
            mono
          />
          <KV label="Epochs" value={String(pack.trainingConfig.epochs)} />
          <KV label="Batch size" value={String(pack.trainingConfig.batchSize)} />
          <KV label="Total steps" value={pack.trainingConfig.totalSteps.toLocaleString()} />
          <KV label="Seed material" value={pack.trainingConfig.seedMaterial} mono />
          <KV label="Model digest" value={pack.trainingConfig.modelDigest} mono />
          <KV label="Model URI" value={pack.trainingConfig.modelUri} mono />
        </Section>
      )}

      {pack.promotionHistory && pack.promotionHistory.length > 0 && (
        <Section title="Change history" subtitle="Newest-first lineage chain">
          <table className="history">
            <thead>
              <tr>
                <th>Pack ID</th>
                <th>Decision</th>
                <th>Created</th>
                <th>Model digest</th>
              </tr>
            </thead>
            <tbody>
              {[...pack.promotionHistory].reverse().map((entry, i) => (
                <tr key={i}>
                  <td className="mono">{entry.packId}</td>
                  <td>
                    <DecisionBadge decision={entry.decision} />
                  </td>
                  <td className="mono">{entry.createdAt}</td>
                  <td className="mono">
                    {entry.modelDigest ?? <span className="muted">—</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Section>
      )}

      {pack.revertInstructions && (
        <Section title="Rollback runbook" subtitle="Carried in the pack so the auditor sees it existed at promotion time">
          <KV
            label="Previous champion"
            value={pack.revertInstructions.previousChampionPackId}
            mono
          />
          <KV
            label="Previous URI"
            value={pack.revertInstructions.previousChampionModelUri}
            mono
          />
          <KV
            label="Previous digest"
            value={pack.revertInstructions.previousChampionDigest}
            mono
          />
          <div className="kv">
            <span className="kv-label">Alias swap</span>
            <code className="cmd">{pack.revertInstructions.aliasSwapCommand}</code>
          </div>
          {pack.revertInstructions.notes && (
            <KV label="Notes" value={pack.revertInstructions.notes} />
          )}
        </Section>
      )}
    </div>
  );
}

function PackHeader({
  pack,
  signature,
  path,
  onCompare,
}: {
  pack: AuditPack;
  signature: AuditSignature | null;
  path: string;
  onCompare?: () => void;
}) {
  const decision = pack.promotionDecision.decision;
  const decisionLabel =
    decision === "promote"
      ? "Promoted"
      : decision === "reject"
        ? "Rejected"
        : "Needs review";

  return (
    <header className="pack-head">
      <div>
        <div className="pack-eyebrow">Audit pack · {pack.schemaVersion}</div>
        <h1 className="pack-title">{pack.modelRef.name}</h1>
        <div className="pack-meta">
          <span>{pack.createdAt}</span>
          <span className="dot">·</span>
          <span className="mono">{pack.packId}</span>
        </div>
      </div>
      <div className="pack-status">
        <span className={`badge badge-${decision}`}>{decisionLabel}</span>
        <SignatureBadge signature={signature} />
        {onCompare && (
          <button className="btn" onClick={onCompare}>
            Compare with…
          </button>
        )}
      </div>
      <div className="pack-path mono">{path}</div>
    </header>
  );
}

function formatErr(err: unknown): string {
  if (typeof err === "string") return err;
  if (err && typeof err === "object" && "message" in err) {
    const e = err as { kind?: string; message?: string };
    return e.message ?? `${e.kind ?? "error"}`;
  }
  return JSON.stringify(err);
}

function SignatureBadge({ signature }: { signature: AuditSignature | null }) {
  if (!signature) {
    return <span className="badge badge-unsigned">Unsigned</span>;
  }
  return (
    <span className="badge badge-signed" title={signature.digest}>
      Signed · {signature.algorithm} · {short(signature.publicKey)}
    </span>
  );
}

function PromotionSection({ decision }: { decision: PromotionDecision }) {
  return (
    <Section
      title="Promotion decision"
      subtitle="Reasons accumulated for every check the rule defined"
    >
      <div className="reasons">
        {decision.reasons.map((r, i) => (
          <ReasonRow key={i} reason={r} />
        ))}
      </div>
    </Section>
  );
}

function ReasonRow({ reason }: { reason: Reason }) {
  const outcomeClass =
    reason.outcome === "passed"
      ? "outcome-pass"
      : reason.outcome === "failed"
        ? "outcome-fail"
        : "outcome-insf";
  const checkLabel =
    reason.check.kind === "mustBeat"
      ? `must-beat δ=${reason.check.delta} @ CI ${reason.check.confidence}`
      : reason.check.kind === "mustNotRegress"
        ? `must-not-regress tol=${reason.check.tolerance}`
        : `min-eval-size ${reason.check.required}`;
  return (
    <div className="reason">
      <span className={`outcome ${outcomeClass}`}>{labelFor(reason.outcome)}</span>
      <div className="reason-body">
        <div className="reason-meta">
          {reason.metric && <span className="mono">{reason.metric}</span>}
          <span className="muted">·</span>
          <span className="muted">{checkLabel}</span>
        </div>
        <div className="reason-detail">{reason.detail}</div>
      </div>
    </div>
  );
}

function DriftSection({ drift }: { drift: { scores: DriftScore[]; tripped: boolean; insufficient: boolean } }) {
  return (
    <Section
      title="Drift trigger"
      subtitle={
        drift.tripped
          ? "At least one signal tripped"
          : drift.insufficient
            ? "Insufficient data on some signal"
            : "All signals within bounds"
      }
    >
      <table className="signals">
        <thead>
          <tr>
            <th>Signal</th>
            <th>Kind</th>
            <th>Value</th>
            <th>Threshold</th>
            <th>Outcome</th>
          </tr>
        </thead>
        <tbody>
          {drift.scores.map((s, i) => (
            <tr key={i}>
              <td className="mono">{s.signalId}</td>
              <td className="mono">{s.kindLabel}</td>
              <td className="mono">{s.value !== undefined ? s.value.toFixed(4) : "—"}</td>
              <td className="mono">{s.threshold.toFixed(4)}</td>
              <td>
                <span className={`outcome outcome-${s.outcome === "ok" ? "pass" : s.outcome === "tripped" ? "fail" : "insf"}`}>
                  {s.outcome === "ok" ? "OK" : s.outcome === "tripped" ? "TRIP" : "INSF"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  );
}

function Section({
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

function KV({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="kv">
      <span className="kv-label">{label}</span>
      <span className={`kv-value${mono ? " mono" : ""}`}>{value}</span>
    </div>
  );
}

function DecisionBadge({ decision }: { decision: string }) {
  return <span className={`badge badge-${decision}`}>{labelForDecision(decision)}</span>;
}

function labelForDecision(decision: string): string {
  switch (decision) {
    case "promote":
      return "Promoted";
    case "reject":
      return "Rejected";
    case "needsReview":
      return "Needs review";
    default:
      return decision;
  }
}

function labelFor(outcome: string): string {
  switch (outcome) {
    case "passed":
      return "PASS";
    case "failed":
      return "FAIL";
    case "insufficient":
      return "INSF";
    default:
      return outcome.toUpperCase();
  }
}

function short(hex: string): string {
  if (hex.length <= 16) return hex;
  return `${hex.slice(0, 8)}…${hex.slice(-4)}`;
}
