// Side-by-side comparison of two audit packs.
//
// Use cases: walking a lineage chain (champion vs predecessor),
// validating that a re-emit byte-matches a snapshot, debugging
// which field changed across two runs the operator thought were
// "the same."
//
// Design discipline: rows that differ are highlighted with the
// insufficient-style amber palette — same colour the studio uses
// for "couldn't decide / needs attention" elsewhere. Identical
// rows render plainly. The header reports a summary count of
// changed fields.

import { useMemo } from "react";

import type { AuditPack, AuditSignature } from "../types";

interface PackEntry {
  path: string;
  pack: AuditPack;
  signature: AuditSignature | null;
}

interface Props {
  left: PackEntry;
  right: PackEntry;
  onClose: () => void;
}

export function AuditPackDiff({ left, right, onClose }: Props) {
  const rows = useMemo(() => buildRows(left.pack, right.pack), [left.pack, right.pack]);
  const changed = rows.filter((r) => r.kind === "row" && r.changed).length;

  return (
    <div className="pack">
      <div className="diff-bar">
        <span className="diff-bar-title">Comparing audit packs</span>
        <span className="diff-bar-status">
          {changed === 0
            ? "byte-identical on the typed fields shown"
            : `${changed} field${changed === 1 ? "" : "s"} differ`}
        </span>
        <button className="btn" onClick={onClose}>
          Close compare
        </button>
      </div>

      <div className="diff-grid">
        <div className="diff-pane">
          <div className="diff-pane-head">
            <span>LEFT</span>
            <span className="mono">{basename(left.path)}</span>
            {left.signature && (
              <span className="badge badge-signed">
                signed · {short(left.signature.publicKey)}
              </span>
            )}
          </div>
          <DiffPane rows={rows} side="left" />
        </div>

        <div className="diff-pane">
          <div className="diff-pane-head">
            <span>RIGHT</span>
            <span className="mono">{basename(right.path)}</span>
            {right.signature && (
              <span className="badge badge-signed">
                signed · {short(right.signature.publicKey)}
              </span>
            )}
          </div>
          <DiffPane rows={rows} side="right" />
        </div>
      </div>
    </div>
  );
}

function DiffPane({ rows, side }: { rows: DiffRow[]; side: "left" | "right" }) {
  return (
    <>
      {rows.map((r, i) => {
        if (r.kind === "section") {
          return (
            <div className="diff-section-title" key={`s-${i}`}>
              {r.label}
            </div>
          );
        }
        const value = side === "left" ? r.left : r.right;
        const present = value !== undefined && value !== null && value !== "";
        return (
          <div
            className={`diff-row${r.changed ? " diff-row-changed" : ""}`}
            key={`r-${i}`}
          >
            <span className="diff-row-label">{r.label}</span>
            <span className={`diff-row-value${r.mono ? " mono" : ""}`}>
              {present ? value : <span className="muted">—</span>}
            </span>
          </div>
        );
      })}
    </>
  );
}

interface DiffSectionTitle {
  kind: "section";
  label: string;
}
interface DiffRowEntry {
  kind: "row";
  label: string;
  left: string | undefined;
  right: string | undefined;
  changed: boolean;
  mono: boolean;
}
type DiffRow = DiffSectionTitle | DiffRowEntry;

function buildRows(a: AuditPack, b: AuditPack): DiffRow[] {
  const rows: DiffRow[] = [];

  const sec = (label: string) => rows.push({ kind: "section", label });
  const row = (
    label: string,
    left: string | undefined,
    right: string | undefined,
    mono = false,
  ) => {
    rows.push({
      kind: "row",
      label,
      left,
      right,
      mono,
      changed: (left ?? "") !== (right ?? ""),
    });
  };

  sec("Identity");
  row("Schema", a.schemaVersion, b.schemaVersion, true);
  row("Pack ID", a.packId, b.packId, true);
  row("Created", a.createdAt, b.createdAt, true);

  sec("Model ref");
  row("Name", a.modelRef.name, b.modelRef.name);
  row("Base", a.modelRef.base, b.modelRef.base, true);
  row("Version", a.modelRef.version, b.modelRef.version, true);
  row("Format", a.modelRef.format, b.modelRef.format, true);
  row("Adapter", a.modelRef.adapter, b.modelRef.adapter, true);

  sec("Eval set ref");
  row("ID", a.evalSetRef.id, b.evalSetRef.id, true);
  row("Version", a.evalSetRef.version, b.evalSetRef.version, true);

  sec("Decision");
  row("Outcome", a.promotionDecision.decision, b.promotionDecision.decision);
  row(
    "Reason count",
    String(a.promotionDecision.reasons.length),
    String(b.promotionDecision.reasons.length),
    true,
  );

  if (a.driftTrigger || b.driftTrigger) {
    sec("Drift trigger");
    row(
      "Tripped",
      a.driftTrigger ? String(a.driftTrigger.tripped) : undefined,
      b.driftTrigger ? String(b.driftTrigger.tripped) : undefined,
    );
    row(
      "Signals",
      a.driftTrigger ? String(a.driftTrigger.scores.length) : undefined,
      b.driftTrigger ? String(b.driftTrigger.scores.length) : undefined,
      true,
    );
  }

  if (a.trainingConfig || b.trainingConfig) {
    sec("Training config");
    row("Run ID", a.trainingConfig?.runId, b.trainingConfig?.runId, true);
    row("Base model", a.trainingConfig?.baseModel, b.trainingConfig?.baseModel, true);
    row(
      "Adapter",
      a.trainingConfig
        ? `${a.trainingConfig.adapter.kind}, r=${a.trainingConfig.adapter.r}, α=${a.trainingConfig.adapter.alpha}`
        : undefined,
      b.trainingConfig
        ? `${b.trainingConfig.adapter.kind}, r=${b.trainingConfig.adapter.r}, α=${b.trainingConfig.adapter.alpha}`
        : undefined,
      true,
    );
    row(
      "Total steps",
      a.trainingConfig ? String(a.trainingConfig.totalSteps) : undefined,
      b.trainingConfig ? String(b.trainingConfig.totalSteps) : undefined,
      true,
    );
    row("Model digest", a.trainingConfig?.modelDigest, b.trainingConfig?.modelDigest, true);
    row("Model URI", a.trainingConfig?.modelUri, b.trainingConfig?.modelUri, true);
  }

  if (a.dataProvenance || b.dataProvenance) {
    sec("Data provenance");
    row(
      "Datasets",
      a.dataProvenance ? String(a.dataProvenance.datasets.length) : undefined,
      b.dataProvenance ? String(b.dataProvenance.datasets.length) : undefined,
      true,
    );
  }

  if ((a.promotionHistory?.length ?? 0) + (b.promotionHistory?.length ?? 0) > 0) {
    sec("Lineage");
    row(
      "Chain length",
      String(a.promotionHistory?.length ?? 0),
      String(b.promotionHistory?.length ?? 0),
      true,
    );
    const aLast = a.promotionHistory?.[a.promotionHistory.length - 1];
    const bLast = b.promotionHistory?.[b.promotionHistory.length - 1];
    row("Most recent ancestor", aLast?.packId, bLast?.packId, true);
  }

  if (a.revertInstructions || b.revertInstructions) {
    sec("Rollback");
    row(
      "Previous champion",
      a.revertInstructions?.previousChampionPackId,
      b.revertInstructions?.previousChampionPackId,
      true,
    );
    row(
      "Previous digest",
      a.revertInstructions?.previousChampionDigest,
      b.revertInstructions?.previousChampionDigest,
      true,
    );
  }

  return rows;
}

function basename(path: string): string {
  const parts = path.split(/[/\\]/);
  return parts[parts.length - 1] ?? path;
}

function short(hex: string): string {
  if (hex.length <= 16) return hex;
  return `${hex.slice(0, 8)}…${hex.slice(-4)}`;
}
