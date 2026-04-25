// React Flow canvas for `.crucible.yaml` pipelines.
//
// Renders nodes as cards with kind + name; edges as labeled arrows
// showing the source/target ports. Performs a simple topological
// layout when node positions aren't supplied — left-to-right by
// graph rank, top-to-bottom within rank. Honors explicit `position`
// hints when present.
//
// For real graph layout (cycles, complex DAGs with many ranks)
// dagre + dagre-d3 would slot in here behind the same shape; the
// simple BFS-rank works fine for the 6-node demo pipelines we ship.

import { useMemo } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
  type Edge as RFEdge,
  type Node as RFNode,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import type { Edge as PipelineEdge, Node as PipelineNode } from "../types";

interface OperatorNodeData extends Record<string, unknown> {
  label: string;
  kind: string;
}

type OperatorNode = RFNode<OperatorNodeData, "operator">;

const NODE_W = 220;
const NODE_H = 64;
const RANK_GAP_X = 70;
const ROW_GAP_Y = 28;

/// Single-card operator node. Shows kind + display name; the
/// orchestrator-relevant config stays in the table (this is graph
/// shape view, not config inspector).
function OperatorNodeBody({ data }: NodeProps<OperatorNode>) {
  return (
    <div className="canvas-node">
      <div className="canvas-node-kind">{data.kind}</div>
      <div className="canvas-node-name">{data.label}</div>
      <Handle type="target" position={Position.Left} />
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

const NODE_TYPES = { operator: OperatorNodeBody };

export function PipelineCanvas({
  nodes,
  edges,
}: {
  nodes: PipelineNode[];
  edges: PipelineEdge[];
}) {
  const { rfNodes, rfEdges } = useMemo(() => layout(nodes, edges), [nodes, edges]);
  return (
    <div className="canvas">
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        nodeTypes={NODE_TYPES}
        fitView
        fitViewOptions={{ padding: 0.2 }}
        proOptions={{ hideAttribution: true }}
        defaultEdgeOptions={{
          type: "smoothstep",
          animated: false,
          style: { strokeWidth: 1.5 },
        }}
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={1.2} />
        <Controls showInteractive={false} />
        <MiniMap pannable zoomable />
      </ReactFlow>
    </div>
  );
}

/// Topological-rank-based layout. Roots (no incoming edges) at rank 0;
/// each downstream node at max(rank(parents)) + 1. Within a rank,
/// nodes are placed top-to-bottom in their original input order.
/// Cycles are handled defensively: nodes that don't reach a stable
/// rank within `nodes.len()` iterations get rank 0 (degenerate but
/// renderable — the underlying pipeline validator rejects cycles
/// before this code ever sees them).
function layout(
  nodes: PipelineNode[],
  edges: PipelineEdge[],
): { rfNodes: OperatorNode[]; rfEdges: RFEdge[] } {
  const idIndex = new Map<string, number>();
  nodes.forEach((n, i) => idIndex.set(n.id, i));

  // Adjacency + indegree for rank computation.
  const indeg = new Map<string, number>();
  const downstream = new Map<string, string[]>();
  for (const n of nodes) {
    indeg.set(n.id, 0);
    downstream.set(n.id, []);
  }
  for (const e of edges) {
    if (!indeg.has(e.from.node) || !indeg.has(e.to.node)) continue;
    indeg.set(e.to.node, (indeg.get(e.to.node) ?? 0) + 1);
    downstream.get(e.from.node)!.push(e.to.node);
  }

  // Kahn's algorithm to compute rank. Bounded iterations defend
  // against impossibly-shaped input even though the upstream
  // pipeline validator rejects cycles.
  const rank = new Map<string, number>();
  const ready: string[] = [];
  for (const n of nodes) {
    if ((indeg.get(n.id) ?? 0) === 0) {
      ready.push(n.id);
      rank.set(n.id, 0);
    }
  }
  let guard = nodes.length + 1;
  while (ready.length > 0 && guard > 0) {
    guard -= 1;
    const id = ready.shift()!;
    const r = rank.get(id) ?? 0;
    for (const next of downstream.get(id) ?? []) {
      const nextRank = Math.max(rank.get(next) ?? 0, r + 1);
      rank.set(next, nextRank);
      const remaining = (indeg.get(next) ?? 0) - 1;
      indeg.set(next, remaining);
      if (remaining === 0) ready.push(next);
    }
  }
  // Anything still missing — rank 0 fallback.
  for (const n of nodes) if (!rank.has(n.id)) rank.set(n.id, 0);

  // Group by rank, preserve insertion order within each.
  const byRank = new Map<number, PipelineNode[]>();
  for (const n of nodes) {
    const r = rank.get(n.id) ?? 0;
    if (!byRank.has(r)) byRank.set(r, []);
    byRank.get(r)!.push(n);
  }

  const rfNodes: OperatorNode[] = nodes.map((n) => {
    if (n.position) {
      return {
        id: n.id,
        type: "operator",
        position: { x: n.position.x, y: n.position.y },
        data: { label: n.name ?? n.id, kind: n.kind },
      };
    }
    const r = rank.get(n.id) ?? 0;
    const peers = byRank.get(r) ?? [];
    const row = peers.indexOf(n);
    const totalH = peers.length * (NODE_H + ROW_GAP_Y) - ROW_GAP_Y;
    const y = row * (NODE_H + ROW_GAP_Y) - totalH / 2;
    const x = r * (NODE_W + RANK_GAP_X);
    return {
      id: n.id,
      type: "operator",
      position: { x, y },
      data: { label: n.name ?? n.id, kind: n.kind },
    };
  });

  const rfEdges: RFEdge[] = edges
    .filter((e) => idIndex.has(e.from.node) && idIndex.has(e.to.node))
    .map((e) => ({
      id: e.id,
      source: e.from.node,
      target: e.to.node,
      label: `${e.from.port} → ${e.to.port}`,
      labelStyle: { fontSize: 10, fontFamily: "var(--mono)" },
      labelBgStyle: { fill: "var(--bg-card)" },
      labelBgPadding: [4, 2] as [number, number],
    }));

  return { rfNodes, rfEdges };
}
