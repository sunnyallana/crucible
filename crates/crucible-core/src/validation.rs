//! Graph-level validation for pipeline documents.
//!
//! Validation here is deliberately structural — nothing that requires
//! knowing what an operator *does*:
//!
//! * schema version matches
//! * node ids are unique and non-empty
//! * edge ids are unique
//! * every edge references a node that exists
//! * the graph has no cycle
//!
//! Operator-config validation (e.g. "this `train.hf.causalLM` needs a
//! `base`") lives with the operator registry, which arrives in Phase 1.
//! Separating the two keeps `crucible-core` free of ML dependencies —
//! the plan (§5) is firm that Python owns training and Rust owns the
//! system.

use std::collections::{HashMap, HashSet};

use thiserror::Error;

use crate::{Pipeline, SCHEMA_VERSION};

/// Errors surfaced by [`validate`]. Formatted for direct CLI display.
#[derive(Debug, Error, PartialEq)]
pub enum ValidationError {
    /// Document declared a schema version this build can't read.
    #[error("schemaVersion {found:?} is not supported (this build reads {expected:?})")]
    SchemaVersion {
        /// Version from the document.
        found: String,
        /// Version this build supports.
        expected: &'static str,
    },

    /// Two or more nodes declared the same id.
    #[error("duplicate node id {id:?}")]
    DuplicateNodeId {
        /// The clashing id.
        id: String,
    },

    /// Two or more edges declared the same id.
    #[error("duplicate edge id {id:?}")]
    DuplicateEdgeId {
        /// The clashing id.
        id: String,
    },

    /// A node declared an empty id.
    #[error("node has empty id")]
    EmptyNodeId,

    /// An edge references a node that doesn't exist.
    #[error("edge {edge:?} references unknown node {node:?}")]
    DanglingEdge {
        /// Edge id.
        edge: String,
        /// The unknown node id referenced.
        node: String,
    },

    /// The graph contains a cycle — one of the nodes named is on it.
    #[error("graph contains a cycle involving node {node:?}")]
    Cycle {
        /// A node participating in the detected cycle.
        node: String,
    },

    /// The pipeline has no nodes. Legal on disk, but we reject it
    /// here so running an empty pipeline is always a nop-on-purpose
    /// rather than an accident.
    #[error("pipeline has no nodes")]
    NoNodes,
}

/// Validate a pipeline document's topology.
///
/// On success, the pipeline is shape-correct — it's still up to the
/// orchestrator to check that each operator's config matches its
/// kind, and up to the runtime to check that datasets and eval sets
/// actually exist.
pub fn validate(pipeline: &Pipeline) -> Result<(), ValidationError> {
    if pipeline.schema_version != SCHEMA_VERSION {
        return Err(ValidationError::SchemaVersion {
            found: pipeline.schema_version.clone(),
            expected: SCHEMA_VERSION,
        });
    }

    if pipeline.nodes.is_empty() {
        return Err(ValidationError::NoNodes);
    }

    // Uniqueness + non-empty id check on nodes.
    let mut node_ids: HashSet<&str> = HashSet::with_capacity(pipeline.nodes.len());
    for node in &pipeline.nodes {
        if node.id.is_empty() {
            return Err(ValidationError::EmptyNodeId);
        }
        if !node_ids.insert(node.id.as_str()) {
            return Err(ValidationError::DuplicateNodeId {
                id: node.id.clone(),
            });
        }
    }

    // Uniqueness of edge ids + existence of referenced nodes.
    let mut edge_ids: HashSet<&str> = HashSet::with_capacity(pipeline.edges.len());
    for edge in &pipeline.edges {
        if !edge_ids.insert(edge.id.as_str()) {
            return Err(ValidationError::DuplicateEdgeId {
                id: edge.id.clone(),
            });
        }
        if !node_ids.contains(edge.from.node.as_str()) {
            return Err(ValidationError::DanglingEdge {
                edge: edge.id.clone(),
                node: edge.from.node.clone(),
            });
        }
        if !node_ids.contains(edge.to.node.as_str()) {
            return Err(ValidationError::DanglingEdge {
                edge: edge.id.clone(),
                node: edge.to.node.clone(),
            });
        }
    }

    // Cycle check via iterative DFS with a small state machine:
    // Unvisited → InProgress → Done. An edge into an InProgress node
    // closes a cycle. Done nodes are safe to revisit from other
    // branches.
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    for edge in &pipeline.edges {
        adj.entry(edge.from.node.as_str())
            .or_default()
            .push(edge.to.node.as_str());
    }

    let mut state: HashMap<&str, DfsState> = pipeline
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), DfsState::Unvisited))
        .collect();

    for root in pipeline.nodes.iter().map(|n| n.id.as_str()) {
        if state[root] != DfsState::Unvisited {
            continue;
        }
        if let Some(cycle_node) = dfs_cycle(root, &adj, &mut state) {
            return Err(ValidationError::Cycle {
                node: cycle_node.to_owned(),
            });
        }
    }

    Ok(())
}

#[derive(Copy, Clone, PartialEq)]
enum DfsState {
    Unvisited,
    InProgress,
    Done,
}

/// Iterative DFS. Returns the id of a node on a detected cycle, or
/// `None` when every reachable-from-`start` node is cycle-free.
fn dfs_cycle<'a>(
    start: &'a str,
    adj: &'a HashMap<&'a str, Vec<&'a str>>,
    state: &mut HashMap<&'a str, DfsState>,
) -> Option<&'a str> {
    // Stack entries are (node, next-neighbor-index). We push a node
    // with index 0 on first visit and pop the entry when we've
    // exhausted its neighbors (then mark it Done). Re-pushing with
    // idx+1 resumes after the child we're about to descend into.
    let mut stack: Vec<(&str, usize)> = vec![(start, 0)];
    state.insert(start, DfsState::InProgress);

    while let Some((node, idx)) = stack.pop() {
        let neighbors: &[&str] = adj.get(node).map(Vec::as_slice).unwrap_or(&[]);
        if idx >= neighbors.len() {
            state.insert(node, DfsState::Done);
            continue;
        }
        stack.push((node, idx + 1));
        let next = neighbors[idx];
        match state.get(next).copied().unwrap_or(DfsState::Unvisited) {
            DfsState::InProgress => return Some(next),
            DfsState::Done => continue,
            DfsState::Unvisited => {
                state.insert(next, DfsState::InProgress);
                stack.push((next, 0));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Edge, Node, PortRef};

    fn node(id: &str) -> Node {
        Node {
            id: id.into(),
            kind: "transform.identity".into(),
            name: None,
            position: None,
            config: serde_json::Value::Null,
        }
    }
    fn edge(id: &str, from: &str, to: &str) -> Edge {
        Edge {
            id: id.into(),
            from: PortRef {
                node: from.into(),
                port: "out".into(),
            },
            to: PortRef {
                node: to.into(),
                port: "in".into(),
            },
        }
    }
    fn pipeline(nodes: Vec<Node>, edges: Vec<Edge>) -> Pipeline {
        Pipeline {
            schema_version: SCHEMA_VERSION.into(),
            id: "test".into(),
            name: "test".into(),
            description: None,
            parameters: vec![],
            triggers: vec![],
            nodes,
            edges,
            metadata: None,
        }
    }

    #[test]
    fn accepts_linear_pipeline() {
        let p = pipeline(
            vec![node("a"), node("b"), node("c")],
            vec![edge("e1", "a", "b"), edge("e2", "b", "c")],
        );
        assert_eq!(validate(&p), Ok(()));
    }

    #[test]
    fn rejects_bad_schema_version() {
        let mut p = pipeline(vec![node("a")], vec![]);
        p.schema_version = "0.9".into();
        assert!(matches!(
            validate(&p),
            Err(ValidationError::SchemaVersion { .. })
        ));
    }

    #[test]
    fn rejects_empty_pipeline() {
        let p = pipeline(vec![], vec![]);
        assert_eq!(validate(&p), Err(ValidationError::NoNodes));
    }

    #[test]
    fn rejects_dangling_edge() {
        let p = pipeline(vec![node("a")], vec![edge("e1", "a", "ghost")]);
        assert!(matches!(
            validate(&p),
            Err(ValidationError::DanglingEdge { .. })
        ));
    }

    #[test]
    fn rejects_duplicate_node_ids() {
        let p = pipeline(vec![node("a"), node("a")], vec![]);
        assert!(matches!(
            validate(&p),
            Err(ValidationError::DuplicateNodeId { .. })
        ));
    }

    #[test]
    fn rejects_cycle() {
        let p = pipeline(
            vec![node("a"), node("b")],
            vec![edge("e1", "a", "b"), edge("e2", "b", "a")],
        );
        assert!(matches!(validate(&p), Err(ValidationError::Cycle { .. })));
    }

    #[test]
    fn accepts_diamond_not_a_cycle() {
        // a → b, a → c, b → d, c → d — not a cycle
        let p = pipeline(
            vec![node("a"), node("b"), node("c"), node("d")],
            vec![
                edge("e1", "a", "b"),
                edge("e2", "a", "c"),
                edge("e3", "b", "d"),
                edge("e4", "c", "d"),
            ],
        );
        assert_eq!(validate(&p), Ok(()));
    }
}
