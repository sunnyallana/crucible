# Proto

gRPC contracts shared by Rust (`tonic`) and Python (`grpcio`). Lands
with **Phase 1** when the first trainer arrives.

Single source of truth for the Rust ↔ Python boundary — whenever a
contract changes, both sides regenerate. Keeps the boundary from
drifting, which is the single biggest discipline that keeps a
Rust+Python codebase manageable.

Nothing here yet.
