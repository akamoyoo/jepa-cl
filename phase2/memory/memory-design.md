<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Continuous memory proposal

Keep recent messages in the reader. Compress older context incrementally.
This proposal preceded the [KV prototype](engine3_design.md).

## Residual state

Update four banks every 512 tokens. Each bank holds 128 or 256 slots of width 1,024.
A two-layer Transformer reads the old slots and new features.
Mix information across banks. Produce 256 virtual tokens per bank at layer 24.
Feed the prefix to layers 25 through 52.

Train on cached features from up to 15 blocks back.
Then match a teacher with 4,096 raw tokens of history.
Compare correct, unrelated and empty state.
Check centered cosine similarity over 40 updates for collapse.

## Sensory budget

Reserve at most 15 to 20 percent of the raw window for vision.
Refresh near-duplicate frames in place. Keep the newest view intact.
Reduce older frames to eight vectors, then one or two.
Test quiet intervals as well as active scenes.
Missed events may disappear once the raw buffer expires.
These allocation rules remain proposals.
