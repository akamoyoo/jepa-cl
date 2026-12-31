<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Engine milestones

## Shared context

The INT4 model fit on one device. Two KV heads per layer kept the cache small.
Early text summaries lost details. rt31 connected a learned KV writer.
The two-branch playback test stopped on all five interruptions.
Median stop time was 1.05 s. Reply latency was 2.11 s.

## Single stream

rt40 puts reasoning, speech and tool calls on one stream.
New input can interrupt generation. Playback acknowledgments preserve the played prefix.
A reasoning block can close a turn without speech.

The 6,200-token budget left gaps after eviction. Repetition rose as pruning began.
At 32,768 total and 16,384 recent tokens, sft5 completed 11 scenarios without eviction.
This result does not explain later training regressions.

## Timed input

rt40k batches observations by tick. A 16-vector frame can shrink to two vectors after 30 seconds.
rt40u returns a receipt for blocked calls. rt40z accepts full demonstrations.
rt40zb pairs calls and results by ID. rt40zc adds an input clock and clip reset.
The CPU mock checks 1,000 ticks. Live throughput remains unmeasured.
