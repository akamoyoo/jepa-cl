<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Compressed KV integration

A PyTorch worker writes state. The llama.cpp engine reads it.
rt31 tested this interface. The reported rt40 long runs did not use MEM.

## File protocol

1. Start the worker in a fresh directory. Wait for `sys.txt` and `READY`.
2. The engine writes about 2,048 token IDs to `seg_N.ids`. It signals `seg_N.ids.done`.
3. At 4:1 compression the writer produces 512 slots. It writes changed blocks to `state_N.kv` and the block index to `state_N.json`.
4. Read four int32 fields for slots, global layers, width and cumulative raw tokens. K and V each use float16 arrays of shape `[13, slots, 256]`.
5. Allocate placeholder cells beyond the sliding window. Replace the global KV rows and restore the sequence.

## Aging

Level L holds up to `CAP * 2^L` blocks. CAP defaults to two.
Overflow merges adjacent slots in the oldest block and promotes it.
Blocks past level six expire by default.
Repeating a slot c times adds the same attention mass as a log(c) score bias.
Count expansion increases physical storage.

## Portability

Reorder keys into the paired GGUF layout before injection.
Key cosine similarity reached 0.997 to 0.999.
First tokens matched on 17 of 24 probes.
Correct answers fell to 7/8, 4/8, 3/8 and 1/8 at zero, three, four and five merges.
Check the layout before attributing errors to the writer.
