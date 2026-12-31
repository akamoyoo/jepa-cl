<!-- In the original runs these model-facing strings were Chinese; they are translated here, so this file documents the architecture and is not byte-compatible with the trained adapters. -->

# Temporary controls and removal tests

A control should leave a measurable event. Review triggering cases, correct the demonstration if needed and train on the desired behavior. Repeat the same scenarios with the control disabled before retiring it. Keep demonstrations separate from independent behavior.

## Earlier branches

| Intervention | Observation | Replacement test |
|---|---|---|
| Hold a new sentence during an unanswered call unless new speech arrives | `tool_gate_hold`, once per call | Wait for evidence or give a brief acknowledgment |
| Cut speech at dispatch | `speak_stopped_tool` | Avoid reporting facts before a result |
| Probe the tool header after a lookup intention | `look39` | Emit the native call directly |
| Send progress to thinking and wait up to 8 s for the corresponding conclusion, cancelling on a new question | `tool_wait_timeout` | Read the actual result before speaking |
| Bound reasoning with CF_REASON at 300 | `think_reasoned` | End a complete thought autonomously |
| Prompt reminders about real searches, unclear speech and numbers | False lookup count | Shorter instructions with corrected examples |
| Disable the continue/stop/wait head | `TS_HEAD=0` | Test learned termination with the head enabled |
| Restart an echo, penalize repeats or hold a response | `speak_echo_restart`, `hold_released` | Remove each control separately on general dialogue |

The playback prototype also reduced volume, forced a stop at 0.6 s and gated turn completion at 0.76–0.96 s. A learned decision between taking the turn, yielding, acknowledging and staying idle was proposed.

## Native stream

- Sampling both headers and bodies at `RT40_TEMP=0.7` helped short answers expand. Paraphrased loops remained possible. Retest greedy and low temperatures on examples that advance the task across successive self blocks.
- rt40r blocks the next self choice after two identical complete self blocks. S21 once reached 35 after roughly 700 s. The target is a maximum of two across a continuous eleven-scenario session without the guard. `RT40_SELF_GUARD` defaults to zero. Check eviction first.
- rt40u uses independent rolling 60-second quotas. `TOOL_MAX_SET_GOAL=12` and `TOOL_MAX=4` are the defaults. A blocked call gets a local receipt. `RT40_CAP_VISIBLE=0` restores the silent shared cap. Check whether one call per goal is learned before relaxing the behavioral control. Keep resource protections independent.

## Demonstrations

| Switch | Effect | Measure |
|---|---|---|
| RT40_INNER | Commit parked coach input as a self block. When disabled, treat it as heard. | Count inner separately from spontaneous thought |
| RT40_INNER_TOOL | Queue a native call after thought and before speech. Disabled rows are rejected. | Join distinct IDs, separate rejected and capped calls |
| RT40_INNER_SAY | Supply speech through ordinary playback. Disabled rows become heard input. | Exclude supplied and forced openings. Count interrupted starts. |
| RT40_COACH_HOLD | Wait after a user message. Zero disables the wait. An open call defers expiry. | Pair start and end by start_s, inspect reason and wait_s |
| RT40_PUPPET | Let the coach supply all three outputs while perception, receipts and L26 export continue | Track mode changes and exclude puppet events from autonomous scores |

Under wall time, send `{"who":"control","op":"puppet","on":false}` to resume independent generation in the same context. Set it true to resume recording. Retire assistance once independent task progress, speech and tool selection hold up. See [input clock](README.md#recording-and-replay) for offline collection.

## Perception

The fast loop samples every 250 ms.
A glance combines two recent visual vectors with two residual vectors from the same substep.
Choose the substep with the largest surprise norm.
Training and live inputs must use the same order.
The learned alternative used four queries over ten pairs. It was never trained.
See the [integration report](../../docs/phase2_engine_harness.md) for external tool limits.
