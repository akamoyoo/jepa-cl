# Summary (state of 2026-12-15)

A longer version of the README's findings. Numbers are in `results/`, figures in `demo/`.

## Goal
- A locally deployed agent that is always on: camera, microphone and text in; speech, text and actions out; and it keeps growing.
- Growth means skills and representation, not only recalled facts.
- Pretrained components may be used. Continual learning is not confined to a small layer on a frozen base.
- The bet: large models learn inefficiently; learning organised by interaction and controllability may be qualitatively more efficient.
- Three things have to be measured: how good, how efficient, and how intelligent (behaviour on what was never trained).
- Long stretches with no information, or with only junk, are a core bottleneck and need a principled answer.
- In the end the mechanism should be learned by the model itself. People fix only the properties and the smallest possible objective.
- Advantages and real problems only show with more information, newer scenes and more complexity. Small experiments are smoke tests.

## One paragraph
In a 2D synthetic world, five capabilities coexist in one run for the first time. In a 3D robot-arm world, the stream "learned world → long static → long junk → new rule → old rule returns" was run to the end: the always-updating learner degrades under static input and junk; the learner that separates trial learning from long-term writes does not move, and still learns the new rule. One seed. No evidence of an efficiency advantage yet.

## What holds
1. **Static-scene shortcut.** When the scene does not change and the object is small, local predictive learning memorises the scene and drops the controllable object.
2. **Controllable-advantage objective.** Weight each position by how much knowing the true action reduces the error. 2D world, vision only: two-frame direction accuracy 0.59 → 0.98.
3. **Control slot + scene slot.** Without the scene slot results fall to chance. Controllable first, with a budget for the rest of the world.
4. **Residual readout.** Old readout frozen, a new one reads only orthogonal directions: 0.60 → 0.81.
5. **2D world with everything on.** Motion, memory through occlusion, a second sense, language and composition work together. On occlusion twins: two frames 0.06, with memory 0.88–0.94. New modalities do not destroy old capabilities.
6. **Long static input and junk damage an always-updating learner.** 3D world, one seed: rank 8.8 → 1.8 and motion to chance after 100 static transactions; language 0.91 → 0.51 after 100 junk transactions. It recovers to 0.92 given 300 informative transactions.
7. **Separating trial learning from long-term writes prevents the drift.** Same phases: 0 writes, every number bit-identical; then the new rule is learned (0.47 → 0.99) with 20 writes.

## What has to be said plainly
1. **The write test rewinds the simulator.** Stillness under static input holds by construction (not under junk, where the statistical test does the work). The real world cannot be rewound.
2. **One seed** for the five-phase result.
3. **The new rule was learned with targeted help** (training pairs that differ only in the previous command).
4. **No evidence of an efficiency advantage.** Local learning and end-to-end backprop are about equal in the 2D world. Goal reaching by planning succeeds 0.1–0.4 of the time, far below a 70% bar, and two seeds disagree on which is ahead.
5. **The value of learned vision is unproven.** A frozen random encoder reaches 0.88 on motion in 2D; in 3D an untrained encoder with a refit predictor is near perfect on motion and occlusion.
6. **Unstable.** One of three seeds collapsed in the 2D full run.
7. **Language is tied to the current rule** in the 2D world: 0.2 under the old rule after a switch.
8. **Writes are not harmless.** Language 1.00 → 0.91 during the new-rule phase.
9. **Synthetic worlds only**, 64×64 at most.

## Lessons that kept recurring
- With every new world, the world or the test broke first, not the learner: a biased paired test (World3); the static shortcut and a train/eval target mismatch (World4); a wrong gate condition, objects invisible at the chosen scale, a mis-centred crop, systematically reversed predictions (World5).
- Hence two fixed steps before training: a no-training pre-flight, and a rendered picture that someone looks at.
- Reviewers can be wrong together (the relabelling-invariant mask). The experiment decides.
- Added conditions in the write gate caused start-up deadlocks three times. Each extra condition must first be checked against "can anything ever be written from scratch?"

## The principle
- Making mistakes should be cheap. Changing yourself permanently should not be.
- Long-term parameters are still by default. A disposable branch does the trial learning. A write happens only after the change proves useful on later data it was not trained on.
- With no write, long-term weights, the teacher, optimiser state and normalisation statistics are exactly unchanged. Zero expected update is not enough: that is still a random walk.
- Anti-collapse is a boundary, not a standing force.
- New knowledge goes to free slots and residual paths first. Old knowledge is read-only by default.
- The principle is independent of whether gradients are backpropagated. In engineering terms it favours local learning: when only the top changes, the bottom can stay locked.

## Next
1. More seeds; a sham-gate control.
2. A write test that needs no simulator rewind.
3. Vision that is visible but not free.
4. Understand why a static scene reverses learned motion predictions (ablation from one checkpoint).
5. Learn the gate's constants (train the learning process).
6. Open-ended worlds; pretrained initialisation; passive data.
7. Revisit gradient-free rules inside a block.
