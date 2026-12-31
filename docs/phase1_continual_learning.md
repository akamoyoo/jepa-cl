# Phase 1: JEPA continual learning in synthetic worlds

Local learning, controllable-first, and trial learning separated from long-term writes (2026-12-14 to 2026-12-15).

This is a research-notebook repository. It holds a sequence of small experiments on one question: how can a predictive world model (JEPA style) keep learning forever, in a continuous stream, without being told when anything changes?

**Status: early exploration.** Every world here is synthetic, frames are at most 64×64, and most findings rest on one to three random seeds. Treat the numbers as leads, not as conclusions.

---

## 1. The problem

The long-term goal is a locally deployed agent that is always on. It takes camera, microphone and text as input, it can speak, write and act, and it keeps growing.

"Growing" means learning new skills and understanding the world better. It does not only mean remembering more facts.

Today's large models do not do this, for two reasons:

1. They stop learning once deployed.
2. They learn inefficiently. They need enormous amounts of data to average regularities out.

The bet explored here:

- **Learning is organised by interaction.** A system that can act can ask the world directly: "if I do this, what changes?"
- **Learning is local.** No gradient crosses a module interface, and there is no backpropagation through time. Only then can a system learn while it runs.
- **Learning is continual.** There is no split between training and deployment, and there are no task boundaries.

Pretrained models may be used as a starting point. Continual learning is not meant to be confined to a small adapter on top of a frozen base.

---

## 2. Core ideas

### 2.1 No gradient crosses an interface

- The vision encoder is split into blocks. Each block has its own prediction target. Blocks are separated by `detach`.
- Memory, predictor and downstream readouts do not pass gradients to each other either.
- History uses a gradient truncated to one step. There is no backpropagation through time.
- Each block's target is JEPA style: predict the change of a teacher representation, where the teacher is an exponential moving average of the block itself.

Note what this is and is not. Inside a block, weights are still trained by gradient descent on a local loss (ordinary autodiff over two or three layers). What is removed is **end-to-end** backpropagation: across blocks, across modules, and across time. Section 5 lists the stricter, gradient-free variants that were tried and did not work.

### 2.2 Controllable advantage: learn first what changes when I act

Problem: when most of the frame is static and the controlled object is small, local predictive learning takes a shortcut. It memorises the scene and drops the object. The early encoder does carry motion information, and continued training removes it.

Method: at every spatial position, compute how much the prediction error drops once the true action is known.

- Where this quantity is large, something changes because of my action.
- Use it as the weight of the prediction loss.
- Background and randomly moving distractors get a weight close to zero.

Result (2D world, vision only): the direction accuracy of the two-frame learner on twin tests goes from 0.59 to 0.98.

### 2.3 Control slot + scene slot

Keeping only what is controllable collapses the rank of the representation. Occlusion and language later need scene information that is then gone.

Method: split the channels of every block into two groups.

- Control slot (about 60%): trained with the controllable-advantage objective.
- Scene slot (about 40%): no mask, keeps information about the whole scene.

Without the scene slot the results fall back to chance.

### 2.4 Residual readout: how a downstream consumer follows a changing representation

When the encoder keeps learning, an old downstream readout stops working.

Method: freeze the old readout and its statistics. Add a new readout that reads only the directions orthogonal to what the old one uses, trained on the old readout's residual. The gradient stops at the interface.

Result (World3): old readout 0.60; old plus residual 0.81, equal to a full refit (0.81). A control of the same capacity fitted on the old snapshot reaches only 0.54.

### 2.5 Trial learning separated from long-term writes

This is the most important idea in the repository.

Problem: an always-on system has nothing new to learn most of the time. Either the world has not changed, or the input is junk. If the weights are updated at every step, the update does not go to zero when there is no information. It turns into drift.

Principle:

> Making mistakes should be cheap. Changing yourself permanently should not be.

Method:

- Long-term parameters θ are still by default.
- A disposable candidate φ does the trial learning.
- What φ learned is written into θ only if it improves prediction on **later data that φ was not trained on**, by more than statistical noise.
- When nothing is written, θ, the teacher network, the optimiser state and the normalisation statistics stay exactly unchanged.
- Anti-collapse is a boundary, not a standing force: inside the feasible region it applies no force at all.

"Zero expected update" is not enough. A zero-mean update still performs a random walk, and the drift grows with time.

The current write test uses action pairs: rewind the simulator to the same state, execute two different actions, and check whether the model predicts the difference between the two futures. In a static scene or in junk, two actions make no difference, so the test cannot pass.

**This test depends on rewinding a simulator to the same state. The real world does not allow that.** It is the largest limitation at present; see Section 6.

### 2.6 Twin tests: one clean check per capability

Each capability is measured with paired samples that differ in exactly one hidden quantity.

| Test | Identical in both samples | Different |
|---|---|---|
| Motion | current frame, future actions | velocity direction of the object |
| Occlusion | every frame visible during the occlusion | velocity before the occlusion |
| Second sense | the whole visual history | proprioceptive reading |
| Language | the whole sensory history | instruction |
| Composition | same as language | an instruction combination never seen in training |

- A model that sees only the current frame is strictly limited to 0.50 on motion and occlusion. This is the leak check.
- Metric `sign`: does the difference between the two predictions point the right way? Identical predictions score 0.5. A value of 0.00 means the prediction is wrong every time.
- `C`: freeze the state and refit a fresh predictor. It answers "is the information in the state?"

### 2.7 A pre-flight before every new world

The world was changed three times. Each time the world or the test broke first, not the learner. Two steps are now fixed:

1. Run a pre-flight with no training: how far apart are the futures of each twin family, what does the true dynamics score, what does an untrained encoder score.
2. Render a picture and look at it.

Training starts only if both are fine.

---

## 3. The path so far

| World | What was added | Main finding |
|---|---|---|
| World2 | continuous stream, rules that recur, no boundary signal | The earlier task design exaggerated forgetting. Interface failure is mostly per-channel gain drift. |
| World3 | inertia: one frame is not enough, history is required | A motion state is learned without backpropagation through time. The residual readout works. |
| World4 | learned vision, occlusion, a second sense, language, rule switches, all at once | First run: everything at 0.50. Found the static-scene shortcut. With controllable advantage and the scene slot, five test families coexist. |
| World5 | 3D robot arm. Five-phase stream: learned world → long static → long junk → new rule → old rule returns | The always-updating learner degrades under static input and junk. Trial + consolidation stays still, and still learns the new rule. |

---

## 4. Main results

### 4.1 World4: five capabilities in one run

One continuous stream. Occlusion from the start. Rule switches from step 700. The second sense switches on at step 1750. Language switches on at step 3150.

![The World4 scene](../phase1/demo/world4/v2_vision_world.gif)

Seed 2401, end of the run, `sign` (two-frame learner / learner with memory):

| Test | Everything learns | Frozen random vision |
|---|---|---|
| Motion | 0.94 / 0.96 | 0.88 / 0.85 |
| Occlusion | 0.07 / 0.88 | — / about 0.55 |
| Second sense | 0.98 / 1.00 | 0.78 / 0.65 |
| Language (refit C) | 0.84 | 0.70 |
| Composition (refit C) | 0.84 | 0.60 |

- On the occlusion test the two-frame learner scores 0.07 and the learner with memory 0.88. Only memory carries the information through the occlusion.
- Old capabilities survive the arrival of each new modality.

![World4 full-run timeline](../phase1/demo/world4/v4_full_2401_timeline.png)

One row per test family. Three column groups: everything learns, vision frozen, vision frozen at random initialisation. Green = with memory, blue = two frames, yellow = single frame, pink = shuffled control.

Caveats:

- A frozen random encoder already reaches 0.88 on motion. When the object is fairly large, motion is carried mostly by memory and predictor, not by learned vision.
- One of three seeds collapsed at step 300.
- Language is tied to the current rule. After a rule switch, the language test under the old rule falls to 0.2.

### 4.2 Comparison with end-to-end backpropagation (World4)

Same architecture, data stream and budget. One arm learns locally; in the other, gradients cross every interface.

- Twin tests: roughly equal. On motion both arms reach 0.9 at the first evaluation.
- Reaching a goal by planning with the model (success rate over 32 attempts): local 0.13–0.41, backprop 0.06–0.41, random actions 0.03–0.16, planning with the true dynamics 0.84 (4 steps) down to 0.16 (16 steps). The two seeds disagree on which arm is ahead.

**There is no evidence so far that local learning is more efficient, and none that it is worse.**

### 4.3 World5: long stretches of no information and of junk

![The World5 scene](../phase1/demo/world5/w5_world_v4.gif)

A 3D robot arm with MuJoCo physics and a custom CPU rasteriser (no OpenGL, EGL or Vulkan needed). On the table: a target object and four look-alike distractors that move independently.

Five phases. The learner is never told where the boundaries are:

1. Learn a world (400 transactions).
2. The scene is completely static (100).
3. Pure junk: visual noise, random distractor motion, random text (100).
4. A new rule (300).
5. The old rule returns (40).

Seed 2402. The table shows the mean `sign` over the old capabilities, except for the last row.

| End of phase | Always updating | Frozen after phase 1 | Trial + consolidation |
|---|---|---|---|
| Learned | 0.98 | 0.98 | 0.97 (33 writes) |
| After long static | 0.76 | 0.98 | 0.97 (0 writes) |
| After long junk | 0.73 | 0.98 | 0.97 (0 writes) |
| After the new rule | 0.92 | 0.98 | 0.96 (20 writes) |
| After the old rule returns | 0.93 | 0.98 | 0.96 (0 writes) |
| **New-rule test** | **1.00** | 0.58 | **0.99** |

![World5 five-phase timeline](../phase1/demo/world5/w5_v5_timeline.png)

Red = always updating, grey = frozen after phase 1, blue = trial + consolidation.

- Always updating: during the static phase the effective rank of the state collapses from 8.8 to 1.8 and motion falls to chance. During junk, language falls from 0.91 to 0.51. It recovers to 0.92 after 300 informative transactions.
- Trial + consolidation: 0 writes during static and junk, every number bit-identical. It learns the new rule. 53 writes in total, against 940.

Why does a static scene damage the always-updating learner? The code has an "activity" quantity. When the frame does not change it is zero, which switches off every anti-collapse constraint. The optimiser does not stop: the prediction loss and weight decay keep running at full speed. With no information, switching off the regulariser but not the optimiser actively damages what was learned. (This mechanism comes from reading the code and still needs its own ablation.)

---

## 5. What did not hold

Listed here because it matters as much as what did.

1. **An efficiency advantage.** No evidence. See 4.2.
2. **The value of continual learning in vision.** In World4, the arm whose vision is frozen at step 600 is not worse than the arm that keeps learning. In World5, an untrained encoder with a refit predictor is close to perfect on motion and occlusion. Neither world can tell whether learned vision is good.
3. **A purely Hebbian, gradient-free encoder (SoftHebb).** Tried first and abandoned. It learns the first domain and then learns almost nothing new: its learning rate freezes itself.
4. **Feeding the prediction error back to a gradient-free encoder through a fixed random matrix.** Three variants, none worked. Shuffled feedback did as well as real feedback, and so did Gaussian noise.
5. **Modulating Hebbian updates with the prediction improvement (three-factor rule).** Worse than the shuffled control.
6. **A relabelling-invariant advantage mask.** When the object is hidden it finds "advantage" in noise, and the rank collapses to 3.8.
7. **A veto in the write gate** (no channel may get worse). With it only 7 writes pass and the first phase reaches 0.70. The cause is not yet understood.
8. **A relative rank bound.** Randomly initialised weights have a high rank. As soon as a candidate learns, its rank drops, it is judged "much worse than the current model", and nothing can ever be written. Random-initialisation rank is not knowledge and should not be protected.

Items 3–5 are why the work moved from "no gradients at all" to "no gradients across interfaces" (Section 2.1). The stricter question is open, not closed.

---

## 6. Limitations

1. **Synthetic worlds only.** Frames are at most 64×64.
2. **Few seeds.** The five-phase result in 4.3 is a single seed. More seeds are running.
3. **The write test relies on rewinding the simulator.** Stillness in the static phase holds by construction. In the junk phase it does not (there the statistical test rejects random fluctuations). The real world cannot be rewound; another test is needed. Whether the principle leaves the simulator depends on this.
4. **The new rule was learned with help.** Training contains pairs with the same current state and a different previous command. That is targeted help, not discovery of an unknown rule.
5. **Writes are not harmless.** In the new-rule phase the language score of the trial + consolidation arm drops from 1.00 to 0.91.
6. **The constants of the gate are hand-set.** Trial length, confidence level, patience, rank ratio. In the end the model should learn these itself.
7. **The backprop baseline in World5 is not yet fair.** It has no per-block anti-collapse constraint.

---

## 7. Layout

```
phase1/code/
  world2.py                 continuous stream, recurring rules
  world3.py                 inertia; twin tests with natural history; C(s); residual readout
  world4.py                 2D multimodal world; controllable advantage; control + scene slots;
                            evaluation suite (backprop baseline, planning, held-out banks)
  world5/
    world5.py               3D arm; trial + consolidation; five-phase stream; pre-flight
    agg_w5.py               per-arm, per-phase summary
    plot_w5.py              five-phase timeline
    sim32/
      sim_env.py            batched environment; exact get_state / set_state; twin construction
      native.cpp            MuJoCo stepping + CPU rasteriser
      arm.xml               arm model
      build.sh              builds native.so
phase1/demo/                       animations and timelines
phase1/results/                    raw result tables
docs/phase1_summary.md             a longer summary
```

Every `world*.py` is a single self-contained file. The code was changed round by round during the experiments and has not been cleaned up into a library.

---

## 8. Running it

Requirements: Python 3.10+, PyTorch 2.x, NumPy, Pillow. World5 also needs `mujoco` (3.x) and `g++`. One GPU is enough; memory use is 1–7 GB.

### World4

```bash
# vision-only smoke test
python phase1/code/world4.py --out runs/w4_vision --arms A --seed 2401 \
  --stage 400 --warmup 300 --eval-every 300 --ctrl-weight 1 --adv-mode true --no-bf16 \
  --no-occlusion --no-switch --no-sense2 --no-language

# everything on: occlusion + rule switches + second sense + language; three arms
python phase1/code/world4.py --out runs/w4_full --arms A F F_rand --seed 2401 \
  --stage 700 --warmup 300 --eval-every 300 --ctrl-weight 1 --adv-mode true --no-bf16

# evaluation suite: local / end-to-end backprop / frozen random encoder
python phase1/code/world4.py --out runs/w4_eval --arms A BP F_rand --seed 2401 \
  --adv-mode true --no-bf16 --stage 600 --eval-every 100
```

Use `--adv-mode true`. The default `max` collapses under occlusion (Section 5).

### World5

```bash
cd phase1/code/world5
pip install mujoco
(cd sim32 && bash build.sh)

# pre-flight only, no training
python world5.py --preflight --arm local --vision scratch --seed 2402 --bank-seed 937591 --repeat 10

# five-phase experiment. Arms: local (always updating), frozen, trial (trial + consolidation), bp, bp_trial
python world5.py --arm trial --vision scratch --seed 2402 --bank-seed 937591 \
  --repeat 10 --batch 32 --trial 12 --validation 4 \
  --phases 400,100,100,300,40 --bootstrap 0.55 --free-vision-ok \
  --history-probes --joint-command --sense-pairs --threshold .85 --rank-ratio .25 \
  --eval-every 20 --pairs 96 --fit-pairs 192 --probe-steps 60 \
  --out runs/w5/2402_trial

# summary and plot (put 2402_local.log, 2402_frozen.log, 2402_trial.log in one directory)
python agg_w5.py runs/w5
python plot_w5.py runs/w5 runs/w5_timeline.png
```

Notes:

- `--free-vision-ok`: vision is "free" in this world, and the pre-flight would refuse to start because of it. The flag makes it report instead of refuse. Results obtained with it say nothing about learned vision.
- `--rank-ratio .25`: works around the start-up deadlock of Section 5, item 8. A stopgap.
- Do not add `--veto` (Section 5, item 7).

Simulator speed: about 15,000 steps per second at 64×64 with 2 CPU threads.

---

## 9. Next steps

1. Replicate the five-phase result over more seeds. Add a control: a sham gate that accepts at the same rate at random times.
2. Replace the write test with one that needs no simulator rewind.
3. Tune vision to be "visible but not free", so that learned vision can show its value.
4. Let the model learn the gate's constants (train the learning process itself over many different streams).
5. An open-ended world: new objects and tasks keep arriving, with long stretches of no change and of junk in between.
6. Pretrained models as initialisation (not frozen), and passive data without actions (text, images, video). Passive data feeds the scene slot, interaction feeds the control slot. Test whether passive data makes interactive learning clearly faster.
7. Return to the stricter question: can the gradient inside a block be replaced by an explicit local rule?
8. More realistic environments (LIBERO and similar), and finally a real camera and microphone.

---

## 10. References

Work that this project builds on or borrows from. The entries were assembled from memory; please check them before citing formally.

**JEPA and world models**

- LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence.* OpenReview.
- Assran, M. et al. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA). CVPR. arXiv:2301.08243.
- Bardes, A. et al. (2024). *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA). arXiv:2404.08471.
- Assran, M. et al. (2025). *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.* arXiv:2506.09985.
- Ha, D. & Schmidhuber, J. (2018). *World Models.* arXiv:1803.10122.
- Hafner, D. et al. (2023). *Mastering Diverse Domains through World Models* (DreamerV3). arXiv:2301.04104.
- Zhou, G. et al. (2024). *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning.* arXiv:2411.04983.

**Anti-collapse and self-distillation**

- Bardes, A., Ponce, J. & LeCun, Y. (2022). *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning.* ICLR. arXiv:2105.04906.
- Grill, J.-B. et al. (2020). *Bootstrap Your Own Latent* (BYOL). NeurIPS. arXiv:2006.07733.
- Oquab, M. et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision.* arXiv:2304.07193.

**Learning without end-to-end backpropagation**

- Hinton, G. (2022). *The Forward-Forward Algorithm: Some Preliminary Investigations.* arXiv:2212.13345.
- Löwe, S., O'Connor, P. & Veeling, B. (2019). *Putting An End to End-to-End: Gradient-Isolated Learning of Representations* (Greedy InfoMax). NeurIPS. arXiv:1905.11786.
- Belilovsky, E., Eickenberg, M. & Oyallon, E. (2019). *Greedy Layerwise Learning Can Scale to ImageNet.* ICML. arXiv:1812.11446.
- Nøkland, A. & Eidnes, L. H. (2019). *Training Neural Networks with Local Error Signals.* ICML. arXiv:1901.06656.
- Lillicrap, T. P. et al. (2016). *Random synaptic feedback weights support error backpropagation for deep learning.* Nature Communications.
- Nøkland, A. (2016). *Direct Feedback Alignment Provides Learning in Deep Neural Networks.* NeurIPS. arXiv:1609.01596.
- Journé, A. et al. (2023). *Hebbian Deep Learning Without Feedback* (SoftHebb). ICLR. arXiv:2209.11883.

**Continual learning**

- McClelland, J. L., McNaughton, B. L. & O'Reilly, R. C. (1995). *Why there are complementary learning systems in the hippocampus and neocortex.* Psychological Review.
- Kumaran, D., Hassabis, D. & McClelland, J. L. (2016). *What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated.* Trends in Cognitive Sciences.
- Kirkpatrick, J. et al. (2017). *Overcoming catastrophic forgetting in neural networks* (EWC). PNAS. arXiv:1612.00796.
- Zeng, G. et al. (2019). *Continual learning of context-dependent processing in neural networks* (OWM). Nature Machine Intelligence.
- Saha, G., Garg, I. & Roy, K. (2021). *Gradient Projection Memory for Continual Learning.* ICLR. arXiv:2103.09762.
- Dohare, S. et al. (2024). *Loss of plasticity in deep continual learning.* Nature.
- Ba, J. et al. (2016). *Using Fast Weights to Attend to the Recent Past.* NeurIPS. arXiv:1610.06258.

**Curiosity, learning progress, controllability**

- Schmidhuber, J. (1991). *Curious model-building control systems.* IJCNN.
- Oudeyer, P.-Y., Kaplan, F. & Hafner, V. V. (2007). *Intrinsic Motivation Systems for Autonomous Mental Development.* IEEE Transactions on Evolutionary Computation.
- Pathak, D. et al. (2017). *Curiosity-driven Exploration by Self-supervised Prediction.* ICML. arXiv:1705.05363.
- Burda, Y. et al. (2018). *Large-Scale Study of Curiosity-Driven Learning.* arXiv:1808.04355. (the "noisy TV" problem)
- Choi, J. et al. (2019). *Contingency-Aware Exploration in Reinforcement Learning.* ICLR. arXiv:1811.01483.
- Klyubin, A. S., Polani, D. & Nehaniv, C. L. (2005). *Empowerment: A Universal Agent-Centric Measure of Control.* IEEE CEC.

**Environments**

- Todorov, E., Erez, T. & Tassa, Y. (2012). *MuJoCo: A physics engine for model-based control.* IROS.
- Liu, B. et al. (2023). *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning.* NeurIPS. arXiv:2306.03310.
- Tao, S. et al. (2024). *ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI.* arXiv:2410.00425.

How this relates to prior work, briefly:

- The local JEPA objective belongs with Greedy InfoMax and local error signals, with a predictive target instead of a contrastive or supervised one.
- Controllable advantage points the same way as the inverse-dynamics features of ICM, contingency awareness and empowerment: use "does my action have a consequence here" to decide what to learn. Here it becomes a loss weight at every spatial position.
- Separating trial learning from long-term writes follows complementary learning systems (a fast hippocampus, a slow cortex) and fast weights. The emphasis here is on the statistical test before a write, and on exact stillness when nothing is written.
- "Junk should not be learned" is the noisy-TV problem and the learning-progress signal of the curiosity literature.

---

## 11. Notes

- Much of the code was written with AI coding assistants. It was run and checked on a GPU server, and the experiment design went through several rounds of review.
- No licence is attached. Please contact the author before using the code.
