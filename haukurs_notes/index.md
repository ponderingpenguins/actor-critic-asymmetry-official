# Haukur's notes

[README.md](../README.md)

[Dev notes](./devlog.md)

## Why we keep lab notebooks

Experiments get run fast and forgotten faster. A short, dated entry per experiment means that:

- we can reproduce a run weeks later (what changed, which seeds, which script),
- writing the hypothesis *before* looking at results keeps us honest about what we expected,
- negative and inconclusive results don't get lost, so nobody reruns them by accident,
- teammates and the final report can pull from one record instead of memory and wandb archaeology.

Everyone keeps their own labbook (mine: [devlog.md](./devlog.md)) using the [template](./labbook_template.md),
which is based on my 03.12.2026 entry. Background reading: [The Lab Book](https://locallyoptimistic.com/post/the-lab-book/).

Slides:
- https://docs.google.com/presentation/d/195B-6RMDe0bszrxz4_VjYafSwCJbyZOOpXTSwGDr8nY/edit?usp=sharing

Report:
- https://www.overleaf.com/project/6b118771b1ff208b2aa85d24

Repo:
- https://github.com/ponderingpenguins/actor-critic-asymmetry-official

Kanban board:
- https://github.com/orgs/ponderingpenguins/projects/3/views/1

## Preliminary readings/resources:

- [bigger_regularized_optimistic.pdf](./reading_material/bigger_regularized_optimistic.pdf)
- [honey_i_shrunk_the_actor.pdf](./reading_material/honey_i_shrunk_the_actor.pdf)
- [optimistic_critics_can_empover_small_actors.pdf](./reading_material/optimistic_critics_can_empover_small_actors.pdf)
- [studying_the_interplay.pdf](./reading_material/studying_the_interplay.pdf)

## Big Picture

claim: small actor big critic works well, and not the other way around

so this leads to the question, of *why*?

## Project description

### Research gap and research question

#### Scenario 1: small actor, large critic

- a compact policy is cheaper to deploy
- a larger critic can guide policy learning during training
- small actors can sometimes match much larger actors in perfrmance

#### Scenario 2: large actor, small critic

- more policy parameters do not guarantee better learning
- the critic may become the bottleneck in policy improvement.
- the relative importance of actor and critic capacity is poorly understood

#### Research question

**research question**: Why can a small actor with a large critic work well, while the reverse may fail?


### Hypothesis

#### Representation hypothesis

- The actor learns a policy $\pi(a | s)$
- The critic learns a value function $Q(s, a)$.
- Selecting a good action may be simpler than accurately estimating action values.
- Does the optimal policy need less capacity than its value function?

#### Learning hypothesis

- The critic provides the actor’s learning signal.
- Approximation errors can lead to poor policy updates.
- Exploration changes the data available to the critic.
- Is the asymmetry caused by optimization or data collection instead?

### Operationalisation

- Use an actor-critic algorithm such as PPO, with actor and critic sizes varied independently.
- Compare small actor / large critic, large actor / small critic, and symmetric architectures across control tasks.
- Quantify performance, sample efficiency, learning stability, and critic estimation error.
- Test whether small actors lack representational capacity, for example by distilling a trained large policy into a smaller one.
- Investigate learning dynamics, for example by changing the data used to train the critic.
- Optional: construct a simple environment where the optimal policy is easier to represent than its value function

## Reading notes

### Honey, I shrunk the Actor

- https://arxiv.org/abs/2102.11893, [honey_i_shrunk_the_actor.pdf](./reading_material/honey_i_shrunk_the_actor.pdf)

### Optimistic Critics Can Empower Small Actors

- https://arxiv.org/abs/2506.01016,  [optimistic_critics_can_empover_small_actors.pdf](./reading_material/optimistic_critics_can_empover_small_actors.pdf)
- Mastikhina, Sreenivas & Castro (2025). SAC and DrQ on DeepMind Control.

**Key idea.** Shrinking the actor (critic fixed) hurts performance, largely through worse data collection.
The authors link this to low Q-estimates. Using mean or max of Q1, Q2 instead of min recovers much of the loss.

**Strengths**
- Interventions (data swap, changed critic target), not only correlations.
- Very cheap fix.
- State and pixel inputs, mostly 10+ seeds.
- Reports what did not work (e.g. critic regularisation).

**Weaknesses**
- Only actor <= critic, so "small actor" and "actor smaller than critic" cannot be separated.
- Underestimation is relative to the baseline agent, not true returns. A worse policy should have lower Q anyway.
- Data swap is confounded with the difficulty of learning from another agent's data (tandem effect).
- Max also helps the full-size actor on hopper-hop, so the fix may not be specific to small actors.
- Not uniform: max hurts the smallest actor on cheetah-run. (Main text only read, not the appendix.)

**My opinion.** "Optimism often helps small actors" is well supported.
"Small actors fail *because* of underestimation" is still a hypothesis.

**Relation to my RQ.** Covers only the small-actor side, and shows it can fail. We vary actor and critic
independently, in PPO, which has no replay buffer or twin-Q min, so their fix does not carry over directly.

**Preliminary results:** see the [labbook entry for 08.12.2026](./devlog.md#08122026-actorcritic-size-grid-brax).

### Studying the Interplay Between the Actor and Critic Representations

- https://arxiv.org/abs/2503.06343, [studying_the_interplay.pdf](./reading_material/studying_the_interplay.pdf)

### Bigger, Regularized, Optimistic:

- https://arxiv.org/abs/2405.16158,  [bigger_regularized_optimistic.pdf](./reading_material/bigger_regularized_optimistic.pdf)
