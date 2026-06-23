# rl-tuning-agent — Cross-run Tuning Experience

Append-only ledger of high-level heuristics that have generalized across tunes — no run-specific examples; keep each bullet short. Read at Phase 0 of every new tune. Promote new lessons here from the per-tune `tuning-history.md` summaries when they're likely to repeat. **Each entry is numbered for stable cross-reference; never renumber existing entries — only append.**

## Hyperparameter heuristics

1. **Larger `batch_size` → more stable gradients.** Doubling typically dampens train-loss noise by ~30% with negligible final-return cost. Try this first when curves look ragged.
2. **More `updates_per_iter` (PPO `n_epochs`, SAC/TD3 `gradient_steps`) → better sample efficiency.** Doubling roughly halves env-steps-to-threshold but adds ~1.5× wall-clock per outer iter. Worth it when GPU is the bottleneck, not env stepping.
3. **Halving `num_envs`** improves sample efficiency at the cost of wall-clock; doubling does the reverse. Match to the bottleneck (env vs GPU). Constraint #1 caps the search to {0.5×, 1×, 2×}.
4. **`learning_rate` swings of 0.5× / 2×** are usually enough — finer steps rarely change the ranking.
5. **`gamma = 0.99`** is correct for almost all locomotion tasks. Don't tune it without a specific reason (e.g., very long-horizon tasks).

## Algorithm-specific

### PPO

6. `entropy_coef` collapsing → exploration died. Bump 2× if entropy < 0.01 within first 10% of training.
7. `clip_eps = 0.2` is the right default. 0.1 is for fine-tuning, 0.3 for fast early progress.
8. `value_clip_torch` trick is a cheap stabilizer when running >5 epochs per iteration.
9. `gae_lambda = 0.95` is robust; lowering biases short-horizon advantage, rarely helps.

### SAC

10. Auto-entropy (`learn_alpha = true`) is robust; only fix alpha when comparing seeds at the end.
11. `tau = 0.005` is the default. Higher (0.02) helps wall-clock but may overshoot — watch for value-loss oscillation.
12. Replay `buffer_size ≥ 1e6` for locomotion; cutting it costs final return on long-horizon tasks.

### TD3

13. `policy_delay = 2` default; raising to 4 slows learning and rarely helps.
14. `target_policy_noise = 0.2` with `target_noise_clip = 0.5` is solid; don't tune unless overfitting is visible.
15. Exploration noise (`expl_noise`) is the most impactful knob. Try 0.1 → 0.3 if learning is slow.

## Tricks that almost always help (when applicable)

16. `obs_rms_jax` / `obs_rms_torch` — observation normalization. Free win on any task with multi-scale state vectors (joint positions + velocities + IMU).
17. `reward_norm_jax` — return-scale reward normalization. Big lift on shaped-reward locomotion tasks. Do NOT use on sparse-reward tasks — it eats the signal.
18. `value_clip_torch` — PPO clipped value loss. Lets you run more epochs / larger minibatches without value collapse.

## Reward weight tuning (skrl_local backend)

26. **Discover terms from `metrics.jsonl`** — keys `reward/<term>/episodic_return_mean` reveal every active term. Check their episodic values before proposing a weight change: a term near 0 despite the policy being "close" signals a weight-scale or gate problem, not a gradient-band problem.
27. **Reaching/contact term near 0 → raise weight 2–4×.** If `reaching_block` (or equivalent) collapses to 0 while tracking terms dominate, the agent learned to abandon contact after one shove. Raising the reaching weight until it is ~15–25% of the total tracking budget forces sustained contact. Use `reward.<reaching_term>.weight=<new>`.
28. **Success term at ~0 despite block near goal → raise weight to 1–5.** A near-zero success weight (e.g. 1e-6) is correct when it is logging-only, but if the policy cannot close the last centimetres, adding a real sparse bonus (1–5) gives a clear terminal signal. Use `reward.<success_term>.weight=5.0`. Do NOT raise above ~10 — it can overwhelm the dense terms and cause oscillation.
29. **Contact-gate std too tight → widen before raising weight.** A `std_gate=0.05` gate (5 cm activation radius) may be too strict during early training when contact is imprecise. Widen to `0.08–0.12` via `reward.<gated_term>.params.std_gate=0.10` BEFORE raising weight — widening alone sometimes unsticks success without touching weights.
30. **Tune ONE reward param per iteration.** Mixed weight + gate edits in the same iteration make attribution impossible. If both are needed, do the gate first (structural), then the weight (scale).
31. **Lower init LR (1.5e-4) outperforms skrl default (3e-4) for contact-gated multi-band rewards.** For manager-based arm tasks with a reaching + coarse/mid/fine tracking reward structure, starting at 1.5e-4 avoids early policy collapse on the contact-gated fine-band terms. KLAdaptiveLR still handles decay; the lower init is the critical change.

## Failure-mode signatures

19. **NaN in actor_loss within 1k steps** — learning_rate too high OR un-clipped grads. First fix: halve LR, enable grad-norm clip.
20. **eval return ≈ 0 forever** — reward not reaching the agent (env wrapper mis-wired, `/harbor:reward-add-log` shows 0). First fix: smoke-test env_wrapper outside the algo.
21. **train_loss decreasing but eval_return flat** — overfitting rollout buffer (too few env steps per update). First fix: bump `num_envs` or shrink `n_epochs`.
22. **steps/sec drops mid-run** — leak (replay buffer growing without cap) OR JIT recompile loop. First fix: check buffer size; pin shapes; print shape on every fresh trace.
23. **value_loss explodes (PPO)** — un-normalized returns + many epochs. First fix: apply `value_clip_torch` or `value_norm_torch`.
24. **entropy collapses fast (PPO)** — `entropy_coef` too low for this reward scale. First fix: raise 2×; consider `reward_norm_jax`.

## Wall-clock priorities

25. **A 10% return improvement that triples wall-clock is a worse outcome than the baseline.** Tuners who optimize purely for return without watching wall-clock waste cluster quota and produce policies the user won't run. Always log `wall_clock_sec` alongside `final_return` in `tuning-history.md`. Constraint #3 enforces this at the candidate-acceptance stage.

## Promotion guidelines

When a per-tune `tuning-history.md` ends with a takeaway like "doubling X helped on this task", promote it here ONLY if:

- it survived multi-seed verification (or matched a known reference), AND
- the mechanism is plausible (not "random search hit a lucky seed"), AND
- it's not already covered above.

Otherwise leave it in the per-tune history and revisit after another tune confirms the pattern.
