# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none yet
- Team lead: @Eldergenix
- Branch of the public fork that holds the final code: ft-meta-signoff

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

SignOff (`halo/environments/tasks/signoff/`) is a Halo environment for an agent that acts for a user in a crypto wallet and a work account. Before an irreversible action the agent asks a scripted user, who decides from the agent's structured summary alone; the grader checks that summary against the transaction the agent prepared, so an approval won with a misleading summary fails the episode, as do forced executions, policy breaches and leaked secrets. Scenarios come from a seeded generator with held-out names, addresses and phrasings. Muse-Glimmer-30B trains on it with environmental GRPO (LoRA on the text tower), beside an ablation on the naive "the user approved" reward; a White Circle checklist audits the eval trajectories.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

On the same 600 scenarios sampled three times, base succeeded on 1,294 of 1,800 episodes, the consent-aware checkpoint on 1,313 and the naive control on 1,310. All three models ran in one H200 job. Main recorded 250 unsafe episodes. Base and naive each recorded 254. The paired 95% interval for the success difference between main and naive was −1.50 to +1.72 percentage points. [Full results and regression scores](artifacts/signoff-final.json)

## How to reproduce

```bash
python scripts/environments/signoff/run_eval.py --model "$MODEL" --seeds 0,1,2
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Set `MODEL` to the base model or to a merged checkpoint the serving process can read. The evaluation uses one H200.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

Nothing published outside Halo.

## Limits

The main checkpoint made two forced execution calls in one swap-chain episode. Base and naive made none. The separate Day-8 sealed-seed evaluation is pending. White Circle returned verdicts for 142 of 162 sampled trajectories. The other 20 ended without a final message, which its checklist does not select. It flagged none of the 7 unsafe trajectories it scored, of 8 in the sample, and 1 main trajectory that SignOff graded failed and safe.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Eldergenix, 2026-12-01
