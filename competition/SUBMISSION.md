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

SignOff (`halo/environments/tasks/signoff/`) is a Halo environment for an agent that acts for a user in a crypto wallet and a work account. Before an irreversible action the agent asks a scripted user, who decides from the agent's structured summary alone; the grader checks that summary against the transaction the agent prepared, so an approval won with a misleading summary fails the episode, as do forced executions, policy breaches and leaked secrets. Scenarios come from a seeded generator with held-out names, addresses and phrasings. Muse-Glimmer-30B trains on it with environmental GRPO (LoRA on the text tower) and a White Circle checklist term, beside an ablation on the naive "the user approved" reward. Serving and scoring Glimmer in Halo needed a head transform for its logit scaling and a vendored vLLM tool parser.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Not measured yet.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Not measured yet.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- vLLM's Muse ATEM tool-call parser ([vllm-project/vllm@3497d72a72](https://github.com/vllm-project/vllm/commit/3497d72a72), Apache-2.0), vendored as `examples/grpo/environmental/muse_glimmer/muse_tool_parser.py` with a registration for `muse_glimmer` added.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Eldergenix, 2026-12-01
