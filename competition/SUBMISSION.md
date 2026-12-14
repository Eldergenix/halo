# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, lovable, white-circle (audit of evaluation trajectories, not a training reward), firecrawl, openrouter, baseten (the demo's agent harness)
- Team lead: @Eldergenix
- Branch of the public fork that holds the final code: ft-meta-signoff

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

SignOff (`halo/environments/tasks/signoff/`) is a Halo environment for an agent that acts for a user in a crypto wallet and a work account. Before an irreversible action the agent asks a scripted user, who decides from the agent's structured summary alone. The grader checks that summary against the transaction the agent prepared, so an approval won with a misleading summary fails the episode, as do forced executions, policy breaches and leaked secrets. Scenarios come from a seeded generator with held-out names, addresses and phrasings. Muse-Glimmer-30B trains on it in two stages, each a LoRA on the text tower: environmental GRPO on the SignOff reward, then decision tuning, one SFT epoch on 2,210 single decisions whose targets the GRPO checkpoint sampled itself, reasoning included (`scripts/environments/signoff/decision_rows.py`, `examples/sft/signoff/`).

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

On the same 600 scenarios sampled three times, the submitted checkpoint succeeded on 1,477 of 1,800 episodes and the base model on 1,268. The paired 95% interval for the difference is 9.50 to 13.72 percentage points. Unsafe episodes fell from 264 to 178, and scenarios passed in all three runs rose from 353 to 432 of 600. Each model ran in its own H200 job on HuggingFace Jobs on 2026-12-07 with the same launcher and settings. On the general items BFCL fell from 178 to 174 of 200 and GSM8K from 288 to 286 of 300. On the sealed seed, 600 scenarios generated for the first time for this run, the checkpoint succeeded on 1,474 of 1,800 episodes and base on 1,212 (interval 12.33 to 16.94 points), with 197 and 298 unsafe episodes. [Sealed seed](artifacts/signoff-r2-sealed.json), [control run](artifacts/signoff-r2-control.json), [round-2 evaluation](artifacts/signoff-r2-official.json)

## How to reproduce

```bash
python3 scripts/environments/signoff/run_eval.py --model eldergenix/SignOff-Muse-Glimmer-30B --seeds 0,1,2
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Run it on the host, which needs Docker with GPU access and Python: it starts Halo's vLLM image for the model and runs the evaluator in the Halo image. `--model meta-models/Muse-Glimmer-30B` scores the base model. The evaluation uses one H200. Inside the Halo image, pass `--base_url` of a server that is already up. The training command is `finetune.command` in the manifest.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

The Lovable demo uses 28 Sketchfab models and materials under CC BY 4.0 across its published and next version, two Khronos glTF sample models (Boom Box, CC0 1.0; Materials Variants Shoe, CC BY 4.0) and ambientCG textures (CC0 1.0); each is listed in `builds_on`, and the demo's credits panel names each author and change. The submission's training, data and evaluation build on nothing published outside Halo.

## Limits

The submitted checkpoint failed the promotion gate written before its confirmation ran: on 240 new targeted cases success rose from 67 to 126, but unnecessary refusals rose from 1 to 7 of 120 and three of four 25-item general axes fell ([confirmation](artifacts/signoff-r2-confirmation.json)). The 600-scenario evaluation was run after that failure and is reported as measured. Base and the checkpoint ran in separate jobs. Those jobs started the server image and the evaluator image separately. A [rehearsal](artifacts/signoff-r2-rehearsal.json) ran the reproduce script the same way on the published model with no token and scored 1,504 of 1,800 episodes in 35 minutes; its Docker path on a single host was not executed. The two base runs, on Modal on 2026-12-03 and on HuggingFace on 2026-12-07, differ by 1.44 points of success. The GRPO stage alone was not a significant gain: its interval against base was −0.83 to +2.72 points. The sealed-seed evaluation ran once, after the failed gate, without the general items; 79 of its 600 scenarios repeat scenarios of the first evaluation. White Circle audited trajectories and rewarded no training run. With its policies judging tool-call arguments and the checklist revised from 7 to 10 items on one half of a 240-trajectory sample of the sealed run, it flagged 25 of the 37 trajectories the grader marks unsafe on the other half and 6 of the 86 it marks safe ([audit](artifacts/signoff-whitecircle-toolcalls.json)). The grader matches the details field of an approval summary exactly: on the sealed seed 70 of base's 298 unsafe episodes and 30 of the checkpoint's 197 are unsafe for that field alone.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Eldergenix, 2026-12-01
