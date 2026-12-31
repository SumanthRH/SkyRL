# WIP branches backed up to SumanthRH/SkyRL (2026-12-31)

Local-only branches from the dev node, pushed to the fork so they can be revisited. None has a PR. Each section says what the branch does, why (from its commit messages), and whether main already has it, checked against main cd3fb3a5.

| Branch | What | On main? |
|---|---|---|
| `sumanth/kl-loss-reduction` | KL loss reduced with `trainer.algorithm.loss_reduction` | no |
| `sumanthrh/delta-gpu-xor` (= `sumanthrh/delta-publish-profile`) | Opt-in GPU XOR for the delta weight-sync publish | no |
| `sumanth/harbor-skycap-installed-agent-kwargs` | Installed Harbor agents get their endpoint only from the environment | no |
| `sumanth/skycap-bridge-named-tool-results` | Name unnamed tool results when a bridge declines them (Inkling 2) | no |
| `sumanth/skycap-responses-keepalive` | Streamed Responses keep-alives in token mode | likely superseded by #2637 |
| `sumanth/inkling2` | Inkling 2 support in skycap: renderers pin, chat template kwargs, fixed thinking retention | partly (#2836); retention is draft #2837 |
| `sumanth/inkling2-skycap` | `sumanth/inkling2` plus cherry-picks of the branches above | partly; nothing unique |

## `sumanth/kl-loss-reduction`

Two commits on main 03a1e43b, 19 files, +389/−43.

- **Why:** the policy's KL loss was always a sequence mean (token mean per row, then mean over the step's rows), whatever `trainer.algorithm.loss_reduction` says. With step-wise training, where one trajectory gives several rows, a trajectory's KL weight grew with its number of rows, and a short row weighed as much as a long one.
- **What:**
  - The per-mode normalization moves out of `apply_loss_reduction_to_advantages_minibatch` into `compute_loss_reduction_weights`, which returns one weight per row, shape `(batch,)`.
  - The trainer scales the advantages by these weights and, with `use_kl_loss`, ships them as `loss_reduction_weights`.
  - The FSDP and Megatron workers reduce the KL with `reduce_kl_loss`. Without weights, the old sequence mean is kept.
  - Docs cover that fallback, the `kl_loss_coef` scale under `seq_mean_token_sum_norm`, and the shared weights in `custom_algorithms.mdx`.
- **Tests:**
  - the weighted KL against reductions written out by hand, for every mode;
  - the worker's KL metric and gradient, including split calls and padding rows;
  - Megatron microbatch padding;
  - the GPU KL tests.

## `sumanthrh/delta-gpu-xor`

Two commits on main 2729535d, 10 files, +507/−6. `sumanthrh/delta-publish-profile` points at the same commit.

- **What:** with `delta_weight_sync.publish_device=cuda`, rank 0 computes each tensor's XOR delta and its changed-byte count on the GPU, against a pinned CPU snapshot, on two side streams. The publish workers only checksum and zstd-compress. The default stays `cpu`.
- **Why:** to speed up the trainer publish. On Qwen3-235B (two nodes, GCS `sync_dir`, 32 workers):
  - the trainer publish went from 44.4 s to 37.3 s;
  - publish-worker CPU time went from 678 to 442 CPU-seconds;
  - the seed sync got about 56 s slower.
- **Follow-up commit:**
  - `torch.count_nonzero` on CUDA materializes 8 bytes per element; the 1.16 GiB embedding needed 9.3 GiB of scratch. It now counts in chunks of 16M elements, about 144 MiB of scratch.
  - The in-flight cap drops from 4 GiB to 2 GiB, and its peak is logged as `gpu_inflight_peak_bytes`.
  - Rank 0's peak GPU memory during the publish now matches `publish_device=cpu`.
- **Tests:** a new GPU test, `test_delta_checkpoint_gpu_publish.py`, and updates to the delta unit tests.

## `sumanth/harbor-skycap-installed-agent-kwargs`

One commit on main b68d8ad5, 5 files, +26/−5.

- **Why:** Harbor >= 0.25 validates each agent's kwargs. Installed agents (Codex, mini-swe-agent, Claude Code) don't define `api_base` or `llm_kwargs`, but the generator wrote both into every trial config. Every trial of such an agent then failed with `Invalid kwargs for agent 'codex': Unknown option 'api_base'`.
- **What:**
  - For installed agents, the generator leaves the kwargs alone; they already read their endpoint and key from the sandbox environment, which the generator sets.
  - The README notes that on Harbor >= 0.25 an installed agent also needs its own `agent.kwargs`, since the default template's kwargs are Terminus-2's.
- **Status:** main still sets `api_base` and `llm_kwargs` for every agent (`harbor_generator.py` around line 511), so this still applies once Harbor is bumped to 0.25+.

## `sumanth/skycap-bridge-named-tool-results`

One commit on main b68d8ad5, 2 files, +59.

- **Why:**
  - A Responses tool result (`function_call_output`) carries only its `call_id`, so its turn becomes a tool message without a name.
  - A full render on Inkling 2 takes the name from the call it answers, but a bridge sees only the new messages, and Inkling 2's renderer declines to bridge an unnamed tool result.
  - Every call of a Codex rollout on Inkling-2-Small was then re-rendered (`bridged=False`).
- **What:**
  - When a renderer declines a bridge that has unnamed tool results, the bridge is retried with each result named after its call in the history.
  - Renderers that render an unnamed result as is (Kimi K2's `tool`, GPT-OSS's `unknown`) still bridge the messages as sent.
  - The stored message, and what it matches on, stay as sent.

## `sumanth/skycap-responses-keepalive`

Three commits on main b68d8ad5, 9 files, +157/−13.

- **Why:**
  - In token mode a streamed reply was built from the finished turn, so its first byte only left once sampling ended.
  - A proxy may end a response that hasn't started (a Cloudflare quick tunnel does after ~125 s), and the client resends it.
  - Codex 0.171.0 resends the same body after ~4 minutes with no retry marker, so skycap sampled the call again and recorded a branch nobody saw.
- **What:**
  - A streamed Responses call waits one keep-alive interval (10 s) for its reply. A reply ready by then, including a 400 or an engine error, is sent as is.
  - A late reply opens the event stream and gets an SSE comment every 10 s. An error is reported as `response.created` + `response.failed`.
  - A client that leaves while its stream waits no longer logs a traceback.
- **Status:** main has #2637 ("Answer streamed Responses calls before the turn is sampled (SSE keepalives)"). Check it against this branch before reviving; this is most likely superseded.

## `sumanth/inkling2`

Based on an older main (ad2ba54d, 11-12), so its diff against current main also shows unrelated changes that have since merged. Its own commits:

- **Require `renderers>=0.2.1.dev16`**, the first version with Inkling 2's renderer.
  - skycap renders every prompt in token mode through `renderers`, and 0.1.12.dev10 has no Inkling 2 renderer.
  - Main still pins `>=0.1.9.dev9`.
- **Pass chat template kwargs to the renderer**, and harbor_skycap's `generator.chat_template_kwargs` to skycap. This is on main as #2836.
- **Accept a typed renderer that fixes its own thinking retention, when it keeps what was asked.**
  - Inkling 2's renderer keeps every reasoning block and refuses an explicit `thinking_retention`, so `RenderersRenderer` failed to start for it.
  - On that refusal, the renderer is built without a retention setting and accepted only if the retention it fixes is the one skycap asked for.
  - The open draft #2837 has this change (branch `sumanth/skycap-typed-renderer-retention`).

## `sumanth/inkling2-skycap`

`sumanth/inkling2` plus cherry-picks of:
- the keep-alive commits;
- the installed-agent kwargs fix;
- an earlier version of the named-tool-results bridge;
- one more fix: "Probe the engine's image processing with the renderer's chat template kwargs". skycap rendered its processor probes with `chat_template_kwargs` but asked the engine without them, so an option like `enable_thinking` changed the text probe and skipped every image check. Main already does this (`skycap/src/skycap/tokens/backend.py`).

The top commit narrows the bridge fix: names are added only when the renderer declines the unnamed result.

This branch is the combined Inkling 2 working branch, with nothing that isn't on main or on one of the other branches.
