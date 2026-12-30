# muse-rs

Rust + CUDA inference engine for **Muse Glimmer 1.5** (Meta, 30B dense, INT4 GGUF) with its **DFlash-2**
speculative drafter, written for one RTX A5000 (24 GB). Sibling of `mistral5-rs`; no llama.cpp or ggml
code is linked, the graphs were ported from llama.cpp (`src/models/muse-glimmer.cpp`, `dflash.cpp`,
`dflash2.cpp`, and the DFlash-2 driver in `common/speculative.cpp`).

```
cargo build --release
./target/release/muse -p "Write a haiku about rain."            # chat, reasoning effort low
./target/release/muse --effort high --hide-think -p "..."        # more reasoning, show only the answer
./target/release/muse --raw -f text.txt -n 200                   # plain continuation
./target/release/muse --no-draft -p "..."                        # without the drafter
```

Files, from `meta-models/Muse-Glimmer-1.5-30B-GGUF`, looked for in `$MUSE_MODELS` (default: `models/` in
the working directory) unless `-m` / `--draft` name them:
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.6 GiB) and
`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.75 GiB, used when present).
Everything sits in VRAM: 14.3 GiB of model weights, 1.4 GiB of drafter, about 6.5 GiB left for caches.

## Measured (A5000, int8 activations, machine shared with other work)

Decode, tokens per second:

| prompt | no drafter | with DFlash-2 | drafts accepted per cycle |
|---|---|---|---|
| single-file HTML game, temperature 1.0 | 34 | 155 to 160 | 6.6 of 12.4 |
| Python function, greedy | 34 | 133 | 4.9 of 10.4 |
| prose explanation, greedy | 34 | 77 | 2.1 of 6.9 |
| prose explanation, temperature 1.0 | 34 | 69 to 71 | 1.9 of 6.3 |
| continuation at 4.5k tokens of context, greedy | 33 | 92 | 3.7 of 10.5 |
| question over 26.5k tokens of source code, greedy | 30 | 54 | 2.0 of 6.6 |

Prefill (64-token passes): 540 tok/s on short prompts, 500 tok/s over 4,499 tokens, 450 tok/s over
26,556 tokens; 217 tok/s on average over 321,016 tokens (24.6 minutes, measured before the last attention
changes).

Largest context that fits in VRAM: about 500k tokens with the drafter, about 660k without (13.3 KB of
half-precision key/value cache per token for the 13 global blocks; everything else is fixed). The
largest one actually run is 321k (`--ctx 365000`): decode 40 tok/s with the drafter, planted passphrase
recalled.

### Server

`muse --serve PORT [--ctx N] [--chunks DIR]` keeps the model loaded and answers
`POST /v1/chat/completions` on 127.0.0.1 (OpenAI format; `stream`, `temperature`, `top_p`, `top_k`,
`seed`, `max_tokens`, `reasoning_effort`, `tools`, and `retrieve` for the chunk retrieval below), one
request at a time (`src/serve.rs`).

* Messages and tools are rendered as the model's chat template does (checked byte for byte against the
  template rendered with jinja2 on a conversation with tools, a tool call and a tool result). What the
  model writes comes back by recipient: `to=user` / `to=commentary` as `content`, `to=self` as
  `reasoning_content`, anything else as `tool_calls` (parameters typed with the tool's schema).
* A request that starts with the tokens of an earlier one continues from a snapshot: the window caches
  (local blocks, drafter; 130 MB) are copied on the GPU after the system message and after the whole
  prompt, and the global blocks' rows stay in place. The next turn of a conversation then only reads what
  was appended (reported as `cached_tokens`); output is identical to reading everything again. There is
  one conversation's worth of snapshots: two clients taking turns evict each other.
* Snapshots are taken after the system message, after the prompt and after the reply, so the next turn
  re-reads neither the history nor the model's own last message (reasoning and tool calls included), as
  long as the client sends that message back as written; otherwise it continues from the prompt. At most
  four are alive (130 MB each).
* A prompt longer than the context is refused with `context_length_exceeded`, and `/v1/models` carries
  `context_length`, so a harness can shorten the conversation itself.
* `MUSE_SERVE_LOG=DIR` keeps each request, the rendered prompt and the raw output.
* Works as a backend for agent harnesses, e.g. `xibe --provider 127.0.0.1:PORT -m muse-glimmer-1.5`
  (a file-reading task through xibe's tools was run end to end).
* `<|cache|>` in a user message works as on the command line when the server was started with `--chunks`.

### A conversation under another system message

Some clients ask for a summary of the conversation with other instructions and no tools (xibe's
compaction). The prompt then differs from token 0 and nothing could be continued: 211k tokens were read
again in 8 minutes. Now, when the tokens after the system message are those of a conversation that is
held (4096 or more; `MUSE_SWAP_MIN`), only the system message is swapped: its rows are read (or loaded,
the last two system messages are kept in host memory with a snapshot), the conversation's rows are
moved next to them, and the positions keep their numbers. The conversation's rows are those computed
under the old system message: an approximation, as with restored chunks. Measured: 34k-token summary
request in 36 s instead of 92 s (14 s of it is reading the 7k-token system message); the summaries
agree on the facts. The request after that, back under the first system message, starts from its kept
rows.

Tried and dropped: drafts copied from the context (prompt lookup). On two real coding turns it was
slower (132 and 148 tok/s against 171 and 168): the DFlash-2 drafter already gets these stretches right
and its guesses are longer.

### What is paged out first

Oldest first was the wrong order for coding sessions: half of one is the output of tool calls (files
read, greps, build logs) and the other half is what the model wrote (edits and writes with the code in
them), and it was the model's own code that it needed and no longer saw. The server now marks the
prompt before every request: the output of a tool call after a stub of 48 tokens (class 0), the
reasoning of earlier turns (class 1); `page_out` takes those rows first, lowest class and oldest first,
wherever they are except in the newest quarter of the budget, closes the holes and only then goes on
from the front as before. They become chunks like any other, so recall still finds them. Snapshots are
now restored by position (the list of rows is cut where the snapshot's tokens end) instead of replaying
evictions. `MUSE_PAGE_COLD=0` gives the old order.

Measured on a real 144k-token session (443 messages, 51% tool output) with `--page 73728` and recall off:
asked for three names that occur only in a file the model wrote 62k tokens in, the marked order
answered all three (47k of the 70k rows paged out were tool output), oldest-first answered nothing.

### 8-bit keys and values: `MUSE_KV=int8`

The global blocks' caches as one signed byte per element with a float scale per (row, kv head), the
row's largest magnitude / 127: 6.9 kB per token instead of 13.3. The kernel (`k_att_part<1>`) turns the
bytes into half-precision operands as it loads them (integers are exact there) and applies the scales
on the other side of the products: key scales to the scores, value scales to the weights (the weight
sums use the plain weights). Plain rows (paging, `--state`, `--chunks`) stay half precision; a round
trip gives the same bytes back. Next-token loss over 16.5k tokens: 1.1021 against 1.1008 (noise is
about 0.01). Attention is 1.8 times slower (64 inputs over 131k rows: 3.83 ms per block against 2.12;
262k rows: 7.40 against 4.01): the conversions cost more than the halved memory traffic saves, so it is
off by default and only pays when the window has to be larger than half precision allows. A first
version that scaled every element while converting was slower still. Not tried: integer tensor-core
scores with 8-bit queries, which would remove the key conversions.

### What the card allows (measured 2026-12-25)

`hw.cu`-style micro-benchmarks on the RTX A5000: coalesced streaming reads reach about 700 GB/s (768
nominal); the integer tensor-core operation runs at 25 G operations/s for both `m16n8k32` 8-bit and
`m16n8k64` 4-bit (`u4.s4`, `u4.u4` give correct results on sm_86). A one-token pass reads the 15.3 GB of
weights at 535 GB/s overall; the feed-forward matrices alone at about 660 GB/s (94% of what the card
does), the rest is the small kernels of the attention section (about 2.6 ms per pass).

* **Activations in lane order** (kept): `k_quant` writes a second copy of the int8 activations in the
  order the lanes of `k_q4k_imma` use them, so a lane loads the 16 bytes of two sub-blocks as one word
  instead of four 4-byte words. Bit-identical output; passes of 32 / 64 tokens 80 -> 70 / 117 -> 102 ms,
  prefill on real 43k and 52k prompts 469 -> 533 and 465 -> 524 tok/s; decode unchanged.
* Verifying a second draft branch (dropped before building): after a rejection the target takes the
  drafter's second choice 41% of the time, but the rest of the old block is then right for only 0.3
  tokens on average (first token right 11-15%), and this drafter cannot draft a continuation of an
  unverified token.
* CUDA Graphs (dropped): the launches of a pass are all issued 1.7 ms into a 28.8 ms pass, the host is
  not what the GPU waits for.
* The minimum term through 8-term products on pre-summed inputs instead of a second 256-term product
  per sub-block (dropped): 6 of 16 tensor-core operations less per block and yet no faster; the
  products are not what the time goes with.
* 4-bit tensor cores for the weights (not built): Q4_K has a scale per 32 weights, so the `k64` shape
  would mix two sub-blocks, and 8-bit activations as two nibbles need as many operations as now.

### Where a 64-token pass goes (`MUSE_FINE=1 --bench`, `--gemmbench ROWS COLS`)

Of a 64-token pass (99 ms) 84% is the integer weight kernel, attention 2%, the small kernels the rest.
`--gemmbench` runs that kernel alone on one matrix with ablations (17408 x 6656, 64 inputs: 0.34 ms):

* reading the weights costs nearly nothing at 64 inputs, so passes of 128 would not be cheaper per token;
* the activations do: every 16 rows of weights stream all inputs from L2 again (463 MB per matrix against
  67 MB of weights; together about 1.5 TB/s, which is where L2 tops out). Without them 0.26 ms;
* dropping the minimum term's tensor-core operations alone makes it *slower* (0.43 ms): the kernel then
  asks L2 for activations faster than it delivers. With the activation traffic halved / quartered as
  well: 0.28 / 0.24 ms. So the two belong together: minimums through pre-summed inputs **and** 32 or 64
  rows per activation load. Projected 18-30% off the weight kernel. **Built and measured since: it
  does not hold.** Two 16-row groups per block walking the same columns (bit-identical) gain nothing:
  both miss L1 at the same moment and both go to L2. The minimum term through pre-summed digits
  (bit-identical in passes of 7 and 12) makes a 64-token pass slower, 99 -> 117 ms, as the ablation
  said it would on its own. Halving the fetches for real needs 32 rows in one warp's registers, which
  do not fit (64 running sums). Left as it is;
* the per-input stride (padding of 16 B .. 9.7 kB) changes nothing: no cache-set conflicts. All matrices,
  16-row blocks and input rows start on 128-byte lines; every load is a whole 16-byte word.
* tensor cores are saturated from 8 warps per SM; the kernels run 16 (register-limited), which is enough.

Kept from this round, bit-identical: activation bytes of one input contiguous per load (3%), and the
one-tile-at-a-time kernel shape also for 17..32 inputs (32-token pass 68 -> 59 ms). Prefill on the real
43k prompt 533 -> 563 tok/s.

### A conversation that survives a restart: `--persist DIR`

With `--serve --persist DIR` the server writes the state of the conversation to `DIR` after every
reply and takes it up again when it starts: the next request continues from where the last one ended
instead of reading the whole prompt again (0.3-0.7 s to load a 24k-token conversation; a 78k one would
take 2.5 minutes to read).

* `rows.bin`: the global blocks' keys and values, 13.3 kB per token. Only the rows written since the
  last save are written again, so a turn costs what it added.
* `windows.bin`, `snap-*.bin`: the local blocks' and the drafter's caches (127 MB each) where the
  engine stands, after the prompt and after the system message. About 250 MB are written per reply.
* `chunk-*.bin`: the chunks `--page` moved to host memory; `tokens.bin`, `meta.json`.

While a save is being written the directory holds no valid state (`meta.json` is removed first and
written last), so a crash in that window means reading the prompt again, never a wrong state. A
directory saved with another model, `--ctx`, drafter, `MUSE_KV` or with / without `--page` is ignored.
Two conversations are kept (`MUSE_PERSIST_SLOTS`, 1 to 8): the first in `DIR`, the others in
`DIR/slot-N`. A request that does not continue the conversation the engine holds but one of the
others gets that one loaded from its directory; a new conversation is written over the least recently
used of the others. So two clients that take turns each find their own state again. Two
conversations of 18k and 11k tokens taking turns: 1.3-3.5 s per request instead of 19-32 s with one
slot (0.2 s of it the load), the same replies. Only `DIR` itself is loaded when the server starts.
To branch, copy the directory.

Checked by answering three turns with the server killed and started between them: the same replies
and the same cached-token counts as one server that stayed up (without `--page`; with a small `--page`
budget the first reply already varies by a token between two runs of the same server, with or without
`--persist`; probably because where rows are paged out depends on how the passes fall, not checked).

### What paging would lose, measured on real attention

`MUSE_ATT_DUMP` on a real 143k-token coding session held whole (8 tokens at its end, all 13 global
blocks, 32 heads): 18% of the attention goes to the newest 2048 rows. Of the rest, rows that a window
would have paged out (system message excluded) get

| rows kept | attention on paged-out rows | heads with more than 20% there |
|---|---|---|
| newest 49k | 16.7% | 31% |
| newest 98k | 5.2% | 3% |

and it is concentrated: with 49k kept, the best 8 of 37 chunks of 2048 rows hold 58% of it; picking 8
chunks by the mean score of their 16-row blocks (a query against block centroids, as HKV does) finds
42%. So a small window costs a lot, a large one little, and recall driven by the model's own queries
has a real but modest signal. Not built: with `--page 196608` this session pages nothing out. Worth
another look when sessions pass 200k tokens. (One session, eight tokens: a direction, not a rate.)

### Traces and metrics (OpenTelemetry)

With `OTEL_EXPORTER_OTLP_ENDPOINT` set (plain http, e.g. `http://127.0.0.1:5080/api/default` for
OpenObserve; `OTEL_EXPORTER_OTLP_HEADERS` for the authorization) the server sends OTLP/HTTP as JSON from
its own thread (`src/otel.rs`, no dependency): one trace per request, a `chat` span (prompt, cached and
written tokens, finish reason, tool calls, error) with child spans `prefill`, `decode` (tok/s, drafts
made and accepted), `page_out`, `page_recall`, `page_index`, `system_swap`; and metrics: gauges
`muse_context_tokens`, `muse_rows_live`, `muse_paged_chunks`, `muse_paged_bytes`, `muse_snapshots`,
`muse_request_seconds`, and sums `muse_*_total` (requests, failed requests, prompt, cached, prefill and
decode tokens and seconds, drafted and accepted drafts, rows paged out, chunks recalled, system swaps).
`tools/serve-otel.sh` starts the server against a local OpenObserve container.

### Sessions longer than the GPU: `--page ROWS`

The global blocks carry no position, so their cache rows need not stay in order, or stay. With `--page N`
the server keeps the system message and at most N rows after it on the GPU; the oldest rows go to host
memory in chunks of 2048 (13 kB per token) and every token is still read exactly once. What is kept or
comes back:

* the user's messages (first 512 tokens each, newest first up to N/4, and the first one always) are
  appended again when they come up for paging, so the task stays in view during long tool loops;
* each paged-out chunk is embedded (the retrieval embedder, windows of 128 tokens); when a new user
  message arrives, the `MUSE_PAGE_RECALL` (4) most similar chunks are appended again in about 0.1 s,
  with the keys and values they had when they were read. They then age like everything else.

Measured on a real 131k-token agent session (system message 14.7k tokens) with `--ctx 65536 --page
32768`: read at a flat 463 tok/s (283 s; it was about 300 tok/s at that length with everything on the
GPU, and the conversation did not fit `--ctx 131072` at all), 19.2 GB of VRAM, 1.2 GiB of host memory.
A question about a build error 70k tokens back was answered exactly after four chunks came back; with
recall off the model said it had no record of it. On the next-token loss of the last 6.7k tokens of that
session, hiding the history between the system message and the last 16k tokens did not hurt (2.05
against 2.20 with everything visible; run-to-run noise is about 0.01).

What it costs: text outside the window that no user message resembles is not seen, the local blocks and
the drafter see only the last 2048 tokens as always, and a prompt that no longer starts like the
conversation so far is read again from the system message. `/v1/models` then reports `MUSE_PAGE_MAX`
(1,048,576) tokens. `--ctx` must hold the system message, N and one pass.

### Not reading the same text twice

Reading a token costs about 1.85 ms in the weight products whatever else happens (a 64-token pass is
118 ms; with all bookkeeping stripped the kernel still needs 103 ms), so the first exact read of 26k
tokens takes about a minute and of 321k tokens at least ten. Seconds come from not repeating that work.
Put `<|cache|>` in the prompt after the part that repeats (a document, a codebase), then:

* **`--state FILE`** (exact): the first run saves every cache after that part (17 KB per token: 0.45 GiB
  for 26.5k tokens), later runs with the same prefix restore it (0.08 s at 26.5k) and only prefill what
  follows the marker. Output is byte-identical with and without the file.
* **`--chunks DIR`** (approximate, survives edits): the prefix is cut into chunks of about 2k tokens at
  line ends chosen by content, each chunk is read on its own (it does not see the other chunks) and the
  global blocks' keys and values of each chunk are cached under a hash of its tokens. This works because
  the global blocks have no positional encoding: a cached chunk can be put at any offset of any later
  context. The last 2,048 tokens of the prefix are then re-read with everything visible (the local
  blocks' window and the drafter's context), and that result is cached per prefix too. The question
  attends to all chunks as usual.

* **`--chunks DIR --retrieve N`** (reads only part of the document): a small text embedder
  (bge-small-en-v1.5, a 12-layer BERT run on the GPU through cuBLAS, `src/embed.rs`; `--embedder DIR`
  or the Hugging Face cache) embeds every chunk in windows of 128 tokens and the question, and only the
  first chunk and the N chunks whose best window is most similar to the question are read; the others
  are never seen by the model. Embedding 321k tokens (3,429 windows) takes 4.0 s and is cached per chunk
  (0.3 to 0.7 s afterwards). First read of the 321k-token document: N = 4: 4 s + 27 s (11.5k tokens
  read), N = 8: 4 s + 58 s (27k tokens), against 13 minutes for all chunks; the chunk with the planted
  passphrase ranked first of 152 and was quoted correctly both times. Chunk sizes vary (1.5k to 24k
  characters), so N chunks is not a fixed token count. Questions about the whole document ("summarise
  this") or about something the similarity search misses will be answered from the wrong chunks without
  any warning: this was tested on two questions only. The embedder was checked against a PyTorch
  reference (largest difference 1.5e-7).

| 321k-token document (`--chunks`) | time before the first token |
|---|---|
| first read | 13.0 min (exact read: 24.6 min) |
| same document again, any question | 1.1 s (0.9 s chunks + 0.03 s last window + question) |
| document changed in one place | the changed chunk (about 3 s) + last window (12 s at this length; 5 s at 26k) |

At 26.5k tokens: first read 54 s, repeat 0.2 s, after a one-line edit 7.5 s (12 of 13 chunks restored).
In these runs the planted passphrase (a third into the document, far outside the last window) was quoted
correctly and the summaries were sensible, at both lengths. That is all the evidence there is for the
approximation: no likelihood comparison against exact reading was made. `MUSE_SEAM_FULL=0`, `--retrieve N`, `--embedder DIR` reads the last
window like a chunk too (5 s instead of 12 s at 321k); in the one comparison made, the model then found
the passphrase but reasoned differently about it, so it is off by default.

Cost of one pass over the model with logits for every position (`--bench`):

| tokens in the pass | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| ms | 27.7 | 30.4 | 30.8 | 31.6 | 39.2 | 59.8 | 99.7 |

A pass reads all 14.3 GiB of weights, which takes about 29 ms at the card's memory bandwidth, so
single-stream decode without a drafter stays near 34 tok/s. Up to 8 tokens ride along for 3 ms more;
that is what the drafter exploits.

## The model, as implemented

52 blocks, width 6656, 32 query heads over 2 key/value heads of 128, SwiGLU FFN of 19,968, vocabulary
202,048. Three of every four blocks are local (2048-token sliding window, RoPE with base 500,000), the
fourth is global (full history, no positional encoding). Per block:

```
a   = attn_norm(x)
q,k = per-head RMS norm (learned weight) of Wq a, Wk a   (+ RoPE on local blocks)
o   = softmax(q k / sqrt(128)) v
o   = o * sigmoid(Wgate a)                               # gated attention
x   = x + post_attention_norm(Wo o)                      # eps 1e-8
f   = ffn_norm(x);  h = silu(Wgate f) * (Wup f)
x   = x + post_ffw_norm(Wdown h)
```

The input embedding is RMS-normalised without a weight; logits are scaled by 0.196 and soft-capped with
`20 * tanh(l / 20)`.

## DFlash-2 drafter

A 5-block non-causal model that fills a block `[last token, MASK x 15]` in one pass.

* **Context**: after every target pass the residual stream entering target blocks 2, 14, 26, 38 and 50
  is captured on the GPU, concatenated (33,280 wide), projected by `fc`, normalised, and turned into keys
  and values for each drafter block (`draft_inject`). The drafter never runs over the context itself.
* **Block pass** (`draft`): raw token embeddings, 32 query heads over 8 key/value heads, RoPE in the
  (t, t+64) pairing, attention over the injected window of 2048 plus the whole block. Around attention
  and FFN sits a two-tap convolution along the block whose coefficients are predicted per token
  (`*_conv_proj`, 416 groups of 16 channels) and added to a learned base.
* **Selector**: the model's own output head gives the top 16 candidates per position; a rank-256 pairwise
  term `succ[candidate] . (pred[previous token] * gate(hidden))` rescoring them given the token chosen at
  the previous position. Top-k and the gate run on the GPU, the 15-step walk on the CPU.
* **Verification** is speculative sampling: the drafter samples from its selector distribution q (at the
  sampling temperature), the target computes p for every drafted position in one pass, a draft is kept with
  probability min(1, p/q) and the first rejected position is redrawn from (p - q)+. The output
  distribution is the target's. With `--temp 0` a draft is kept when it equals the target's arg-max.
* **How much to draft**: each cycle picks the number of drafts to verify that maximises expected tokens
  per millisecond, from the selector's confidence (acceptance modelled as confidence^g, g fitted online)
  and the pass costs above; the block size of the next draft follows a running average of that choice.
  `--draft-len N` forces a fixed length.

One cycle is about 7 ms of drafting (16-token block) plus a 32 to 40 ms verification pass.

**On the CPU** the drafter is not usable on this machine: `examples/cpubench.rs` measures a lower bound
(integer dot products of one FFN matrix on 24 cores, scales left out) that extrapolates to 128 ms for the
five blocks plus 71 ms for the output head, against 7 ms on the GPU and 30 to 40 ms for a target pass.

**Selector on the GPU.** The pairwise term used to be looked up on the CPU from the mapped drafter file
(240 rows of `selector_successor` per block). Whenever those pages were not in RAM this cost 4 to 10 ms a
block, more than the draft pass itself; on a machine under memory pressure that is most first touches.
Both tables (206 MB) now sit in VRAM and `k_pair` computes the scores of every pair of neighbouring
candidates (15 x 16 x 16 sums of 256, same order and rounding as before: checked bit for bit), the walk
on the CPU only indexes that table. The token embedding table is locked in RAM (`mlock`) for the same
reason. One real turn, first run after start: 222 tok/s before, 286 after (264 before with warm pages).

**What limits the drafter** (`MUSE_CYC=1` prints the cycle's parts and acceptance by draft position): on
a hard coding turn a draft is right about 75% of the time at every position of the block (80% at the
first, no decay along it), on an easy one 99%. A cycle is 41 ms there: draft 6.8, verification 34.8.
The draft pass has a floor of 5.8 ms whatever the block size (3.4 ms of it is reading its weights and
the output head). Tried to get more accepted tokens per cycle, measured, not kept:

* a second block chained behind a confident first one (31 drafts in one verification): its first token is
  right 5 times of 18, because it sees the first block through the drafter's own states, not the target's;
* a second draft pass with the first drafts written in instead of masks: 2.62 accepted per cycle against 2.87;
* drafter activations in f32 instead of int8: 59% of drafts accepted against 57%, the same within noise;
* sharpening or flattening the selector distribution at temperature 1: the chance to keep a draft moves
  by 0.003 at the best exponent (1.2); it is calibrated as it is.

**Where the draft pass goes** (16 drafts, 6.4 ms): feed-forward 2.5 ms, output head 1.6, attention 1.0,
convolution projections 0.4, selector 0.2. All of it is reading weights at the card's memory bandwidth.
The projections (ten 1664 x 6656 half matrices) are stored tile by tile, in the order the kernel reads
them: read row-major they took 0.80 ms, each warp pulling 32 bytes from 16 distant rows per step. Same
sums, same drafts. Measured and not kept:

* a short draft vocabulary (the first 65,536 ids plus the tokens of the context): a third of the head to
  read, about 1 ms, but 1% fewer accepted drafts on two logged sessions (0.6% of the right tokens are
  outside it), so under 2% net;
* drafting 8 tokens instead of 16 while cycles verify 7 or fewer (101 of 112 on the hard turn): the cycle
  drops from 40.3 to 39.2 ms and the rare long accepted runs it misses cost as much (88.6 against 87.9 tok/s).
* a draft tree (best-first over the candidates' selector scores, as in DDTree, all nodes verified in one
  pass), simulated on 7,000 logged blocks with this engine's pass costs: 7 nodes accept 1 to 2% more than
  the chain of 7 (5.53 against 5.49 and 4.47 against 4.38 tokens), 15 nodes accept 8 to 10% more than a
  chain of 8 but need a 16-token pass, which costs more than that (0.5 ms per extra token, over 1 ms at a
  50k context where the global attention dominates). Not built.

* distant context for the drafter (its window is 2,048 tokens; HiDraft, arXiv 2612.14420, gives a windowed
  drafter the far pages the target attends to). On a 43k-token coding turn: plain windows of 1,024 / 2,048 /
  4,096 / 8,192 / everything accept 2.24 / 2.59 / 2.26 / 1.97 / 1.29 tokens per cycle, so the drafter wants
  the window it was trained with; the 2,048 window plus 2 to 32 far pages chosen by the target's attention
  (one global layer or eight) accepts 2.0 to 2.4 against 2.4 to 2.5 without them, the same as random pages,
  and the first draft is right 77 to 78% of the time in every case. Not kept.

* copy drafts (when the last 16 tokens stand earlier in the context, verify what followed them there, up
  to a whole pass, with no draft pass). A simulation on the logged sessions promised 14 to 23%, against a
  drafter modelled at 7 verified tokens. In the engine, on six real turns, with the output unchanged: when
  every match is copied the turn of parallel tool calls goes from 280 to 240-260 tok/s (a copy is right
  for 15 tokens of the 24 verified; the drafter gets 14 of 15 there for less); when a copy has to promise
  more tokens per millisecond than the drafter has been giving, it is chosen once in 3,000 tokens. Where
  text repeats the drafter is already at its best. Not kept.

**Fine-tuning the drafter.** `MUSE_FEAT_DUMP=DIR` makes a generation write what the drafter was given
(its context vector of every position, the tokens) and, with `MUSE_FEAT_DUMP_DRAFTS=1`, the drafts
themselves; the server does so only for requests that carry `"muse_dump": true`. `tools/drafter-ft` has
the drafter in PyTorch as this engine runs it (against the engine's own drafts: final states at cosine
0.998, same top candidate 94.6% of the time), a trainer for its float tensors (the dynamic-convolution
projections and bases, the norms: 111M parameters; the 4-bit matrices stay as they are) and an exporter.
On 528k generated tokens (edit requests in 14 languages, mostly Rust, from CommitPackFT, and SWE-bench
Verified), 6,000 steps: held-out loss 3.63 -> 2.97, first draft right 86.6 -> 86.9%, 6.60 -> 6.63 of 15
right in a row; in the engine the tuned drafter accepts 2.32 against 2.59 tokens per cycle on the hard
turn and the same on the easy one. The official drafter is already trained quantisation-aware, and what
could move its accuracy is in the 4-bit matrices. Not kept as a model; the tools are.

**2-bit drafters.** A drafter whose feed-forward matrices are Q2_K (and whose conv tables are Q8_0) loads
as it is: `k_q2k_imma` multiplies the 4-bit group scales into the operand registers (3 x 15 fits a byte)
and gets a block's min term from one product over the sums of every 16 activations. A community drafter
tuned at 2 bits accepts as much as the official 4-bit one (2.56 against 2.59 tokens per cycle on the hard
turn, 14.0 against 14.0 on the easy one). The product itself, 6656 x 19968, 2-bit against 4-bit: 0.086 /
0.122 ms for 1 input, 0.093 / 0.133 for 8, 0.128 / 0.135 for 16, the same from 32 up: with 16 inputs the
kernel waits for the activations, not the weights, so a 16-token draft takes as long as before.

**Activations of a long pass.** With 64 inputs a 16-row block reads eight times more activation bytes
than weight bytes, from L2: with the activations pinned in L1 the 6656 x 19968 product takes 0.276 ms
instead of 0.353 (0.158 / 0.205 for 32 inputs, 0.132 / 0.137 for 16). Two kernels that fetch them once for
32 or 64 rows and keep them in registers gave the same bits and were slower: weight tiles read again per
input tile 0.57 / 0.63 ms, weight tiles in registers as well (16 warps, 128 registers each) 0.66 / 0.91.
The running sums of 2 or 4 row tiles times 8 input tiles do not fit in registers next to the operands.
Not kept.

**One scale per block.** Every 256-weight block of the INT4 file has the same scale and the same min in
its eight sub-blocks, so the min term could be `min * sum(x)` per block and the metadata 16 bytes for two
rows instead of 40. Measured on a 6656 x 19968 matrix against the kernel as it is (0.121 / 0.123 / 0.135 /
0.203 / 0.350 ms for 1 / 8 / 16 / 32 / 64 inputs): the lean variant 0.113 / 0.126 / 0.145 / 0.195 and
0.57 for 64; the same kernel body with only the compact metadata 0.117 / 0.127 / 0.148 / 0.198 / 0.350.
The kernel already runs at the memory bandwidth and the second product per sub-block is not what it
waits for. Not kept.

Tried and off by default (`MUSE_CARRY=1`): when everything verified is accepted, reuse the unverified
rest of the block instead of drafting again. Neutral within noise on five prompts.

## Kernels (`cuda/kernels.cu`)

* **Weights** stay 4-bit (Q4_K: blocks of 256 weights, 8 sub-blocks of 32 with a 6-bit scale and min,
  `w = d*scale*q - dmin*min`) but are **reordered at load for the GPU** ("tile layout"): rows in groups
  of 16, and inside a 256-column block the nibble bytes are stored per warp lane in exactly the order the
  tensor-core instruction wants them in its registers. A warp reads 2 KB in one contiguous piece and
  needs two bit operations per register to have an operand. Same bits, same size, no change to the model.
  Wq, Wgate, Wk, Wv are stacked into one 8704-row matrix.
* **Activations** are int8 with one scale per vector, the scheme the model card says the weights were
  trained with (`--act int8`, default). `--act q8` uses a scale per 32 values, `--act f32` none. On 782
  tokens of prose int8 gives NLL 1.104, f32 1.110 (noise is about 0.01).
* **`k_q4k_imma`** (every pass size in the default mode): the **integer** mode of the tensor cores
  (PTX `mma.sync.m16n8k32`, u8 x s8 -> s32). One instruction multiplies 16 rows x 32 weights (one Q4_K
  sub-block, nibbles masked to bytes) with 8 inputs' int8 activations. Nothing is dequantised: the
  sub-block dot products are combined with the 6-bit scales in integers, the "min" term is a second
  product with the min byte replicated, and floats appear once per 256-weight block and row. The result is
  exact, so **a pass gives the same bits whatever its size** (1, 5, 16 or 32 tokens). The register layout
  of the instruction is checked by a probe at start-up; if it fails the plain kernel is used.
  Before this the multi-token kernel converted every weight to half precision on each pass, which cost
  66 ms per pass regardless of size.
* **`k_q4k_gemv`** (f32 and q8 activations, fallback): one warp per row pair on the same layout, `dp4a`
  or float products.
* **Attention** (`k_att_part`, `k_att_comb`) is streamed: a cache is cut into parts of row tiles, one
  warp per (input, key/value head, part) computes the scores on tensor cores, turns them into softmax
  weights relative to a running maximum and multiplies them into the values, all in registers; the score
  accumulator and the operand of the second product share a register order, so nothing is shuffled. A
  second kernel merges the parts. Nothing of size rows x inputs is stored (the first version wrote 6 KB
  of scores and probabilities per context token). Keys, values and queries are half precision and kept
  in the register order of the operands they are used as, like the weights, so each operand is one
  16-byte load. Local blocks keep 2048 + 64 rows, which is what lets a rejected draft be rolled back by
  just moving the position counter. The split into parts depends only on the cache size, so results do
  not depend on the pass (but do depend on `--ctx`, in the last float bits).
  Two things made it 2.8x faster over long histories (5.8 to 2.05 ms per global block for 64 inputs over
  123k rows; `--attbench ROWS` times it alone on random caches): the caches are laid out
  [tile][head][16-column group][lane], so the 32 lanes of a load read 512 consecutive bytes (it was
  [lane][group], 32 separate cache lines per load, and the loads, not the products, set the pace); and a
  block holds eight inputs as eight warps that go through the same rows together, so a row is fetched
  from memory once per block and the other warps find it in the multiprocessor's cache. Tiles that an
  input sees whole skip the masks, and the weight sums come from one more product with a matrix of ones.
  This is 60 TFLOPS of the roughly 220 the card's tensor cores reach on products alone; what is left is
  the chain of eight dependent products per tile and the 16 blocks a multiprocessor runs at a time.
  `MUSE_ATT_DUMP=check` compares the output for the last pass with a plain double-precision sum (2e-5
  relative at 77k rows); `MUSE_ATT_DUMP=DIR` writes the scores.
* **Drafter extras**: `k_h_gemm` (half weights x half inputs on tensor cores, for the convolution
  projections and the selector gate), `k_dconv`, two-stage `k_topk1`/`k_topk2` (top k of every 4096-value chunk, then of the chunk
  winners; also used for the target's top-k logits, so a pass downloads k candidates per position instead
  of 202,048 logits).

History: the first multi-token kernels used the half-precision tensor-core mode and dequantised every
weight on each pass (77 ms for 16 tokens); the integer mode plus the tile layout replaced them (40 ms).

## Checks

* `--verify N`: CPU reference (`src/cpu.rs`, f32) against CUDA, token by token. With `--act f32` the
  worst relative logit error is 4e-3 (attention is half precision; it was 3e-5 with f32 attention).
  `MUSE_SWA=16 --verify 95` wraps the cache ring: 1.3e-3, no drift.
* `--selfcheck B`: single-token passes against passes of B tokens. In the default mode the difference
  is exactly 0 for B = 5, 16 and 32; `--nll` gives 1.10384 with 1-token and with 16-token passes.
* **Drafter loop is lossless**: greedy output with the drafter is byte-identical to `--no-draft` at
  default settings on three prompts, one of them at 4.5k tokens of context. This covers rollback, the
  rings and the feature capture.
* The drafter itself has no reference to compare against here; its evidence is the acceptance rate.
  The sampling path (temperature above 0) has no test of its own.
* `MUSE_KCHECK=1`: the same input through the plain and the tensor-core kernel (max difference 4e-6 on
  outputs of rms 2: float summation order only).
* `--nll`: mean next-token NLL of a text (`MUSE_NLL_B=B` for B-token passes); `--bench`: pass costs.

## Options and environment

`--ctx N` (default 8192), `--effort low|medium|high|xhigh` (the template's "Reasoning strength" 8 / 32 /
256 / 512; the model's own default is xhigh), `--system`, `--raw`, `--temp` (default 1.0; 0 = greedy),
`--top-k` 64 (values above 64 are capped at 64), `--top-p` 0.95, `--seed`, `--hide-think`,
`--draft FILE`, `--no-draft`, `--draft-len N`, `--profile`, `--ids`.
`--state FILE` (see above), `MUSE_PREFILL_B` (tokens per prefill pass, default 64), `--chunks DIR`, `MUSE_ATT_PARTS` (attention parts per cache, default 128), `MUSE_ATT_IG` (inputs per attention block, default 8), `--page ROWS` with `MUSE_PAGE_RECALL`, `MUSE_PAGE_MIN` (least similarity, 0.55), `MUSE_PAGE_MAX`, `MUSE_SEAM` (tokens re-read after chunked ingestion, default 2048), `MUSE_SEAM_FULL=0`, `MUSE_IMMA_MIN=0` (plain kernel only; passes are
then limited to 16 tokens).

## Not done

* **Single-token passes** got 10% slower (29.6 ms, was 26.7) with the tile layout; only decode without
  a drafter sees it. A dedicated one-input kernel on the new layout could win that back.
* **Draft length on prose**: acceptance is about 30% of drafted tokens there because verifying 7 drafts
  costs the same as verifying 1; the drafter's block could be made smaller for such text (saves 1 to 2 ms
  a cycle).
* **First exact read of a very long context** stays minutes: 1.85 ms per token in the weight products
  plus attention over the growing history. Blocking the weight kernel for large batches (the activations
  of 64 inputs no longer fit the first-level cache) might gain up to 1.5x.
* **Chunked ingestion is not evaluated beyond recall tests** (see above).
* **INT4 global KV** (the model card's scheme) would roughly quadruple the context that fits; not
  implemented. Contexts above 321k tokens were allocated but not run.
* Vision (`mmproj`), tools in the chat template, multi-turn chat state.
* The tokenizer is a port of llama.cpp's o200k-style splitter with `ignore_merges`; it has not been
  compared token by token against the reference implementation.
