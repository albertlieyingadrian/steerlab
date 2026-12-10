# Paper notes: "Verbalizable Representations Form a Global Workspace in Language Models"

Gurnee, Sofroniew, et al. (Anthropic), July 2026. [arXiv 2607.15495](https://arxiv.org/abs/2607.15495) ·
[transformer-circuits.pub/2026/workspace](https://transformer-circuits.pub/2026/workspace/index.html) ·
code and prompt sets: [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) (Apache 2.0, commit
`581d398` used here) · fitted Qwen3.5-4B and Qwen3.6-27B lenses on Hugging Face (`neuronpedia/jacobian-lens`).

## The method in one paragraph

A transformer is a stack of layers that each add something to a running vector, the *residual stream*. The
**logit lens** reads a mid-stack vector by pretending it is already the last layer's vector and decoding it into
words. That works near the top and fails lower down, because each layer changes the "coordinate system". The
**Jacobian lens** fixes the coordinates first. For each layer `l` it computes one matrix,
`J_l = E[∂h_final / ∂h_l]`: how a small nudge to the layer-`l` vector moves the final-layer vector, averaged
over 1,000 chunks of ordinary web text, over every source position, and over that position plus every later one.
To read a vector `h` at layer `l`, apply `J_l`, then the model's own final norm and unembedding:
`lens(h) = softmax(W_U · norm(J_l h))`. The top tokens are the words that `h` is, on average, disposed to make the
model say, now or later.

Analogy: `J_l` is a pre-compiled "fast-forward" of the rest of the network, averaged over many inputs, so it
keeps what reliably reaches the output and averages away what one prompt happens to do.

## The J-space

Each vocabulary token `t` gets a direction at each layer, `v_t = (W_U J_l)[t]` (a "J-lens vector"). There are far
more tokens (about 150k) than dimensions (2,560 in Qwen3-4B), so these directions overlap. The paper calls the
set of points made of a few (k ≤ 25) of them, added with positive weights, the **J-space**, and finds those
points by sparse decomposition (gradient pursuit). The J-space part of an activation carries under 10% of its
variance.

## What the paper claims

1. **Verbal report.** On "Think of a {category}. Answer in one word.", the model's answer is visible in the lens
   just before it is said, and the lens ordering of 10 candidates correlates with the output ordering.
   **Swapping** the answer's lens coordinate for another candidate's (an exchange inside span{v_answer, v_other},
   applied at every workspace layer and every prompt position) makes the model name the other candidate. On
   Claude, pure J-lens vectors put the swap target in the top 5 on 88% of trials; the non-J-space part of a
   concept vector manages 5%. The model can also report a J-lens vector injected into its prompt when asked
   whether it notices an "injected thought".
2. **Directed modulation, internal reasoning, flexible generalization, selectivity.** The model can hold or
   suppress a concept on instruction, intermediate reasoning steps (the bridge entity in a two-hop question)
   show up and can be swapped to change the answer, the same vector works as an argument to many downstream
   "functions", and ablating the top J-space contents spares fluency and parsing but hurts multi-step reasoning.
3. **Structure.** Coherent content appears only in a middle band of layers (roughly 33% to 92% of depth), the
   space holds tens of concepts at once, and J-lens vectors connect to downstream weights more broadly than
   other directions ("broadcast").
4. **Better than the logit lens and the tuned lens at surfacing hidden intermediates** (Appendix A.6). On six
   prompt sets where the model must compute a concept it never writes (multihop bridge entities, the language of
   a non-English prompt, partial results in arithmetic, a rhyme word before it is reached, the intended word
   behind a typo, the concept a vignette evokes) the J-lens recovers more intermediates in its top-k at some
   layer, and its directions have larger causal effects (ablation KL, swap flips). It is *worse* than both at
   predicting the next token, which the authors call a feature.
5. **Uses.** Alignment audits (unspoken evaluation awareness and strategic reasoning), post-training puts the
   Assistant's point of view into the workspace, and "counterfactual reflection training" changes behaviour by
   training only what the model would say if interrupted.

## What is checkable on an open model at small scale

Claims 1 (decode + swap) and 4 (intermediates vs the logit lens) need only the lens and a forward pass, and the
authors released the exact prompt sets. The rest needs sparse decomposition, ablation suites, or Claude-internal
models. This reproduction tests claims 1 and 4 on Qwen3-4B-Instruct-2507, with random-matrix and wrong-prompt
controls the paper does not report, plus a free-form check (E3): does the lens read at a passage's last token
name the concept the model then says?

## Differences from the paper's setup to keep in mind

- Claude models (Sonnet 4.5, plus Haiku/Opus) vs a 4B open model; lenses fit on 1,000 sequences vs 400 here
  (the paper reports quality saturating fast, usable at about 100, §A.7).
- The paper's default lens targets the penultimate layer on Sonnet; the released code (and this run) targets the
  final layer. The paper reports these variants as close.
- Single-token concepts only, as in the paper; Qwen's tokenizer splits some of the released words, which are
  then skipped (counts reported).
