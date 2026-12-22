# How one Qwen weight edit changed a response

The first difference was the fourth generated token. Qwen chose **transformer** (ID 41163) with its original weights and **model** (ID 1558) after the edit. Disabling the edit restored all 41 output IDs and all recorded RMS measurements to the saved precision.

## Reproduce the run

1. Open [Lattice Studio](http://127.0.0.1:8974/). Use Qwen3.5-0.8B with temperature 0, top P 0.9, seed 42 and a 110-token maximum. Generation ended before that limit.
2. Use the prompt below, then run it once with no edits.
3. With **Live edits** on, choose **Load edits** and select [L14-demo.json](../examples/L14-demo.json). This sets the entire 1,024 × 3,584 down projection of layer 14 to zero. It removes that layer’s feed-forward contribution for this run.
4. Choose **Compare** to read both answers. Select the third generated token, **the**, then **Connections**. This is the last shared input that produced different next-token choices. Select layer 14 for its measurements or layer 15 for the next full-attention head.
5. Uncheck the edit to restore the original response. Save your own edits before replacing a set.

## Prompt

> Explain how attention works in a transformer in two sentences.

## Recorded answers

**Original**

> Attention allows the transformer to weigh the importance of different input tokens by calculating the dot product between the query and key vectors, enabling the model to focus on specific parts of the input sequence while ignoring irrelevant information.

**Edited**

> Attention allows the model to weigh the importance of different input tokens by calculating a score based on the dot product of the query, key, and value vectors, enabling the model to focus on relevant information while ignoring irrelevant data.

Both runs produced a single sentence despite the two-sentence request. These are unmodified model outputs. The comparison measures the effect of an edit. The factual accuracy of each answer needs a separate check.

## Measurements

| Observation | Original | Edited | Restored |
|---|---:|---:|---:|
| First output token | Attention | Attention | Attention |
| Model probability of that token | 28.65% | 32.47% | 28.65% |
| L14 input RMS on “the” | 0.079379 | 0.079379 | 0.079379 |
| L14 attention RMS on “the” | 0.022713 | 0.022713 | 0.022713 |
| L14 feed-forward RMS on “the” | 0.043082 | 0 | 0.043082 |
| L14 output RMS on “the” | 0.096169 | 0.084851 | 0.096169 |
| Fourth token | transformer | model | transformer |
| Output tokens | 41 | 44 | 41 |
| Measured generation time | 1.044 s | 1.095 s | 1.042 s |

RMS measures the root mean square across the 1,024 channels. The matching prefix had unchanged measurements through the attention branch of L14. The first affected branch was the edited feed-forward output. Once the generated IDs diverged, later differences reflected both the edit and the different contexts. Times include prompt processing and tracing for these runs on this Mac. Model loading, preparing weight changes and browser rendering take additional time.

## Single-weight check

With the example question above, the first user token `Ex` had ID 814 at sequence position 4. Entering `L14 R12 C24` in **Go to** opened the down projection. The selected weight matched an independent read of the stored BF16 checkpoint. I set only that cell to 0.125 and checked the calculation for the same token. The generated IDs stayed the same.

| Quantity | Original | Edited |
|---|---:|---:|
| Weight at row 12, column 24 | −0.0002994537353515625 | 0.125 |
| Gated feature 24 | 0.279296875 | 0.279296875 |
| Product | −0.00008363649249076843 | 0.034912109375 |
| Recomputed row 12, BF16 | −0.1416015625 | −0.1064453125 |

The row changed by 0.03515625. A change in a hidden feature can leave the most likely next token unchanged.

## Validation

- All prompt and generated IDs aligned with their recorded positions. Each of the 65 positions in the original trace includes 96 measurements. Twelve positions came from the input, twelve from the chat template, and 41 from the output.
- Every layer’s output RMS matched the next layer’s input RMS. The edited feed-forward branch was zero at every recorded position.
- At sequence position 29 the inspector returned all 29 causal positions for each of the 336 heads across 24 layers. The 48 full-attention heads summed to one within tolerance. The other 288 heads produced finite signed mixing coefficients.
- A 555-token prompt crossed the prefill batch boundary without losing a position. An independent one-word question about the capital of Japan returned Tokyo.
- Run [the trace regression](../tests/trace.py) to repeat the three runs. The [Studio guide](guide.md) explains the frame format and playback controls.

## Connected graph checks

On the same test prompt I checked the graph at sequence position 29 across all 24 blocks. The displayed attention coefficients matched the head inspector. For each layer, I compared a gate, up and down edge with the projection calculator, covering 72 products. The first sampled live graph matched the replay graph for that position.

In the browser I followed the layer 14 up-projection link at row 1391, column 12. Its weight was −0.0263671875 and its input was −11.75. The product was 0.309814453125. The 3D editor opens that weight in place. The layer 14 demo removed all 63 displayed down-projection products. Switching to the original reply brought the connections back.

## In-place 3D checks

[Open the tested connection](http://127.0.0.1:8974/#neurons). The browser test zoomed into layer 6, counted 3,584 neuron points and 3,072 connections for one neuron, and selected the final neuron and output channel. It then repeated the layer 14 single-weight calculation above with Matrix closed. The live comparison regenerated and Undo restored the checkpoint value. The test also covered the slider, redo, zero, restore, gate and up projections, and the final row of the linear attention QKV projection.

For each of the 318 decoder tensors, a separate check compared the last displayed row or down-projection column with an independent safetensors read. All values matched. A single edit at the last coordinate rounded to the expected precision and left the other values of the tested row or column unchanged.
