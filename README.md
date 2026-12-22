![Lattice — Trace tokens. Edit weights.](docs/lattice.svg)

# Lattice

**A local workbench for exploring Qwen3.5 on Apple silicon.** Follow a token through 24 decoder layers, select a connection in 3D, and change its weight. Compare the two replies at the first changed token and inspect the layer measurements that preceded it.

[Quick start](#quick-start) · [3D controls](#explore-a-layer) · [Recorded experiment](docs/experiment.md) · [Field guide](docs/guide.md) · [Tests](#verification)

![Lattice showing the original layer 14 trace, an edited down projection and measured differences between replies](docs/architecture.png)

## Quick start

Use an **Apple silicon Mac** with **Python 3.13** and a modern browser. The first setup downloads Python packages and approximately 1.73 GB of model files. No API key or JavaScript build step is required.

```sh
git clone https://github.com/ayushap18/lattice.git
cd lattice
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python server.py --open
```

Open [the workspace](http://127.0.0.1:8974/) or [the layer 14 weight editor](http://127.0.0.1:8974/#neurons). The server listens on the local loopback interface. Press Control-C in the terminal to stop it. After setup, double-click **Start Lattice.command** to launch it again.

The downloader verifies every file against a pinned [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3.5-0.8B-bf16/tree/3067585164dbcc505eec73d554349de6a27571a4). The model runs locally after setup. The current backend supports this text decoder only.

## Explore a layer

**3D** opens on layer 14 with one real checkpoint weight selected. Chat starts empty. Click a gate, up or down connection to pin it. Type a value and press Enter, or drag the slider and release. The title of the weight editor opens that neuron's full set of connections.

The **Chat** tab accepts text and token IDs. **Inspect** shows the selected tensor's equation, dimensions and head controls. **Compare** highlights the first differing output and reports original and edited RMS values at the selected position. The graph follows the selected reply. The editor always writes to the editable copy.

![Layer 14 at neuron 24 with its gate, up and down weights and the inline editor](docs/neuron.png)

| To inspect | In the workspace |
| --- | --- |
| A token | Click an input chip to edit its ID or an output token to pause its trace. |
| A decoder layer | Click a plate, then drag to orbit. Use the curved arrow beside **Fit** for a straight-on view. |
| A neuron | Double-click the layer or zoom in. Choose one of 3,584 points or enter its index. |
| A weight | Select a line, endpoint or label. **Values** enlarges adjacent channels. The editor shows the full value. |
| An edit | Type a value and press Enter, or release the slider. **Live edits** repeats the last prompt. **Undo** restores the previous edit state. |
| A region | In **Matrix**, drag a rectangle to scale, add, set or zero weights. Compare **Edited**, **Original** and **Difference**. |

**Save edits before reloading.** Edits and chat live in the tab. Save a small JSON patch to reuse an experiment or export a full edited checkpoint. The original weights stay on disk unchanged.

## One experiment, two scales

Chat starts empty. Choose the attention question from **Examples**, press Enter and wait for the reply. Open the pinned down-projection weight `L14 R12 C24` via its title. Set it to `0.125`. Select **Calculation** on the first user token. Undo the change, then choose **Compare → Try a layer 14 edit** to silence the entire down projection.

| Measured in the [example run](docs/experiment.md) | Original | One weight | Entire projection zeroed |
| --- | ---: | ---: | ---: |
| L14 down projection, row 12 on `Ex` | −0.14160 | −0.10645 | 0 |
| Fourth generated token | transformer | transformer | model |
| Generated tokens | 41 | 41 | 44 |

The single edit changed the internal calculation while preserving the generated text. The larger edit changed the fourth token. This result describes one prompt and checkpoint.

## How the trace works

![One Qwen decoder block with two residual additions, attention and a gated MLP](docs/decoder.svg)

- **Inference** runs on one MLX worker. [The tracer](trace_model.py) captures per-token layer measurements and caches normalized inputs for inspecting attention heads. Prompt processing is batched. Playback shows computation order at the selected speed. It does not measure GPU timing.
- **The [overview](decoder.js)** shows a sample of checkpoint weights before generation. During a trace it shows selected high-magnitude activations and their real products. Linear attention uses signed mixing coefficients. Full attention uses causal probabilities. These values alone cannot establish why the model chose a word.
- **The 3D editor** draws all 3,072 weights of the selected MLP neuron across its gate, up and down projections. Focusing one neuron at a time keeps the 11 million connections in each MLP readable. [The renderer](fan.js) uses perspective projection on Canvas 2D.
- **The local server** reads the checkpoint in read-only mode, rounds each operation to the tensor’s precision, and restores the original parameters after each run. See the [field guide](docs/guide.md) for limits, cache lifetime and export formats.

## Verification

Install the test dependencies in the same environment. Run the trace and browser checks one at a time while the local server is running.

```sh
python -m pip install -r tests/requirements.txt
python -m tests.weights
python -m tests.trace
```

The first check compares rows and columns from all 318 decoder tensors with an independent safetensors reader. The second runs the original, edited and restored prompts and checks 336 attention heads. Numerical regressions target the pinned BF16 release.

For the optional interaction test, use Node.js 22 and Playwright.

```sh
npm install --no-save --package-lock=false playwright@1.64.0
npx playwright install chromium
node tests/editor.cjs
```

## Model and references

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) is distributed separately under Apache 2.0. Lattice uses [MLX](https://github.com/ml-explore/mlx) and [MLX LM](https://github.com/ml-explore/mlx-lm). The [design references](docs/guide.md#design-references) cover the graph layout and attention views.
