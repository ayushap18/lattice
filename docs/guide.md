# Lattice field guide

[Installation and overview](../README.md)  ·  [Example experiment](experiment.md)

Start Lattice with `python server.py --open` in the activated environment. Keep the terminal open while you work. Press Control-C there to stop the server. Once the packages and model are on disk, prompts and inference run locally. You can also launch **Start Lattice.command** from the repository root after setting up `.venv`.

## Try the layer 14 experiment

1. Open **Chat**, select the attention question from **Examples**, press Enter and wait for the reply. Choose **Compare → Try a layer 14 edit**. The stacked layers button on the left opens the tensor browser and edit history.
2. The edit zeroes all 3,670,016 weights of L14’s down projection. **Compare** shows the two replies and highlights their first differing output token. Click **First change** to inspect the preceding position, whose output predicted that token. The layer table compares the two recorded RMS values at the same position. After divergence, each model sees its own output history.
3. Click **Original** or **Edited** to switch the graph between runs. The weight editor always targets the current edits. When the pinned value differs from the checkpoint, the original appears below its label. Click a token in either reply to inspect the corresponding pass. For edit parameters and token IDs, open **Chat** and choose **Compare ↗**.
4. Use the edit checkbox or **Undo** to restore the baseline. **Save edits** keeps a compact JSON file. **Load edits** replaces the current set. **Export** can save the full edited checkpoint or the experiment log. The original checkpoint stays unchanged. Chat, edit history and unsaved changes disappear on reload.

## Read the 3D graph

Click one of the 24 layers in the upper stack. The selected layer expands in gold. The lower graph shows the selected token’s path inside that block. Drag to orbit and Shift-drag to pan. The curved arrow beside **Fit** switches between the perspective and front views. Use **Fit** to reset the camera.

- **Decoder lanes.** Before the first prompt, the lines in the layer strip illustrate model structure. On a recorded trace, the bright line follows the selected position and the dimmer lines follow up to four preceding positions. Their heights encode the attention and output RMS relative to each layer's input RMS.
- **Attention.** The source list selects up to five positions by the largest absolute coefficient across four heads. Use **Inspect** to change the head group or click a head to inspect all positions. Click a source to trace it. Full attention shows probabilities. Linear attention shows signed coefficients on values after convolution.
- **Feed-forward network.** Before generation, the graph displays checkpoint weights for channels 10–16 and neurons 22–30. After generation, the graph selects 7 of 1,024 normalized input channels, 9 of 3,584 gated neurons and 7 of 1,024 down-projection outputs by absolute activation. The full projections run before selection. Both input projections are visible. The branch menu sets the default input in the expanded neuron view. Both paths contribute to each gated neuron. Hover a line for its coordinates, weight, input and product. Click a colored MLP link to pin and edit it. Select its title to open the full neuron. For a pin outside the current sample the gold guide attaches to the projection. The graph describes the selected run. The editor always shows the currently enabled edits.
- **Reading the lines.** Mint marks positive terms and coral marks negative terms. Dashed lines indicate zero weights. Width varies with the square root of magnitude relative to the maximum in each bundle. Compare numbers across bundles. White arcs carry residuals. Neutral joins at addition and multiplication nodes represent model structure. The visible sample alone cannot reproduce a full layer sum or establish what caused a prediction.
- **Live and replay.** During generation the overview updates with the recorded token stream. The detail panel samples the starting layer roughly every 120 ms through sequence position 256. Its @ number identifies the one-based position shown. Use replay for long contexts or a different layer. Selecting a reply, position or layer reconstructs the corresponding graph from cached inputs and that run's weights. A single-position projection can differ slightly from a batched pass due to rounding.
- **Weight textures.** The overview uses 128 × 32 samples per projection from the current edit set. In each group of four, the first two plates show attention samples in blue and the other two show down-projection samples in violet. Hover a plate for its attention type. The fourth layer in each group uses full attention. A coral dot marks layers with enabled edits.

## Zoom and inspect a weight

1. Zoom in over a decoder layer, double-click it or use **Expand neurons**. The [direct 3D link](http://127.0.0.1:8974/#neurons) opens layer 14 at down-projection row 12, column 24. Opening the link leaves the weights unchanged.
2. Click any of the 3,584 points in the upper sheet or enter its zero-based neuron index in **N**. Drag to orbit. **All links** draws all 3,072 weights for the selected MLP neuron. This keeps the other neurons accessible without superimposing 11,010,048 lines. Each neuron receives 1,024 gate weights and 1,024 up weights and sends 1,024 down weights. Mint is positive, coral is negative, and gray is zero. Gold marks the selection.
3. Zoom closer or press **Values**. Scroll over the numbers to browse adjacent channels. Select **Gate** or **Up** to choose which incoming weights to label. Click a line, endpoint or label for its exact value. The labels are rounded for space. Use the channel field to reach an exact index. The tensor menu also offers attention, normalization and other layer weights by row.
4. Move the slider to preview a weight and release to apply. You can also type a value and press Enter. The model rounds to its storage precision. **Live edits** updates the comparison in chat. Use **Undo** to return to the previous edit state, or **Restore original** to write the checkpoint value at that coordinate. Save edits before closing the tab.
5. To reproduce the [single-weight test](experiment.md#single-weight-check), open the direct link, send the attention question from **Examples** and wait for the reply. Set the weight to 0.125. Inspect **Calculation** on the first prompt token. The projection changed from −0.1416015625 to −0.1064453125 in the test, even though the generated words stayed the same. Undo the edit when finished.

Scroll out at the center to return to all links. Choose **Layers** or press Escape to return to the overview. In 3D, **Go to** accepts `L14 N24` for neuron 24 or `L14 R12 C24` for one weight in the selected tensor type.

## Matrix and calculations

- Choose **Matrix** for a rectangular selection. **Edited**, **Original** and **Difference** change the matrix display. The last view shows edited minus original. These buttons leave the applied edits and active reply unchanged.
- Zoom into the matrix for a numbered grid. **123** goes directly to the selection. Grid labels round to the available space. Click a cell for the full value and change below the editor. Enter `L14 R12 C24` in **Go to** for the current tensor type or `L14 N2000-3000` for a range of MLP down-projection columns. **Fit** restores the full tensor. Zoom out from the full tensor to return to 3D.
- **Layer math** lists the formula, tensor shapes and counts. **Calculation** is available for MLP and attention input projections. It uses the selected reply’s recorded normalized input and run weights, even if a different matrix view is open. The dialog shows one term, the FP32 row sum and the BF16 projection recomputed for that position. Rounding and batched execution can affect the last digits. In an edited reply, the matching original position is included when available.
- The heatmap runs from purple for negative values to gold for positive values. Black marks zeros. Color clips at 2.65 times RMS or the largest magnitude, whichever is smaller. Large views sample up to 640 columns by 320 rows. Drag or type inclusive zero-based bounds. Edits cover every element within those bounds, including between samples. Vectors use one row. Convolution weights flatten their trailing dimensions.
- Scale, add, set and zero operations run in list order. The result rounds to the tensor's native precision after each edit. BF16 can hide very small changes. The embedding is shared with the output classifier.

## Chat and tokens

- Press Enter to send and Shift-Enter for a newline. Use the **+** beside the tabs for a fresh conversation with the current edits. Follow-up messages include the previous edited answer when a comparison is present. Both versions receive the same history. Use the pencil to replace the last question or the circular arrow beneath a reply to regenerate it. A draft stays separate from automatic reruns.
- Input tokens exclude the automatic chat wrapper. Select a chip to replace, insert, delete, or open its embedding row. Changing prompt text re-tokenizes it. The UI accepts 4,096 input tokens including prior turns and at most 1024 generated tokens. Only one generation runs at a time. The displayed rate includes prompt processing.
- This small model can give incorrect answers. Large edits can make generation incoherent. The comparison only tests the current prompt.

## Model files

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) uses the [MLX BF16 checkpoint](https://huggingface.co/mlx-community/Qwen3.5-0.8B-bf16) under Apache 2.0. The text model has 752,393,024 parameters. The original vision tensors are preserved when exporting the full checkpoint.

Tested here with Python 3.13, mlx 0.32.4, mlx-lm 0.32.2, tokenizers 0.23.3 and numpy 2.5.4. The browser frontend is plain HTML, JavaScript and CSS. The Python backend reads model/model.safetensors directly. The full export is a weights file. Use the original matching config and tokenizer with it.

## Trace a live generation

**Live edits** runs the model automatically after an edit is applied, toggled, loaded or undone. Rapid changes are combined over 220 ms. A comparison reuses an original run only when the conversation, prompt IDs, seed, temperature, top P and generation limit match. Use the arrow in the message box to send a new prompt. The generated text streams as tokens arrive. Colored highlights mark the first differing output ID. **Compare** displays both answers, while **Original** and **Edited** swap the active trace. The **Probabilities** view shows the first response probabilities. Clicking an output token pauses on its recorded pass. Its prediction came from the preceding context, and its own pass predicts the following token.

The trace includes every prompt, automatic chat-template and generated position. The GPU batches prompt positions. Live mode follows completed computations at display speed, so several tokens may arrive in a single screen frame. Replay animates measured events in order at an adjustable speed. Replay starts on the first user token. A changed reply pauses at the last shared token before the first difference. Move the slider to the beginning to include the opening template. In **Inspect**, select the token readout to jump to any position. The marker animates execution order. Its speed does not measure per-layer GPU timing. The two branches add their outputs sequentially.

**Inspect → Connections** opens a layer and head inspector after generation. The RMS table reports root mean square across the 1,024 channels for every layer. The output of one layer becomes the next layer's input. The delta compares RMS against the original at matching positions before the first token difference. After divergence, the contexts differ. P is the generated token's model probability before temperature and top-P sampling.

For full attention, the inspector reconstructs the causal softmax from recorded normalized inputs and the run's weights. For linear attention, it expands the gated memory recurrence backwards to compute signed mixing coefficients on post-convolution values. The convolution itself mixes up to four adjacent positions. These coefficients do not sum to one. Both views describe mixing before output gates and projection. They do not give causal attribution for the answer. Bars are relative to the largest absolute coefficient for that head. Select a source row to jump to that position.

Normalized inputs are cached in local server memory for head inspection. The cache is limited to ten runs or 512 MiB. Entries older than 30 minutes are evicted on the next lookup or insertion. If an old run has expired, rerun it. **Export → Experiment** includes the token IDs, per-position measurements, edit list and generation settings. Each frame contains the ID, text piece, role, 96 measurements in layer order, and for output tokens the probability. Each group of four measurements is input, attention, feed-forward and output RMS.

## Dark+ color key

The front view aligns tensor planes. In perspective, drag to change the camera angle. The following colors apply inside the expanded circuit.

| Element | Meaning |
| --- | --- |
| Blue and turquoise planes | Linear and full attention |
| Violet plane | Feed-forward network |
| Gold | Selected layer or connection |
| Mint and coral edges | Positive and negative terms in the overview, signed weights in the expanded view |
| Coral marker | Edited neuron or layer |

## Design references

The linked overview and layer detail draw on the multiscale approach in [BertViz](https://aclanthology.org/P19-3007/) and the graph hierarchy in [Model Explorer](https://research.google/blog/model-explorer/). The paths between computations draw on [Transformer Explainer](https://poloclub.github.io/transformer-explainer/). The displayed numerical values come from the local Qwen run.
