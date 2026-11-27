import { DataLoader, FeedForward, GELU, LayerNorm, LlmDataset } from "@node-llm/core";
import * as tf from "@tensorflow/tfjs-node";
import { encode as gptEncode } from "gpt-tokenizer";

/**
 * Chapter 4, Lesson 3: the GELU feed-forward network.
 *
 * Two parts. First the activation on its own: the same inputs through ReLU and GELU, so
 * the hard filter and the soft one sit next to each other.
 *
 * Then the network in place, on the same path as the earlier lessons. Real tokens flow
 * through the Dataset and DataLoader, get embedded into [batch, seqLen, embDim], pass
 * through LayerNorm, and land in the feed-forward network, which expands to four times
 * the embedding size and compresses back.
 *
 * Importing `@tensorflow/tfjs-node` registers the backend that tensor ops need.
 */
const round = (v: number): number => Number(v.toFixed(4));

/** Copy a tensor's numbers into a plain array, rounded so a row prints on one line. */
const readValues = (t: tf.Tensor): number[] => Array.from(t.dataSync()).map(round);

/**
 * Cut out the first token of the first sequence: a [1, 1, embDim] tensor.
 *
 * `tf.slice` takes a start position and a size, not a start and an end, so [0, 0, 0]
 * plus [1, 1, embDim] reads as "first sequence, first token, every feature".
 * The caller owns the result and has to dispose it.
 */
const firstToken = (t: tf.Tensor3D): tf.Tensor3D => tf.slice(t, [0, 0, 0], [1, 1, t.shape[2]]);

/** The lesson's table: the same inputs through ReLU and through both forms of GELU. */
function printActivationTable(): void {
  const inputs = [-3, -1, -0.5, 0, 0.5, 1, 3];

  const outputs = tf.tidy(() => {
    const x = tf.tensor1d(inputs);
    return {
      relu: Array.from(tf.relu(x).dataSync()),
      exact: Array.from(new GELU().forward(x).dataSync()),
      tanh: Array.from(new GELU({ approximate: true }).forward(x).dataSync()),
    };
  });

  console.log("input     ReLU      GELU   GELU (tanh)");
  inputs.forEach((input, i) => {
    console.log(
      [
        input.toFixed(1).padStart(5),
        outputs.relu[i].toFixed(4).padStart(9),
        outputs.exact[i].toFixed(4).padStart(9),
        outputs.tanh[i].toFixed(4).padStart(13),
      ].join(""),
    );
  });
}

function main(): void {
  console.log("ReLU flattens every negative input. GELU lets part of the small ones through.\n");
  printActivationTable();

  const ids = gptEncode("Life is like box of chocolate you never knew what you gonna get");

  const vocabSize = 50257; // GPT-2 BPE vocabulary
  const embDim = 8; // tiny for a readable demo; GPT-2 small uses 768
  const contextSize = 4; // tokens per chunk

  const dataset = new LlmDataset(ids, contextSize, contextSize);
  const loader = new DataLoader(dataset, { batchSize: 2, asTensors: true });

  // The token embedding table, learned during training.
  const tokenEmbedding = tf.randomNormal([vocabSize, embDim]);

  // The block runs LayerNorm first, then the feed-forward network.
  const norm = new LayerNorm({ embDim });
  const ffn = new FeedForward({ embDim });

  for (const batch of loader) {
    const x = tf.gather(tokenEmbedding, batch.inputs) as tf.Tensor3D;
    const normalized = norm.forward(x);
    const out = ffn.forward(normalized);

    console.log("\nembedded input shape:", x.shape); // [batchSize, contextSize, embDim]
    console.log("hidden width inside the network:", ffn.hiddenDim); // embDim * 4
    console.log("feed-forward output shape:", out.shape); // back to the input shape

    const tokenIn = firstToken(normalized);
    const tokenOut = firstToken(out);

    // One token at a time: pulled out of the batch and run alone, it comes back the same.
    const alone = ffn.forward(tokenIn);

    console.log("first token, in :", readValues(tokenIn));
    console.log("first token, out:", readValues(tokenOut));
    console.log("same token, run on its own:", readValues(alone));

    tf.dispose([batch.inputs, batch.targets, x, normalized, out, tokenIn, tokenOut, alone]);
    break; // one batch is enough for the demo
  }

  const params = ffn.weights.reduce((total, w) => total + w.size, 0);
  console.log(`\ntrainable parameters: ${params}`); // two weight matrices plus two biases

  // Tensors are not garbage-collected, so dispose once done.
  norm.dispose();
  ffn.dispose();
  tf.dispose(tokenEmbedding);
}

main();
