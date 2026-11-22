import { DataLoader, LayerNorm, LlmDataset } from "@node-llm/core";
import * as tf from "@tensorflow/tfjs-node";
import { encode as gptEncode } from "gpt-tokenizer";

/**
 * Chapter 4, Lesson 2: layer normalization.
 *
 * The same full path as the attention lessons: real tokens flow through the Dataset and
 * DataLoader as batched tensors, then get embedded into [batch, seqLen, embDim].
 *
 * To show what LayerNorm is for, we stretch and shift the embeddings first, the way a
 * stack of layers would drift them, then normalize and compare the per-token statistics.
 *
 * Importing `@tensorflow/tfjs-node` registers the backend that tensor ops need.
 */
const round = (v: number): number => Number(v.toFixed(4));

/** Print the mean and variance of every token's row of features. */
function printRowStats(label: string, t: tf.Tensor3D): void {
  const { mean, variance } = tf.moments(t, -1);
  console.log(label);
  console.log("  mean:", Array.from(mean.dataSync()).map(round));
  console.log("  var :", Array.from(variance.dataSync()).map(round));
  tf.dispose([mean, variance]);
}

function main(): void {
  const ids = gptEncode("Life is like box of chocolate you never knew what you gonna get");

  const vocabSize = 50257; // GPT-2 BPE vocabulary
  const embDim = 8; // tiny for a readable demo; GPT-2 small uses 768
  const contextSize = 4; // tokens per chunk

  // Chunk the tokens and batch them as tensors, exactly as in the DataLoader lesson.
  const dataset = new LlmDataset(ids, contextSize, contextSize);
  const loader = new DataLoader(dataset, { batchSize: 2, asTensors: true });

  // The token embedding table, learned during training.
  const tokenEmbedding = tf.randomNormal([vocabSize, embDim]);

  const norm = new LayerNorm({ embDim });

  for (const batch of loader) {
    // Embed every token id in the batch. Shape [batchSize, contextSize, embDim].
    const x = tf.gather(tokenEmbedding, batch.inputs) as tf.Tensor3D;

    // Pretend a few layers have already run: the rows got stretched and pushed off-center.
    const drifted = tf.add(tf.mul(x, 7), 3) as tf.Tensor3D;

    // One LayerNorm puts every row back on mean 0 and variance 1.
    const normalized = norm.forward(drifted);

    console.log("batch ids shape:", batch.inputs.shape); // [batchSize, contextSize]
    console.log("embedded input shape:", x.shape); // [batchSize, contextSize, embDim]
    console.log("normalized shape:", normalized.shape); // unchanged by LayerNorm

    printRowStats("before LayerNorm (drifted):", drifted);
    printRowStats("after LayerNorm:", normalized);

    console.log(
      "first token, before:",
      Array.from(drifted.slice([0, 0, 0], [1, 1, embDim]).dataSync()).map(round),
    );
    console.log(
      "first token, after :",
      Array.from(normalized.slice([0, 0, 0], [1, 1, embDim]).dataSync()).map(round),
    );

    tf.dispose([batch.inputs, batch.targets, x, drifted, normalized]);
    break; // one batch is enough for the demo
  }

  // Tensors are not garbage-collected, so dispose once done.
  norm.dispose();
  tf.dispose(tokenEmbedding);
}

main();
