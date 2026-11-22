import * as tf from "@tensorflow/tfjs-core";

export interface LayerNormConfig {
  /** Number of features per token (the embedding size). */
  embDim: number;
  /** Guard against dividing by zero when a row is completely flat. Defaults to 1e-5. */
  eps?: number;
}

/**
 * Chapter 4, lesson 2: layer normalization.
 *
 * Rewrites every token's row of features so it has mean 0 and variance 1, then applies a
 * learnable scale and shift:
 *   norm = (x - mean) / sqrt(var + eps)
 *   out  = scale * norm + shift
 *
 * The statistics are taken over the last axis, so each token is normalized on its own and
 * nothing depends on the rest of the batch.
 */
export class LayerNorm {
  readonly weights: tf.Variable[] = [];

  private readonly scale: tf.Variable;
  private readonly shift: tf.Variable;
  private readonly eps: number;

  constructor(config: LayerNormConfig) {
    const { embDim, eps = 1e-5 } = config;
    this.eps = eps;

    // Scale 1 and shift 0 leave the normalized row untouched, so training decides
    // whether a different center or spread works better.
    this.scale = tf.variable(tf.ones([embDim]));
    this.shift = tf.variable(tf.zeros([embDim]));
    this.weights.push(this.scale, this.shift);
  }

  forward(x: tf.Tensor3D): tf.Tensor3D {
    return tf.tidy(() => {
      // keepDims leaves the last axis as 1, so mean and variance broadcast back
      // across every feature of their own row.
      const { mean, variance } = tf.moments(x, -1, true);
      const norm = tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, this.eps)));
      return tf.add(tf.mul(norm, this.scale), this.shift) as tf.Tensor3D;
    });
  }

  dispose(): void {
    for (const w of this.weights) w.dispose();
  }
}
