import * as tf from "@tensorflow/tfjs-core";

/**
 * Starting values for trainable weights, the counterpart of PyTorch's `nn.init`.
 *
 * Each one returns a function rather than a tensor. `Module.trainable` calls it inside a
 * `tf.tidy`, so the temporary tensors used to build a weight are freed instead of hanging
 * around for the lifetime of the model.
 */
export const init = {
  /**
   * A weight matrix of shape `[fanIn, fanOut]`, drawn from a normal distribution and
   * scaled by `1 / sqrt(fanIn)`.
   *
   * The scaling keeps the size of the activations roughly steady as they pass through the
   * layer. Without it, a wide layer would hand the next one much larger numbers.
   */
  projection(fanIn: number, fanOut: number): () => tf.Tensor {
    return () => tf.mul(tf.randomNormal([fanIn, fanOut]), fanIn ** -0.5);
  },

  /** A vector of zeros, the usual starting point for a bias or a shift. */
  zeros(size: number): () => tf.Tensor {
    return () => tf.zeros([size]);
  },

  /** A vector of ones, the usual starting point for a scale. */
  ones(size: number): () => tf.Tensor {
    return () => tf.ones([size]);
  },
};
