import * as tf from "@tensorflow/tfjs-core";

/**
 * A marker that exists only in the type system, never at runtime. It is what separates
 * an `Initializer` from the `tf.Variable` it is otherwise shaped like.
 */
declare const INITIALIZER_BRAND: unique symbol;

/**
 * Instructions for building a trainable weight: its shape and its starting values, not
 * the weight itself.
 *
 * At runtime this is a function that builds a tensor when called. Keeping it unbuilt is
 * the point: `BaseModule.trainable` calls it inside a `tf.tidy`, so the temporary tensors
 * used to produce the weight are freed instead of living as long as the model.
 *
 * The declared type is `tf.Variable`, the thing it is about to become, because that is
 * what lets it be assigned straight to an `@Trainable()` property:
 *
 * ```ts
 * this.scale = this.trainable(init.ones(embDim)); // explicit
 * this.scale = init.ones(embDim);                 // via @Trainable()
 * ```
 *
 * `INITIALIZER_BRAND` keeps that substitution one-way. An `Initializer` is accepted
 * wherever a `tf.Variable` is wanted, but a real `tf.Variable` is rejected wherever an
 * `Initializer` is wanted, so the two cannot be swapped by accident.
 *
 * Always hand one straight to `BaseModule.trainable` or to an `@Trainable()` property.
 * Holding on to one and reading tensor data off it fails, because until something builds
 * it there is no tensor to read.
 */
export type Initializer = tf.Variable & { readonly [INITIALIZER_BRAND]: true };

/**
 * Present a tensor-building function as the `Initializer` it serves as.
 *
 * The only place in the codebase where the two views of this value meet.
 */
function asInitializer(buildTensor: () => tf.Tensor): Initializer {
  return buildTensor as unknown as Initializer;
}

/**
 * Starting values for trainable weights, the counterpart of PyTorch's `nn.init`.
 *
 * Every entry returns an `Initializer` rather than a tensor, so nothing is allocated
 * until a `BaseModule` builds it inside a `tf.tidy`.
 */
export const init = {
  /**
   * A weight matrix of shape `[fanIn, fanOut]`, drawn from a normal distribution and
   * scaled by `1 / sqrt(fanIn)`.
   *
   * The scaling keeps the size of the activations roughly steady as they pass through the
   * layer. Without it, a wide layer would hand the next one much larger numbers.
   */
  projection(fanIn: number, fanOut: number): Initializer {
    return asInitializer(() => tf.mul(tf.randomNormal([fanIn, fanOut]), fanIn ** -0.5));
  },

  /** A vector of zeros, the usual starting point for a bias or a shift. */
  zeros(size: number): Initializer {
    return asInitializer(() => tf.zeros([size]));
  },

  /** A vector of ones, the usual starting point for a scale. */
  ones(size: number): Initializer {
    return asInitializer(() => tf.ones([size]));
  },
};
