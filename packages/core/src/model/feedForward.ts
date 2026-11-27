import * as tf from "@tensorflow/tfjs-core";
import { project } from "./attention/utils";
import { Module } from "./module";

export interface GeluConfig {
  /**
   * Use the tanh approximation instead of the exact erf form. GPT-2 was trained with the
   * approximation, so match it when loading those weights. Defaults to false.
   */
  approximate?: boolean;
}

/**
 * Chapter 4, lesson 3: the GELU activation.
 *
 * GELU scales every input by how likely it is under a standard normal curve:
 *   gelu(x) = x * Phi(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
 *
 * Unlike ReLU there is no corner. A slightly negative value keeps a fraction of itself,
 * and a gradient with it, while a value far below zero is suppressed to almost nothing.
 *
 * Elementwise, so it holds no weights and works on a tensor of any rank.
 */
export class GELU extends Module {
  private readonly approximate: boolean;

  constructor(config: GeluConfig = {}) {
    super();
    this.approximate = config.approximate ?? false;
  }

  forward<T extends tf.Tensor>(x: T): T {
    return tf.tidy(() => {
      if (this.approximate) {
        // 0.5x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
        const inner = tf.mul(Math.sqrt(2 / Math.PI), tf.add(x, tf.mul(0.044715, tf.pow(x, 3))));
        return tf.mul(tf.mul(0.5, x), tf.add(1, tf.tanh(inner))) as T;
      }

      // Phi(x), the standard normal CDF, written out in terms of erf.
      const cdf = tf.mul(0.5, tf.add(1, tf.erf(tf.div(x, Math.SQRT2))));
      return tf.mul(x, cdf) as T;
    });
  }
}

export interface FeedForwardConfig {
  /** Number of features per token (the embedding size). Also the output size. */
  embDim: number;
  /** How much wider the hidden layer is than `embDim`. Defaults to 4, as in GPT-2. */
  expansion?: number;
  /** Use the tanh approximation of GELU. Defaults to false. */
  approximateGelu?: boolean;
}

/**
 * Chapter 4, lesson 3: the position-wise feed-forward network.
 *
 * Expand, activate, compress:
 *   [batch, seqLen, embDim] -> [batch, seqLen, embDim * expansion] -> GELU -> [batch, seqLen, embDim]
 *
 * The two projections are shared across every position, and nothing in here mixes one
 * token with another, so each token is transformed on its own. Mixing is attention's job.
 */
export class FeedForward extends Module {
  /** Width of the hidden layer, `embDim * expansion`. */
  readonly hiddenDim: number;

  private readonly wIn: tf.Variable;
  private readonly bIn: tf.Variable;
  private readonly wOut: tf.Variable;
  private readonly bOut: tf.Variable;
  private readonly gelu: GELU;

  constructor(config: FeedForwardConfig) {
    super();
    const { embDim, expansion = 4, approximateGelu = false } = config;
    this.hiddenDim = embDim * expansion;
    this.gelu = this.register(new GELU({ approximate: approximateGelu }));

    // Same 1/sqrt(fanIn) init as the attention projections.
    this.wIn = this.trainable(() =>
      tf.mul(tf.randomNormal([embDim, this.hiddenDim]), embDim ** -0.5),
    );
    this.bIn = this.trainable(() => tf.zeros([this.hiddenDim]));
    this.wOut = this.trainable(() =>
      tf.mul(tf.randomNormal([this.hiddenDim, embDim]), this.hiddenDim ** -0.5),
    );
    this.bOut = this.trainable(() => tf.zeros([embDim]));
  }

  forward(x: tf.Tensor3D): tf.Tensor3D {
    return tf.tidy(() => {
      const hidden = project(x, this.wIn as tf.Tensor2D, this.bIn as tf.Tensor1D);
      const activated = this.gelu.forward(hidden);
      return project(activated, this.wOut as tf.Tensor2D, this.bOut as tf.Tensor1D);
    });
  }
}
