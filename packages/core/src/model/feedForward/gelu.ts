import * as tf from "@tensorflow/tfjs-core";
import { BaseModule } from "../common/baseModule";
import { Module } from "../common/decorators";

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
@Module
export class GELU extends BaseModule {
  private readonly approximate: boolean;

  constructor(config: GeluConfig = {}) {
    super();
    this.approximate = config.approximate ?? false;
  }

  forward<T extends tf.Tensor>(x: T): T {
    if (this.approximate) {
      // 0.5x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
      const inner = tf.mul(Math.sqrt(2 / Math.PI), tf.add(x, tf.mul(0.044715, tf.pow(x, 3))));
      return tf.mul(tf.mul(0.5, x), tf.add(1, tf.tanh(inner))) as T;
    }

    // Phi(x), the standard normal CDF, written out in terms of erf.
    const cdf = tf.mul(0.5, tf.add(1, tf.erf(tf.div(x, Math.SQRT2))));
    return tf.mul(x, cdf) as T;
  }
}
