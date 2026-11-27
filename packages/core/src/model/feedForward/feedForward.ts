import * as tf from "@tensorflow/tfjs-core";
import { project } from "../attention/utils";
import { init } from "../common/init";
import { Module } from "../common/module";
import { GELU } from "./gelu";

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

    // Expand on the way in, compress on the way out.
    this.wIn = this.trainable(init.projection(embDim, this.hiddenDim));
    this.bIn = this.trainable(init.zeros(this.hiddenDim));
    this.wOut = this.trainable(init.projection(this.hiddenDim, embDim));
    this.bOut = this.trainable(init.zeros(embDim));
  }

  forward(x: tf.Tensor3D): tf.Tensor3D {
    return tf.tidy(() => {
      const hidden = project(x, this.wIn as tf.Tensor2D, this.bIn as tf.Tensor1D);
      const activated = this.gelu.forward(hidden);
      return project(activated, this.wOut as tf.Tensor2D, this.bOut as tf.Tensor1D);
    });
  }
}
