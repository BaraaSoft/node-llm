import * as tf from "@tensorflow/tfjs-core";

/**
 * The base class every layer in the model extends, the counterpart of PyTorch's
 * `nn.Module`.
 *
 * A layer owns two kinds of things: its own trainable variables, and the child layers it
 * is built from. This class keeps track of both, so every layer gets `weights` and
 * `dispose()` for free instead of repeating them.
 *
 * Build parameters with `trainable()` and child layers with `register()`, and the
 * bookkeeping takes care of itself.
 */
export abstract class Module {
  private readonly params: tf.Variable[] = [];
  private readonly children: Module[] = [];
  private disposed = false;

  /**
   * Every trainable variable in this layer and in everything it owns.
   *
   * Walked on each access rather than cached, so a child added later is never missed.
   */
  get weights(): tf.Variable[] {
    return [...this.params, ...this.children.flatMap((child) => child.weights)];
  }

  /**
   * Create a trainable variable from an initializer and take ownership of it.
   *
   * `tf.variable(init)` keeps tracking `init` alongside the variable, and the two share
   * one buffer, so disposing the variable alone would leave those bytes allocated.
   * `tf.tidy` frees everything created inside it except variables, which is exactly the
   * cleanup we want.
   */
  protected trainable(init: () => tf.Tensor): tf.Variable {
    const variable = tf.tidy(() => tf.variable(init()));
    this.params.push(variable);
    return variable;
  }

  /** Take ownership of a child layer, so its weights and its disposal come along. */
  protected register<T extends Module>(child: T): T {
    this.children.push(child);
    return child;
  }

  /**
   * Free every variable this layer owns, children first.
   *
   * Tensors are not garbage-collected, so this has to be called explicitly. Calling it
   * more than once is safe.
   */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (const child of this.children) child.dispose();
    for (const param of this.params) param.dispose();
  }
}
