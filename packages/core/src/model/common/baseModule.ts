import * as tf from "@tensorflow/tfjs-core";
import type { Initializer } from "./init";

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
 *
 * What this class does NOT do is manage the tensors a forward pass creates. Those belong
 * to the call, not to the layer, so a `forward` has to clean up after itself with a
 * `tf.tidy`. Adding `@Module` to the class does that for you.
 */
export abstract class BaseModule {
  private readonly params: tf.Variable[] = [];
  private readonly children: BaseModule[] = [];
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
   * Build a trainable variable from an initializer and take ownership of it.
   *
   * `tf.variable(x)` keeps tracking `x` alongside the variable, and the two share one
   * buffer, so disposing the variable alone would leave those bytes allocated. `tf.tidy`
   * frees everything created inside it except variables, which is exactly the cleanup we
   * want, and it only works because the initializer is still unbuilt on the way in.
   */
  protected trainable(initializer: Initializer | (() => tf.Tensor)): tf.Variable {
    // An Initializer is a tensor-building function wearing the type of what it builds.
    const buildTensor = initializer as unknown as () => tf.Tensor;

    const variable = tf.tidy(() => tf.variable(buildTensor()));
    this.params.push(variable);
    return variable;
  }

  /**
   * Take ownership of a child layer, so its weights and its disposal come along.
   *
   * Registering the same child twice is a no-op, so a class can call this by hand and
   * still carry the `@Module` decorator without listing its children's weights twice.
   */
  protected register<T extends BaseModule>(child: T): T {
    if (!this.children.includes(child)) this.children.push(child);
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
