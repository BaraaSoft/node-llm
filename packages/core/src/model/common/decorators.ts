import * as tf from "@tensorflow/tfjs-core";
import { BaseModule } from "./baseModule";

/**
 * Decorator forms of the bookkeeping `BaseModule` already does.
 *
 * Both are optional. `this.trainable(init.zeros(n))` and `this.register(child)` keep
 * working exactly as before; these only move the same calls out of the constructor body.
 *
 * These are the legacy (`experimentalDecorators`) form rather than the Stage 3 proposal,
 * because Vite transforms with Oxc, which does not lower the newer syntax.
 */

/**
 * `BaseModule.trainable` is protected, which is right for subclasses but puts it out of reach
 * of a decorator defined outside the class. The method exists at runtime, so the setter
 * reaches it through this shape.
 */
interface Owner {
  trainable(initializer: () => tf.Tensor): tf.Variable;
}

/**
 * An `Initializer` is declared as a `tf.Variable` but is a function until something
 * builds it, so this is the one check that tells the two apart.
 */
function isInitializer(value: unknown): value is () => tf.Tensor {
  return typeof value === "function";
}

/**
 * Property decorator: assign an initializer, read back a registered variable.
 *
 * ```ts
 * class LayerNorm extends BaseModule {
 *   @Trainable() scale: tf.Variable;
 *
 *   constructor(embDim: number) {
 *     super();
 *     this.scale = init.ones(embDim);
 *   }
 * }
 * ```
 *
 * The setter runs the initializer through `BaseModule.trainable`, so the variable is built inside
 * a `tf.tidy` and added to `weights` exactly as a direct call would do.
 *
 * Assign an `Initializer` from `init`. It is typed as the variable it becomes, which is
 * what lets the assignment compile; the setter throws if it receives anything else.
 *
 * This relies on `useDefineForClassFields: false` in the base tsconfig. Under define
 * semantics the declared field would be emitted as an own property that shadows the
 * prototype accessor installed here, and the setter would never run.
 */
export function Trainable() {
  return (target: object, propertyKey: string | symbol): void => {
    // The accessor lives on the prototype, so the value it guards has to live on the
    // instance. One symbol per decorated property keeps instances independent.
    const store = Symbol(`trainable:${String(propertyKey)}`);

    Object.defineProperty(target, propertyKey, {
      configurable: true,
      enumerable: true,

      get(this: Record<symbol, tf.Variable>): tf.Variable {
        return this[store];
      },

      set(this: Record<symbol, tf.Variable>, value: unknown): void {
        if (!isInitializer(value)) {
          throw new TypeError(
            `@Trainable() property "${String(propertyKey)}" needs an initializer from ` +
              `\`init\`, such as init.zeros(embDim). Got ${typeof value}.`,
          );
        }

        this[store] = (this as unknown as Owner).trainable(value);
      },
    });
  };
}

/** Marks an already-wrapped `forward`, so decorating a subclass cannot nest tidies. */
const WRAPPED = Symbol("tidyWrapped");

type Forward = (...args: unknown[]) => tf.Tensor;

/**
 * Replace the class's `forward` with one that runs the original inside a `tf.tidy`.
 *
 * The intermediates a forward pass creates belong to that call. Nothing registers them,
 * so without a tidy every call leaks them, and the leak grows with each pass.
 *
 * The wrapper goes on the subclass the decorator returns, leaving the original in place
 * further up the chain, so a `super.forward(...)` call still reaches the plain maths.
 */
function tidyForward(prototype: object): void {
  const original = (prototype as { forward?: Forward }).forward;
  if (typeof original !== "function" || WRAPPED in original) return;

  const wrapped: Forward = function (this: object, ...args: unknown[]) {
    return tf.tidy(() => original.apply(this, args));
  };
  Object.defineProperty(wrapped, WRAPPED, { value: true });

  Object.defineProperty(prototype, "forward", {
    configurable: true,
    writable: true,
    value: wrapped,
  });
}

/**
 * Class decorator: register every child layer, and run `forward` inside a `tf.tidy`.
 *
 * ```ts
 * @Module
 * class FeedForward extends BaseModule {
 *   private readonly gelu: GELU;
 *
 *   constructor(config: FeedForwardConfig) {
 *     super();
 *     this.gelu = new GELU(); // no this.register(...) needed
 *   }
 *
 *   forward(x: tf.Tensor3D): tf.Tensor3D {
 *     return project(this.gelu.forward(...)); // no tf.tidy(...) needed
 *   }
 * }
 * ```
 *
 * Registration runs after the constructor body and picks up any property holding a
 * `BaseModule`, or an array of them, which covers the stacked-heads case. It is idempotent,
 * so a class can still call `this.register(...)` by hand where that reads better.
 *
 * Without this decorator a layer keeps both jobs: call `this.register(...)` for children,
 * and wrap `forward` in your own `tf.tidy` or it will leak on every pass.
 *
 * Two things the wrapped `forward` cannot do: be `async`, or return something other than
 * a tensor. `tf.tidy` rejects both, so such a layer should skip the decorator.
 */
// biome-ignore lint/suspicious/noExplicitAny: a mixin base must accept any[] (TS2545).
export function Module<T extends new (...args: any[]) => BaseModule>(Base: T): T {
  const Registered = class extends Base {
    // biome-ignore lint/suspicious/noExplicitAny: forwarded straight to the base.
    constructor(...args: any[]) {
      super(...args);

      for (const value of Object.values(this)) {
        if (value instanceof BaseModule) {
          this.register(value);
        } else if (Array.isArray(value)) {
          for (const item of value) if (item instanceof BaseModule) this.register(item);
        }
      }
    }
  };

  tidyForward(Registered.prototype);

  // Without this the class reports as "Registered" in stack traces and devtools.
  Object.defineProperty(Registered, "name", { value: Base.name });
  return Registered;
}
