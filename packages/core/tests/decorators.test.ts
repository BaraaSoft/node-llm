import "@tensorflow/tfjs-backend-cpu";
import * as tf from "@tensorflow/tfjs-core";
import { beforeAll, describe, expect, it } from "vitest";
import { BaseModule, init, Module, Trainable } from "../src/model/index";

/**
 * The decorators are an optional spelling of what `BaseModule` already does. These tests pin
 * down that both spellings produce the same thing: registered variables, collected
 * weights, and nothing left behind after `dispose()`.
 */

/** Written the direct way, with explicit calls. */
class PlainLayer extends BaseModule {
  readonly scale: tf.Variable;
  readonly shift: tf.Variable;

  constructor(size: number) {
    super();
    this.scale = this.trainable(init.ones(size));
    this.shift = this.trainable(init.zeros(size));
  }
}

/** The same layer written with the decorator. */
class DecoratedLayer extends BaseModule {
  @Trainable() scale: tf.Variable;
  @Trainable() shift: tf.Variable;

  constructor(size: number) {
    super();
    this.scale = init.ones(size);
    this.shift = init.zeros(size);
  }
}

@Module
class Parent extends BaseModule {
  readonly child: DecoratedLayer;
  readonly heads: PlainLayer[];

  constructor() {
    super();
    this.child = new DecoratedLayer(4);
    this.heads = [new PlainLayer(2), new PlainLayer(2)];
  }
}

describe("BaseModule decorators", () => {
  beforeAll(async () => {
    await tf.setBackend("cpu");
    await tf.ready();
  });

  it("builds the same weights either way", () => {
    const plain = new PlainLayer(4);
    const decorated = new DecoratedLayer(4);

    expect(decorated.weights).toHaveLength(plain.weights.length);
    expect(decorated.scale.shape).toEqual(plain.scale.shape);
    expect(Array.from(decorated.scale.dataSync())).toEqual([1, 1, 1, 1]);
    expect(Array.from(decorated.shift.dataSync())).toEqual([0, 0, 0, 0]);

    plain.dispose();
    decorated.dispose();
  });

  it("stores a real variable, not the recipe that was assigned", () => {
    const layer = new DecoratedLayer(3);

    expect(typeof layer.scale).not.toBe("function");
    expect(layer.scale.shape).toEqual([3]);
    expect(layer.weights).toContain(layer.scale);

    layer.dispose();
  });

  it("keeps instances independent", () => {
    const a = new DecoratedLayer(2);
    const b = new DecoratedLayer(5);

    expect(a.scale.shape).toEqual([2]);
    expect(b.scale.shape).toEqual([5]);
    expect(a.scale).not.toBe(b.scale);

    a.dispose();
    b.dispose();
  });

  it("rejects a value that is not an initializer", () => {
    class Broken extends BaseModule {
      @Trainable() scale: tf.Variable;

      constructor() {
        super();
        this.scale = tf.variable(tf.ones([2]));
      }
    }

    expect(() => new Broken()).toThrow(/needs an initializer from `init`/);
  });

  it("auto-registers child layers, including arrays of them", () => {
    const parent = new Parent();

    // Two from the child, two from each of the two heads.
    expect(parent.weights).toHaveLength(6);
    expect(parent.weights).toContain(parent.child.scale);
    expect(parent.weights).toContain(parent.heads[0].scale);

    parent.dispose();
  });

  it("does not double-register a child that was registered by hand", () => {
    @Module
    class Eager extends BaseModule {
      readonly child: PlainLayer;

      constructor() {
        super();
        this.child = this.register(new PlainLayer(2));
      }
    }

    const eager = new Eager();
    expect(eager.weights).toHaveLength(2);
    eager.dispose();
  });

  it("keeps the class name for stack traces", () => {
    expect(Parent.name).toBe("Parent");
  });

  it("runs forward inside a tidy, so a pass leaks nothing", () => {
    @Module
    class Untidied extends BaseModule {
      @Trainable() private readonly w: tf.Variable;

      constructor() {
        super();
        this.w = init.ones(4);
      }

      // Deliberately written without a tf.tidy of its own.
      forward(x: tf.Tensor1D): tf.Tensor1D {
        const scaled = tf.mul(x, this.w);
        return tf.add(scaled, 1) as tf.Tensor1D;
      }
    }

    const layer = new Untidied();
    const x = tf.ones<tf.Rank.R1>([4]);
    layer.forward(x).dispose(); // warm up

    const before = tf.memory();
    for (let i = 0; i < 5; i++) layer.forward(x).dispose();
    expect(tf.memory().numTensors).toBe(before.numTensors);

    // The returned tensor still has to survive the tidy.
    const out = layer.forward(x);
    expect(Array.from(out.dataSync())).toEqual([2, 2, 2, 2]);

    tf.dispose([x, out]);
    layer.dispose();
  });

  it("leaves forward alone without the decorator, so the layer must tidy itself", () => {
    class Undecorated extends BaseModule {
      forward(x: tf.Tensor1D): tf.Tensor1D {
        const doubled = tf.mul(x, 2);
        return tf.add(doubled, 1) as tf.Tensor1D;
      }
    }

    const layer = new Undecorated();
    const x = tf.ones<tf.Rank.R1>([4]);
    layer.forward(x).dispose(); // warm up

    const before = tf.memory();
    for (let i = 0; i < 5; i++) layer.forward(x).dispose();

    // One intermediate per pass, left behind because nothing wrapped the call.
    expect(tf.memory().numTensors - before.numTensors).toBe(5);

    tf.dispose(x);
    layer.dispose();
  });

  it("leaves no tensors behind after dispose", () => {
    const before = tf.memory();

    const parent = new Parent();
    parent.dispose();
    parent.dispose(); // idempotent

    const after = tf.memory();
    expect(after.numTensors).toBe(before.numTensors);
    expect(after.numBytes).toBe(before.numBytes);
  });
});
