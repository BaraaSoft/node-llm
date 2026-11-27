# `@node-llm/core`

The library behind the book: tokenizer, dataset, model layers, and the training loop.

This page covers the two decorators every layer uses: `@Module` and `@Trainable()`. The book
tells the same story with more context in
[the appendix](https://book.humanexperiences.io/appendix/decorators/).

## Why we need them

TensorFlow.js never frees tensors. You make one, it stays in memory until you dispose it.

A layer holds two kinds of tensors:

| Kind | Example | Should live |
| --- | --- | --- |
| **Weights** | `scale`, `shift`, `wIn` | As long as the model |
| **Intermediates** | values made inside a forward pass | Until the call returns |

Freeing them by hand means the same code in every layer. The decorators do it for you.

## `BaseModule`

Every layer extends `BaseModule`. It is our version of PyTorch's `nn.Module`.

It gives you:

- `weights`, every variable the layer owns, children included.
- `dispose()`, which frees all of them.
- `trainable()` and `register()`, the methods the decorators call for you.

`BaseModule` does not clean up a forward pass. `@Module` does that.

## `@Trainable()`

Mark the property, then assign a starting value:

```ts
@Trainable() private readonly scale: tf.Variable;

constructor(embDim: number) {
  super();
  this.scale = init.ones(embDim);
}
```

The weight is built, registered, and freed with the layer.

Without the decorator you make the call yourself:

```ts
this.scale = this.trainable(init.ones(embDim));
```

That call matters. `tf.variable(x)` keeps `x` alongside the new variable, and both share the
same memory. Free the variable and those bytes stay used. `trainable()` builds it inside a
`tf.tidy`, which releases them.

### Rules

- Assign a value from `init`: `init.ones(n)`, `init.zeros(n)`, `init.projection(fanIn, fanOut)`.
  Anything else throws.
- Assign it in the constructor.
- Declare the property with no value. The decorator puts a getter and setter there.

### `init.ones(n)` is not a tensor

It is a set of instructions. Nothing is allocated yet. The tensor is built later, inside a
`tf.tidy`, which is what makes the cleanup above work.

TypeScript types it as `tf.Variable` so the assignment compiles. Do not keep one or read values
off it. Pass it straight to a `@Trainable()` property.

## `@Module`

Put it on the class. It does two jobs.

**It finds your child layers.** Any property holding a layer, or an array of layers, is
registered once the constructor finishes. No `this.register(...)` calls:

```ts
@Module
export class FeedForward extends BaseModule {
  private readonly gelu: GELU;

  constructor(config: FeedForwardConfig) {
    super();
    this.gelu = new GELU();
  }
}
```

**It cleans up each forward pass.** It runs your `forward` inside a `tf.tidy`, so you write
plain maths:

```ts
forward(x: tf.Tensor3D): tf.Tensor3D {
  const hidden = project(x, this.wIn, this.bIn);
  const activated = this.gelu.forward(hidden);
  return project(activated, this.wOut, this.bOut);
}
```

`hidden` and `activated` are freed when the call returns. What you return is kept.

> [!IMPORTANT]
> `@Module` and `@Trainable()` free tensors for you. Without them, every call to `forward`
> leaks memory.

### When to skip it

`tf.tidy` cannot wrap a `forward` that is `async`, or one that returns something other than a
tensor. A layer like that leaves `@Module` off and does both jobs itself: `this.register(child)`
for its children, and its own `tf.tidy` in `forward`.

## A full layer

```ts
import * as tf from "@tensorflow/tfjs-core";
import { BaseModule, init, Module, Trainable } from "@node-llm/core";

@Module
export class Scaler extends BaseModule {
  @Trainable() private readonly weight: tf.Variable;

  constructor(size: number) {
    super();
    this.weight = init.ones(size);
  }

  forward(x: tf.Tensor1D): tf.Tensor1D {
    return tf.add(tf.mul(x, this.weight), 1) as tf.Tensor1D;
  }
}

const layer = new Scaler(4);
const x = tf.ones<tf.Rank.R1>([4]);
const out = layer.forward(x);

tf.dispose([x, out]); // yours
layer.dispose();      // frees the weight
```

`@Module` only covers tensors made inside `forward`. The input you pass in and the tensor you
get back are yours to dispose.

## Build setup

Both decorators are the **legacy** TypeScript form, not the new Stage 3 one. Two flags in
`tsconfig.base.json` make them work:

| Flag | Why |
| --- | --- |
| `experimentalDecorators: true` | Vite compiles with Oxc, which does not understand Stage 3 decorators |
| `useDefineForClassFields: false` | Without it, the declared property hides the setter `@Trainable()` installs, so the setter never runs |

Adding a new package? `@node-llm/core` ships raw TypeScript with no build step, so your package
compiles these files too. Add `../core/src` to its `tsconfig.json` `include`, or the flags above
never reach them and the decorators fail at load time.
