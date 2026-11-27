# `@node-llm/core`

The library behind the book: tokenizer, dataset, model layers, and the training loop.

This page explains the two decorators every layer uses, `@Module` and `@Trainable()`. The book
covers the same ground with more narrative in
[the appendix](https://book.humanexperiences.io/appendix/decorators/).

## The problem they solve

TensorFlow.js does not free tensors for you. There is no garbage collection for them. If you
make a tensor and never dispose it, the memory stays used until the process ends.

A layer deals with two different kinds of tensors, and they need opposite treatment.

| Kind | Example | How long it should live |
| --- | --- | --- |
| **Weights** | `wIn`, `bIn`, `scale`, `shift` | As long as the model |
| **Intermediates** | the value halfway through a forward pass | Only until that call returns |

Weights must survive every forward pass and be freed once, at the end. Intermediates must be
freed after every single call, or they pile up.

Getting this right by hand means writing the same two patterns in every layer. The decorators
write them for you.

## `BaseModule`

Every layer extends `BaseModule`. It is this project's version of PyTorch's `nn.Module`.

It gives a layer three things:

- `weights`, every variable the layer owns, including the ones inside its child layers.
- `dispose()`, which frees all of them, children first.
- `trainable()` and `register()`, the two methods the decorators call for you.

`BaseModule` on its own does **not** clean up a forward pass. That is what `@Module` adds.

## `@Trainable()`

Put it on a property that holds a weight. Then assign an initializer to that property, and the
weight is built and registered for you.

```ts
@Trainable() private readonly scale: tf.Variable;

constructor(embDim: number) {
  super();
  this.scale = init.ones(embDim);
}
```

Without the decorator you write the same thing by hand:

```ts
private readonly scale: tf.Variable;

constructor(embDim: number) {
  super();
  this.scale = this.trainable(init.ones(embDim));
}
```

Both lines do the same work. The decorator just moves the `this.trainable(...)` call out of
sight.

What that call does matters, and it is easy to get wrong by hand. `tf.variable(x)` keeps
tracking `x` next to the new variable, and the two share one block of memory. Disposing the
variable alone leaves those bytes allocated. Building it inside a `tf.tidy` is what frees the
leftovers, because `tf.tidy` cleans up everything made inside it except variables.

### Rules

- Assign a value from `init`, such as `init.ones(n)`, `init.zeros(n)`, or
`init.projection(fanIn, fanOut)`. Assigning anything else throws right away with a message
telling you what was expected.
- Assign it in the constructor. The property has no value before that.
- Declare the property without an initializer. The decorator installs a getter and setter in
its place.

### Why `init.ones(n)` is not a tensor

An initializer is a set of instructions, not a finished tensor. Nothing is allocated when you
call `init.ones(n)`. The tensor is built later, inside a `tf.tidy`, which is what makes the
cleanup above possible.

TypeScript reports it as `tf.Variable`, the thing it is about to become, so the assignment
compiles. Hold on to one and try to read numbers off it and you will fail, because the tensor
does not exist yet. Hand it straight to a `@Trainable()` property or to `this.trainable(...)`.

## `@Module`

Put it on the class. It does two jobs.

**It finds your child layers.** After the constructor finishes, it looks at every property on
the instance. Anything that is a layer, or an array of layers, is registered. Registered
children show up in `weights` and are freed by `dispose()`.

```ts
@Module
export class FeedForward extends BaseModule {
  private readonly gelu: GELU;

  constructor(config: FeedForwardConfig) {
    super();
    this.gelu = new GELU(); // no this.register(...) needed
  }
}
```

**It cleans up each forward pass.** It replaces `forward` with a version that runs your code
inside a `tf.tidy`. So you can write the pass as plain maths:

```ts
forward(x: tf.Tensor3D): tf.Tensor3D {
  const hidden = project(x, this.wIn, this.bIn);
  const activated = this.gelu.forward(hidden);
  return project(activated, this.wOut, this.bOut);
}
```

`hidden` and `activated` are freed when the call returns. The tensor you return is kept, and
belongs to whoever called you.

:::caution
Leave the decorator off and that same `forward` leaks tensors on every call, growing  
forever.
:::

### When to skip it

`tf.tidy` cannot handle two kinds of `forward`, so a layer that needs either should leave
`@Module` off and manage memory itself:

- a `forward` that is `async`
- a `forward` that returns something other than a tensor

Without the decorator, the layer takes back both jobs: call `this.register(child)` for each
child layer, and wrap `forward` in your own `tf.tidy`.

## Putting it together

A complete layer, with nothing left to remember:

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

tf.dispose([x, out]); // the caller owns its input and the returned tensor
layer.dispose();      // frees the weight
```

Note what the caller still has to do. `@Module` only covers tensors made **inside** `forward`.
The input you passed in, and the tensor you got back, were made outside it, so they are yours
to dispose.

## Build setup

Both decorators are the **legacy** TypeScript form, not the newer Stage 3 proposal. Two flags
in `tsconfig.base.json` make them work, and both are required:

| Flag | Why |
| --- | --- |
| `experimentalDecorators: true` | Vite compiles with Oxc, which does not understand Stage 3 decorators at all |
| `useDefineForClassFields: false` | Without it a declared property is emitted as a real own property, which hides the setter `@Trainable()` installs, and the setter never runs |

One more thing to know if you add a package. `@node-llm/core` ships raw TypeScript, with no
build step, so whatever imports it compiles these files too. That package's `tsconfig.json`
has to list `../core/src` in `include`, or the flags above never reach core's files and the
decorators fail at load time.
