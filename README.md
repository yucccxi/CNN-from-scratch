# CNN-from-scratch

I'm learning how neural networks work, so I'm writing a small deep learning framework in C from scratch.

## What I have implemented

### Data and basic tools

- MNIST reader in `tools/mnist`: reads the idx image/label files, can rewind to the beginning of an epoch, and feeds one image or label at a time.
- Logging in `tools/log`: log levels (`DEBUG`, `INFO`, `WARN`, `ERROR`), optional timestamps and a configurable output stream.
- Serialization helper in `tools/serialize`: writes and reads little-endian bytes, `u8`, `u32`, floats, float arrays and length-prefixed strings using memory buffers. The reader also supports slices and bounds checks, so truncated files fail instead of reading past the end.

### Math, losses and activations

- Random helpers: uniform random, normal random and He initialization for weights.
- Loss functions with gradients: cross-entropy, binary cross-entropy, mean squared error and mean absolute error.
- Activation functions with gradients: identity, ReLU, sigmoid and softmax. There is also name lookup in both directions, which the checkpoint code uses to save and restore activation functions.

### Components

The overall framework is a generic `component` interface in `components/component.c`. Every component has:

- Dynamic input/output shapes and forward/backward propagation.
- Parameter groups, so the model and optimizer can iterate over trainable parameters without knowing the layer type.
- A `component_ops` table with callbacks for name lookup, forward/backward propagation, parameter access, a serialize callback, a deserialize factory and `free_impl`.
- Optimizer state slots stored in the component; the component holds the slots and their ownership, while the optimizer decides the state object's internal layout.
- Its own complete serialization and deserialization: each component writes and reads its type name, config, input/output shapes, parameters and optimizer state markers. Optimizer state contents are still encoded by the optimizer callbacks so components don't need to know Momentum's layout.
- Component types are registered by name (`"conv"`, `"pool"`, `"mlp"`), so `model_load` can create the right component from the file. `component_free(component *c, optimizer *opt)` releases the implementation, shapes and any optimizer states held in the component.

Right now I have three components:

- `conv`: convolution with bias, activation and backward propagation, using `padding = kernel_size / 2` so the output keeps the same height and width.
- `pool`: max pooling and average pooling with stride support and backward propagation (max pooling remembers the argmax positions).
- `mlp`: a chain of fully-connected layers with per-layer activation functions; it exposes every layer's weight and bias as separate parameter groups.

### Model and optimizer

`model` is a linked list of components. `model_add_component` checks that the previous output shape matches the next input shape, allocates optimizer state slots for each parameter group, and keeps the buffer for backpropagated output gradients. The model also handles input, forward propagation, loss, backpropagation, parameter updates (`model_step`) and cleanup.

Optimizers use a polymorphic `optimizer_ops` interface: update, free state, config serialize/deserialize, state serialize/deserialize and a config factory callback. Optimizer types are looked up by name.

Right now I have two optimizers:

- `sgd`: plain SGD; its config only stores `learning_rate`, it performs $\theta \leftarrow \theta - \eta g$, and it keeps no per-parameter optimizer state.
- `momentum`: keeps a velocity array for each parameter group, with `learning_rate` and `momentum` stored in `momentum_config`. Its update is $v \leftarrow \mu v + g$, $\theta \leftarrow \theta - \eta v$.

### Serialization and deserialization

- `model_save(m, path)` writes the loss and optimizer config, every component's config/shapes/parameters, and each initialized parameter group's optimizer state to a binary checkpoint.
- `model_load(path)` validates the file and returns a newly built `model` without touching existing models; it returns `NULL` on failure.
- The file is little-endian and laid out as `| meta | component 1 | ... | component n |`. Each component owns its block serialization, while optimizer state encoding is handled by the optimizer callbacks.
- Restored optimizer config and optimizer states let a loaded model continue training; gradients aren't saved and are recomputed next backpropagation.
- Truncated files, trailing data, unknown names, and config/shape/parameter mismatches are rejected while loading.

## An example in `main.c`

The network in `main.c` is built by adding components to `model` in order:

- Input: $28 \times 28 \times 1$
- Conv $3\times3$ + ReLU, 32 filters: $28 \times 28 \times 32$
- MaxPool $2\times2$, stride 2: $14 \times 14 \times 32$
- Conv $3\times3$ + ReLU, 64 filters: $14 \times 14 \times 64$
- MaxPool $2\times2$, stride 2: $7 \times 7 \times 64$
- Flatten to 3136 inputs, then MLP $3136 \to 192 \to 32 \to 10$

![Architecture](assets/architecture.png)

With this setup the test accuracy can easily exceed 98.5%.

Some details I want to remember:

- Hidden layers use ReLU: $f(x) = \max(0, x)$
- Output layer uses softmax: $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$
- Cross-entropy loss: $L = -\sum_i y_i \log p_i$
- Weights are initialized with He initialization: $W \sim \mathcal{N}(0, 2 / n)$, where $n$ is the number of inputs to the neuron
- Optimizer is Momentum with learning rate $0.0005$ and momentum $0.9$, trained for 6 epochs

## Dataset

I use the MNIST data in `lib/`:

- `train-images-idx3-ubyte`: 60000 training images (28×28)
- `train-labels-idx1-ubyte`: 60000 training labels
- `t10k-images-idx3-ubyte`: 10000 test images
- `t10k-labels-idx1-ubyte`: 10000 test labels

## How to build and run

```
make build
make run
```

`make build` compiles the code, and `make run` starts training. At startup it logs each component that gets added to the model along with its input/output shapes, and reports shape mismatches as errors. During training it shows the epoch progress, average loss, speed in samples per second and the estimated time left in the current epoch. After each epoch it saves a checkpoint to `model/CNN-mnist-<unix timestamp>.bin` (it creates the `model/` directory if it doesn't exist yet). At the end it prints the test accuracy. You can use `make clean` to delete the build output.

