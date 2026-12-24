# CNN-from-scratch

I'm learning how neural networks work, so I'm writing a small deep learning framework in C from scratch.

Right now it has convolution layers, pooling layers, an MLP, a component abstraction and a `model` that connects components in a chain. I test it on MNIST handwritten digit recognition.

## What I have implemented

- Reading the MNIST data files (in `tools/mnist`)
- Math helpers and loss functions: cross-entropy, binary cross-entropy, MSE, MAE
- Activation functions: identity, ReLU, sigmoid, softmax, with their gradients
- A lightweight logging system (in `tools/log`) with levels, timestamps and configurable output stream
- Components (in `comps/`), each with its own operation table:
  - `conv`: convolution layer with bias, activation, forward and backward propagation
  - `pool`: max pooling and average pooling with forward and backward propagation
  - `mlp`: fully-connected layers with forward and backward propagation
- A generic `component` interface with dynamic shapes, forward/backward propagation and parameter groups
- `model` as a linked list of components: validates shape compatibility, handles input, loss, backpropagation, parameter updates and cleanup
- Pluggable optimizers through a polymorphic interface, currently Momentum
- Live training progress: average loss, training speed and remaining time per epoch

## How the current model works

The network in `main.c` is built by adding components to `model` in order:

- Input: $28 \times 28 \times 1$
- Conv $3\times3$ + ReLU, 32 filters: $28 \times 28 \times 32$
- MaxPool $2\times2$, stride 2: $14 \times 14 \times 32$
- Conv $3\times3$ + ReLU, 64 filters: $14 \times 14 \times 64$
- MaxPool $2\times2$, stride 2: $7 \times 7 \times 64$
- Flatten to 3136 inputs, then MLP $3136 \to 192 \to 32 \to 10$

![Architecture](assets/architecture.png)

With this setup the test accuracy can easily exceed 98.5%.

Some details:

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

`make build` compiles the code, and `make run` starts training. At startup it logs each component that gets added to the model along with its input/output shapes, and reports shape mismatches as errors. During training it shows the epoch progress, average loss, speed in samples per second and the estimated time left in the current epoch. At the end it prints the test accuracy. You can use `make clean` to delete the build output.
