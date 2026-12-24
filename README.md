# CNN-from-scratch

I'm learning how neural networks work, so I'm writing a small deep learning framework in C from scratch.

Right now it has convolution layers, pooling layers, an MLP and a `model` wrapper that connects them. I test it on MNIST handwritten digit recognition.

## What I have implemented

- Reading the MNIST data files (in `tools/mnist`)
- Math helpers and loss functions: cross-entropy, binary cross-entropy, MSE, MAE
- Activation functions: identity, ReLU, sigmoid, softmax, with their gradients
- Building blocks (in `comps/`):
  - `conv_base`: convolution layer with bias, activation, forward and backward propagation
  - `pool`: max pooling and average pooling with forward and backward propagation
  - `MLP`: fully-connected layers with forward and backward propagation
- A `model` wrapper that connects `conv1 -> pool1 -> conv2 -> pool2 -> mlp`
- SGD training with live progress: average loss, training speed and remaining time per epoch

## How the current model works

The network in `main.c` looks like this:

- Input: $28 \times 28 \times 1$
- Conv $3\times3$ + ReLU, 32 filters: $28 \times 28 \times 32$
- MaxPool $2\times2$, stride 2: $14 \times 14 \times 32$
- Conv $3\times3$ + ReLU, 64 filters: $14 \times 14 \times 64$
- MaxPool $2\times2$, stride 2: $7 \times 7 \times 64$
- Flatten to 3136 inputs, then MLP $3136 \to 192 \to 32 \to 10$

With this setup the test accuracy can reach about 98.5%.

Some details:

- Hidden layers use ReLU: $f(x) = \max(0, x)$
- Output layer uses softmax: $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$
- Loss is cross-entropy: $L = -\sum_i y_i \log p_i$
- Weights are initialized with He initialization: $W \sim \mathcal{N}(0, 2 / n)$, where $n$ is the number of inputs to the neuron
- Optimizer is SGD with learning rate $0.005$, trained for 3 epochs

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

`make build` compiles the code, and `make run` starts training. During training it shows the epoch progress, average loss, speed in samples per second and the estimated time left in the current epoch. At the end it prints the test accuracy. You can use `make clean` to delete the build output.
