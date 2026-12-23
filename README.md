# CNN-from-scratch

I'm learning how neural networks work, so I'm trying to write a small deep learning framework in C from scratch.

Right now I have implemented an MLP (multi-layer perceptron), and I test it on MNIST handwritten digit recognition. Later I want to add convolution layers and make it a real CNN framework.

## What I have implemented

- Reading the MNIST data files (images and labels)
- Some math helpers: random numbers, ReLU, sigmoid, softmax, cross-entropy loss
- A simple MLP with forward propagation, backpropagation and SGD
- Starting code for a convolution layer (`conv_base.c`), not finished yet

## How the current model works

The current model is $784 \to 128 \to 64 \to 10$:

- Hidden layers use ReLU: $f(x) = \max(0, x)$
- Output layer uses softmax: $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$
- Loss is cross-entropy: $L = -\sum_i y_i \log p_i$
- Weights are initialized with He initialization: $W \sim \mathcal{N}(0, 2 / n)$, where $n$ is the number of inputs to the neuron
- Optimizer is SGD with learning rate $0.005$, trained for 5 epochs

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

`make build` compiles the code, and `make run` starts training and then prints the test accuracy. You can use `make clean` to delete the build output.
