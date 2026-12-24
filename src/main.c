#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "mnist.h"
#include "imath.h"
#include "activate.h"
#include "model.h"

mnist_image_handle train_images;
mnist_label_handle train_labels;

mnist_image_handle test_images;
mnist_label_handle test_labels;

model *m;

void init() {
    srand(time(0));

    train_images = mnist_load_images("./lib/train-images-idx3-ubyte");
    train_labels = mnist_load_labels("./lib/train-labels-idx1-ubyte");;

    test_images = mnist_load_images("./lib/t10k-images-idx3-ubyte");
    test_labels = mnist_load_labels("./lib/t10k-labels-idx1-ubyte");

    static const MLP_layer_param layer1 = { 128, relu_activate, relu_grad };
    static const MLP_layer_param layer2 = { 64, relu_activate, relu_grad };
    static const MLP_layer_param layer3 = { 10,  softmax_activate, softmax_grad };
    
    const MLP_layer_param *params[] = { &layer1, &layer2, &layer3 };
    size_t layer_count = sizeof(params) / sizeof(params[0]);

    MLP *mlp = MLP_create(784, layer_count, params, cross_entropy_loss, cross_entropy_grad);
    conv_base *conv = conv_base_create(1, 28, 28, 1, 3, relu_activate, relu_grad);
    m = model_create(mlp, conv, 0.005f);
}

void cleanup() {
    model_free(m);
    mnist_close_images(&train_images);
    mnist_close_labels(&train_labels);
    mnist_close_images(&test_images);
    mnist_close_labels(&test_labels);
}

static void flatten_image(const mnist_image *img, float *input) {
    for (size_t r = 0; r < MNIST_IMAGE_ROWS; r++) {
        for (size_t c = 0; c < MNIST_IMAGE_COLS; c++) {
            input[r * MNIST_IMAGE_COLS + c] = img->image[r][c] / 255.0f;
        }
    }
}

void train(size_t epochs) {
    float input[784];
    float label[10];

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        mnist_rewind_image(&train_images);
        mnist_rewind_label(&train_labels);

        double loss_sum = 0.0;
        size_t n = train_images.nr_images;

        for (size_t k = 0; k < n; k++) {
            mnist_image img;
            mnist_label lbl;

            mnist_next_image(&train_images, &img);
            mnist_next_label(&train_labels, &lbl);

            flatten_image(&img, input);

            for (size_t i = 0; i < MNIST_LABEL_SIZE; i++) {
                label[i] = (i == lbl.value) ? 1.0f : 0.0f;
            }

            model_input(m, input);
            model_forward_propagate(m);

            MLP *mlp = m->mlp;
            mlp->loss = mlp->loss_fn(mlp->tail->activated,
                                     label, mlp->tail->count);
            loss_sum += mlp->loss;

            model_back_propagate(m, label);
            model_sgd_step(m);

            if ((k + 1) % 5000 == 0) {
                printf("epoch %zu: %zu/%zu avg_loss=%.4f\n",
                       epoch, k + 1, n,
                       (float)(loss_sum / (k + 1)));
            }
        }

        printf("epoch %zu done, avg_loss=%.4f\n",
               epoch, (float)(loss_sum / n));
    }
}

int predict(const mnist_image *img) {
    float input[784];
    flatten_image(img, input);

    model_input(m, input);
    model_forward_propagate(m);

    MLP *mlp = m->mlp;
    int pred = 0;
    for (size_t i = 1; i < mlp->tail->count; i++) {
        if (mlp->tail->activated[i] > mlp->tail->activated[pred]) {
            pred = i;
        }
    }
    return pred;
}

float evaluate(void) {
    mnist_rewind_image(&test_images);
    mnist_rewind_label(&test_labels);

    size_t n = test_images.nr_images;
    size_t correct = 0;

    for (size_t k = 0; k < n; k++) {
        mnist_image img;
        mnist_label lbl;

        mnist_next_image(&test_images, &img);
        mnist_next_label(&test_labels, &lbl);

        if (predict(&img) == lbl.value) {
            correct++;
        }
    }

    return (float)correct / (float)n;
}

int main(int argc, char *argv[]) {
    init();

    train(5);
    printf("test accuracy: %.2f%%\n", evaluate() * 100.0f);

    cleanup();
    return 0;
}