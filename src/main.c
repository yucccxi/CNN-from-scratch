#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "imath.h"
#include "activate.h"
#include "model.h"

#include "components/mlp.h"
#include "components/conv.h"
#include "components/pool.h"

#include "tools/log.h"
#include "tools/mnist.h"

#include "optimizers/momentum.h"

mnist_image_handle train_images;
mnist_label_handle train_labels;

mnist_image_handle test_images;
mnist_label_handle test_labels;

model *m;
mlp *net;

void init() {
    srand(time(0));

    train_images = mnist_load_images("./lib/train-images-idx3-ubyte");
    train_labels = mnist_load_labels("./lib/train-labels-idx1-ubyte");

    test_images = mnist_load_images("./lib/t10k-images-idx3-ubyte");
    test_labels = mnist_load_labels("./lib/t10k-labels-idx1-ubyte");

    static const mlp_layer_param layer1 = { 192, relu_activate,    relu_grad    };
    static const mlp_layer_param layer2 = { 32 , relu_activate,    relu_grad    };
    static const mlp_layer_param layer3 = { 10 , softmax_activate, softmax_grad };
    const mlp_layer_param *params[] = { &layer1, &layer2, &layer3 };
    
    size_t layer_count = sizeof(params) / sizeof(params[0]);

    conv *conv1 = conv_create(1, 28, 28, 32, 3, relu_activate, relu_grad);
    pool *pool1 = pool_create(conv1->kernel_count, 28, 28, 2, 2, POOL_MAX);
    conv *conv2 = conv_create(pool1->channel_count,
                                        pool1->output_height, pool1->output_width,
                                        64, 3, relu_activate, relu_grad);
    pool *pool2 = pool_create(conv2->kernel_count,
                              conv2->channel_height, conv2->channel_width,
                              2, 2, POOL_MAX);
    size_t input_size = pool2->channel_count * pool2->output_height * pool2->output_width;
    net = mlp_create(input_size, layer_count, params);
    optimizer *opt = momentum_optimizer_create(0.0005f, 0.9f);

    m = model_create(opt, cross_entropy_loss, cross_entropy_grad);
    model_add_component(m, conv_component_create(conv1));
    model_add_component(m, pool_component_create(pool1));
    model_add_component(m, conv_component_create(conv2));
    model_add_component(m, pool_component_create(pool2));
    model_add_component(m, mlp_component_create(net));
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

double now_seconds(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int save_checkpoint(void) {
    if (mkdir("model", 0755) != 0 && errno != EEXIST) {
        LOG_ERROR("failed to create model directory: %s", strerror(errno));
        return -1;
    }

    char path[128];
    int written = snprintf(path, sizeof(path), "model/CNN-mnist-%lld.bin",
                           (long long)time(NULL));
    if (written < 0 || (size_t)written >= sizeof(path)) {
        LOG_ERROR("checkpoint path is too long");
        return -1;
    }

    if (model_save(m, path) != 0) {
        LOG_ERROR("failed to save model to '%s'", path);
        return -1;
    }
    LOG_INFO("saved model to '%s'", path);
    
    return 0;
}

void train(size_t epochs) {
    float input[784];
    float label[10];

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        mnist_rewind_image(&train_images);
        mnist_rewind_label(&train_labels);

        double loss_sum = 0.0;
        size_t n = train_images.nr_images;
        double epoch_start = now_seconds();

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

            loss_sum += model_loss(m, label);

            model_back_propagate(m, label);
            model_step(m);

            if ((k + 1) % 1000 == 0 || k + 1 == n) {
                double elapsed = now_seconds() - epoch_start;
                double speed = elapsed > 0.0 ? (double)(k + 1) / elapsed : 0.0;
                double eta = speed > 0.0 ? (double)(n - (k + 1)) / speed : 0.0;
                printf("\repoch %zu: %zu/%zu (%.1f%%) avg_loss=%.4f "
                       "speed=%.0f samples/s eta=%.1fs   ",
                       epoch, k + 1, n, 100.0 * (double)(k + 1) / (double)n,
                       (float)(loss_sum / (k + 1)), speed, eta);
                fflush(stdout);
            }
        }

        printf("\nepoch %zu done, avg_loss=%.4f\n",
               epoch, (float)(loss_sum / n));

        save_checkpoint();
    }
}

int predict(const mnist_image *img) {
    float input[784];
    flatten_image(img, input);

    model_input(m, input);
    model_forward_propagate(m);

    int pred = 0;
    for (size_t i = 1; i < net->tail->count; i++) {
        if (net->tail->activated[i] > net->tail->activated[pred]) {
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

    train(6);
    printf("test accuracy: %.2f%%\n", evaluate() * 100.0f);

    cleanup();

    return 0;
}