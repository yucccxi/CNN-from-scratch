build:
	gcc -Iinclude -O3 -march=native -flto -Wall -Wextra \
			\
			./src/imath.c     \
			./src/activate.c  \
			./src/tools/serialize.c \
			./src/tools/mnist.c     \
			./src/tools/log.c       \
			./src/main.c      \
			./src/components/component.c \
			./src/components/mlp.c   	  \
			./src/components/conv.c \
			./src/components/pool.c      \
			./src/optimizers/optimizer.c \
			./src/optimizers/momentum.c \
			./src/optimizers/sgd.c \
			./src/model.c \
			\
		-lm -o ./out/main

run:
	./out/main

clean:
	rm -f ./out/*
