build:
	gcc -Iinclude -O3 -march=native -flto -Wall -Wextra \
			\
			./src/imath.c     \
			./src/activate.c  \
			./src/tools/mnist.c     \
			./src/tools/log.c       \
			./src/main.c      \
			./src/comps/component.c \
			./src/comps/mlp.c   	  \
			./src/comps/conv.c \
			./src/comps/pool.c      \
			./src/optimizers/momentum.c \
			./src/model.c \
			\
		-lm -o ./out/main

run:
	./out/main

clean:
	rm -f ./out/*
