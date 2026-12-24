build:
	gcc -Iinclude -O3 -Wall -Wextra \
			\
			./src/imath.c     \
			./src/activate.c  \
			./src/mnist.c     \
			./src/main.c      \
			./src/MLP.c   	  \
			./src/conv_base.c \
			./src/pool.c      \
			./src/model.c \
			\
		-lm -o ./out/main

run:
	./out/main

clean:
	rm -f ./out/*
