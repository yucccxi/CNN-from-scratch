build:
	gcc -Iinclude -O3 -Wall -Wextra \
			\
			./src/imath.c     \
			./src/mnist.c     \
			./src/main.c      \
			./src/MLP.c   	  \
			./src/conv_base.c \
			\
		-lm -o ./out/main

run:
	./out/main

clean:
	rm -f ./out/*
