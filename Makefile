CC = gcc
CFLAGS = -O2 -Wall -Wextra -std=c11 -Iengine/include
LDLIBS = -lm

SRC = engine/src/tensor.c \
      engine/src/ops_conv2d.c \
      engine/src/ops_relu.c \
      engine/src/ops_maxpool.c \
      engine/src/ops_linear.c \
      engine/src/ops_softmax.c \
      engine/src/model.c \
      engine/src/main.c

BIN = engine_bin

# Milestone-2 graph runtime: loads the .tvm files python/compile.py emits.
SRC_TVM = engine/src/graph_runtime.c \
          engine/src/main_tvm.c

BIN_TVM = tvm_run

.PHONY: all clean run

all: $(BIN) $(BIN_TVM)

$(BIN): $(SRC)
	$(CC) $(CFLAGS) -o $(BIN) $(SRC) $(LDLIBS)

$(BIN_TVM): $(SRC_TVM)
	$(CC) $(CFLAGS) -o $(BIN_TVM) $(SRC_TVM) $(LDLIBS)

clean:
	rm -f $(BIN) $(BIN_TVM) output_actual.bin output_tvm_actual.bin
