/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#include "src/Dialect/ONNX/TensorName.hpp"

#include "mlir/IR/Builders.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace onnx_mlir;

int main() {
  MLIRContext context;
  Builder builder(&context);
  for (StringRef tag : {"Quantize", "Dequantize"}) {
    ArrayAttr record = builder.getArrayAttr({builder.getStringAttr(tag),
        builder.getI64ArrayAttr({2, 3}), builder.getF32FloatAttr(0.5),
        builder.getIntegerAttr(builder.getI8Type(), 3)});
    auto transform = fromAttr(record);
    if (!transform || transform->toAttr(&context) != record) {
      llvm::errs() << tag << " history did not round-trip\n";
      return 1;
    }
  }
  return 0;
}
