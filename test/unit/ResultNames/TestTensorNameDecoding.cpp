/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#include "src/Dialect/ONNX/TensorName.hpp"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace onnx_mlir;

int main() {
  MLIRContext context;
  auto module = parseSourceString<ModuleOp>(R"mlir(
    %names:5 = "builtin.unrealized_conversion_cast"() {
      ResultNames = [
        ["tensor", ["Unknown", [2], 0.5 : f32, 0 : i8]],
        [], [42], ["tensor", "not a transform"],
        ["tensor", ["Transpose", [2, 3], [1, 0], [3, 2]]]
      ]
    } : () -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
               tensor<2xf32>, tensor<3x2xf32>)
  )mlir",
      &context);
  if (!module)
    return 1;

  auto op = cast<UnrealizedConversionCastOp>(module->getBody()->front());
  for (unsigned i = 0; i < 4; ++i) {
    if (TensorName(op.getResult(i))) {
      llvm::errs() << "Unreadable history supplied a tensor name at result "
                   << i << "\n";
      return 1;
    }
  }

  TensorName valid(op.getResult(4));
  return valid.toAttr(&context) !=
         op->getAttrOfType<ArrayAttr>("ResultNames")[4];
}
