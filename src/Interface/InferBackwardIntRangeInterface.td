// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#ifndef ONNX_MLIR_INFER_BACKWARD_INT_RANGE_INTERFACE_TD
#define ONNX_MLIR_INFER_BACKWARD_INT_RANGE_INTERFACE_TD

include "mlir/IR/OpBase.td"

def InferBackwardIntRangeInterface :
    OpInterface<"InferBackwardIntRangeInterface"> {
  let cppNamespace = "::mlir";
  let description = [{
    Allows operations to participate in backward integer range refinement by
    deriving candidate bounds for their operands from known result ranges and
    any currently available operand ranges.
  }];

  let methods = [
    InterfaceMethod<[{
      Infer candidate operand ranges from `resultRanges` and `operandRanges`.
      Both arrays match the operation's result and operand order; each entry is
      a `BackwardIntRange` (`Unknown`, concrete `Range`, or `Empty`). Invoke
      `refineOperandRange(operandIndex, candidate)` for each integer operand
      that can be soundly bounded, or with `std::nullopt` when the known ranges
      (including `Empty` results covering that operand) leave no valid element
      value for that operand (an empty element-value set, which can still hold
      vacuously for a zero-element tensor and proves infeasibility only for
      non-empty values).
    }],
    /*retTy=*/"void",
    /*methodName=*/"inferOperandRanges",
    /*args=*/(ins "::llvm::ArrayRef<::mlir::BackwardIntRange>":$resultRanges,
                  "::llvm::ArrayRef<::mlir::BackwardIntRange>":$operandRanges,
                  "::mlir::RefineIntRangeFn":$refineOperandRange)>
  ];
}

#endif // ONNX_MLIR_INFER_BACKWARD_INT_RANGE_INTERFACE_TD
