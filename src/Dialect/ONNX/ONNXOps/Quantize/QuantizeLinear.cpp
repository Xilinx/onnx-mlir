/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------ QuantizeLinear.cpp.cpp - ONNX Operations ----------===//
//
// Copyright 2019-2022 The IBM Research Authors.
//
// =============================================================================
//
// This file provides definition of ONNX dialect QuantizeLinear operation.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/OpImplementation.h"
#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace mlir::OpTrait::util;
using namespace onnx_mlir;

//===----------------------------------------------------------------------===//
// Support
//===----------------------------------------------------------------------===//

namespace onnx_mlir {

template <>
LogicalResult ONNXQuantizeLinearOpShapeHelper::computeShape() {
  ONNXQuantizeLinearOpAdaptor operandAdaptor(operands, op->getAttrDictionary());
  DimsExpr outputDims;
  createIE->getShapeAsDims(operandAdaptor.getX(), outputDims);
  // Save the final result.
  setOutputDims(outputDims);
  return success();
}

} // namespace onnx_mlir

void ONNXQuantizeLinearOp::print(OpAsmPrinter &printer) {
  printLinearQuantizationOp(getOperation(), printer);
}

ParseResult ONNXQuantizeLinearOp::parse(
    OpAsmParser &parser, OperationState &result) {
  return parser.parseGenericOperationAfterOpName(result);
}

//===----------------------------------------------------------------------===//
// Verify
//===----------------------------------------------------------------------===//
static Type inferElementType(ONNXQuantizeLinearOp op) {
  using DType = onnx::TensorProto;
  int64_t outputDtype = op.getOutputDtype();
  if (outputDtype == DType::UNDEFINED) {
    Type inferred = getDefaultQuantizeLinearElementType(op.getYZeroPoint());
    Type result = getElementTypeOrSelf(op.getY());
    // Preserve the declared 8-bit signedness for legacy zero-point operands.
    if (!isNoneValue(op.getYZeroPoint()) && inferred.isInteger(8) &&
        result.isInteger(8))
      return result;
    return inferred;
  }
  return mlirTypeOfBType(btypeOfOnnxDataType(outputDtype), op.getContext());
}

LogicalResult ONNXQuantizeLinearOp::verify() {
  if (getSaturate() != 0 && getSaturate() != 1)
    return emitOpError("saturate must be 0 or 1");
  Type result = getElementTypeOrSelf(getY());
  if (!isa<quant::QuantizedType>(result)) {
    constexpr StringLiteral zeroPointTypeDiagnostic =
        "y_zero_point must have the same element type as y";
    StringRef defaultTypeDiagnostic =
        isNoneValue(getYZeroPoint()) ? "y must be uint8 when both output_dtype "
                                       "and y_zero_point are omitted"
                                     : zeroPointTypeDiagnostic;
    if (failed(verifyLinearQuantizationResultElementType(getOperation(),
            inferElementType(*this), getOutputDtype(), defaultTypeDiagnostic)))
      return failure();
    if (getOutputDtype() != onnx::TensorProto::UNDEFINED &&
        !isNoneValue(getYZeroPoint())) {
      Type zeroPointType = getElementTypeOrSelf(getYZeroPoint());
      if (zeroPointType != result &&
          !(zeroPointType.isInteger(8) && result.isInteger(8)))
        return emitOpError(zeroPointTypeDiagnostic);
    }
  }
  return verifyLinearQuantizationParameterShapes(getOperation(), getX(),
      getYScale(), getYZeroPoint(), getAxis(), getBlockSize());
}
//===----------------------------------------------------------------------===//
// Shape Inference
//===----------------------------------------------------------------------===//

std::vector<Type> ONNXQuantizeLinearOp::resultTypeInference() {
  Type elementType = inferElementType(*this);
  return {elementType ? Type(UnrankedTensorType::get(elementType))
                      : Type(NoneType::get(getContext()))};
}

LogicalResult ONNXQuantizeLinearOp::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  Type elementType = inferElementType(*this);
  if (!elementType)
    return emitOpError("cannot infer result element type");
  if (!isa<RankedTensorType>(getX().getType()))
    return success();
  ONNXQuantizeLinearOpShapeHelper shapeHelper(getOperation(), {});
  return shapeHelper.computeShapeAndUpdateTypes(elementType);
}

//===----------------------------------------------------------------------===//
// Template instantiation; keep at the end of the file.
//===----------------------------------------------------------------------===//

namespace onnx_mlir {

template struct ONNXNonSpecificOpShapeHelper<ONNXQuantizeLinearOp>;

} // namespace onnx_mlir
