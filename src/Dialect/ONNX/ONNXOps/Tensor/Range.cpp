/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------ Range.cpp - ONNX Operations -----------------------===//
//
// Copyright 2019-2022 The IBM Research Authors.
//
// =============================================================================
//
// This file provides definition of ONNX dialect Range operation.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

#include <cmath>

using namespace mlir;
using namespace mlir::OpTrait::util;
using namespace onnx_mlir;

//===----------------------------------------------------------------------===//
// Support
//===----------------------------------------------------------------------===//

namespace onnx_mlir {

template <>
LogicalResult ONNXRangeOpShapeHelper::computeShape() {
  ONNXRangeOpAdaptor operandAdaptor(operands);

  Type elementType = getElementType(operandAdaptor.getStart().getType());
  const int64_t stashType = cast<ONNXRangeOp>(op).getStashType();
  // Follow the ONNX Range-27 reference implementation's choice of stash types
  // for FP16 and BF16 inputs: FLOAT and DOUBLE. Use the existing Range
  // calculation for other stash types, including UNDEFINED.
  const bool usesStash = (elementType.isF16() || elementType.isBF16()) &&
                         (stashType == onnx::TensorProto::FLOAT ||
                             stashType == onnx::TensorProto::DOUBLE);

  // Calculate num = ceil((limit-start)/delta).
  IndexExpr num;
  if (isa<FloatType>(elementType)) {
    IndexExpr start =
        createIE->getFloatFromArrayAsNonAffine(operandAdaptor.getStart(), 0);
    IndexExpr limit =
        createIE->getFloatFromArrayAsNonAffine(operandAdaptor.getLimit(), 0);
    IndexExpr delta =
        createIE->getFloatFromArrayAsNonAffine(operandAdaptor.getDelta(), 0);
    if (usesStash) {
      num = QuestionmarkIndexExpr(false);
      if (start.isLiteral() && limit.isLiteral() && delta.isLiteral()) {
        const double s = start.getFloatLiteral();
        const double l = limit.getFloatLiteral();
        const double d = delta.getFloatLiteral();
        const double count = stashType == onnx::TensorProto::FLOAT
                                 ? std::ceil((float(l) - float(s)) / float(d))
                                 : std::ceil((l - s) / d);
        // 2^63 is the first integer above INT64_MAX.
        constexpr double int64UpperBound = 0x1p63;
        if (std::isfinite(count) && count < int64UpperBound) {
          const double nonnegativeCount = std::max(count, 0.0);
          num = LitIE(static_cast<int64_t>(nonnegativeCount));
        }
      }
    } else {
      num = ((limit - start) / delta).ceil().convertToIndex();
    }
  } else {
    IndexExpr start =
        createIE->getIntFromArrayAsDim(operandAdaptor.getStart(), 0);
    IndexExpr limit =
        createIE->getIntFromArrayAsDim(operandAdaptor.getLimit(), 0);
    IndexExpr delta =
        createIE->getIntFromArrayAsDim(operandAdaptor.getDelta(), 0);
    num = (limit - start).ceilDiv(delta);
  }
  // Dim = max(ceil((limit-start)/delta), 0).
  IndexExpr res = IndexExpr::max(num, 0);
  DimsExpr outputDims(1, res);
  // Save the final result.
  setOutputDims(outputDims);
  return success();
}

} // namespace onnx_mlir

//===----------------------------------------------------------------------===//
// Verify
//===----------------------------------------------------------------------===//

LogicalResult ONNXRangeOp::verify() {
  // All inputs must be valid ranked tensors.
  if (!hasShapeAndRank(getStart()) || !hasShapeAndRank(getLimit()) ||
      !hasShapeAndRank(getDelta()))
    return success();

  auto startTensorTy = mlir::cast<RankedTensorType>(getStart().getType());
  auto limitTensorTy = mlir::cast<RankedTensorType>(getLimit().getType());
  auto deltaTensorTy = mlir::cast<RankedTensorType>(getDelta().getType());

  // Only rank 0 or 1 input tensors are supported.
  if (startTensorTy.getShape().size() > 1)
    return emitError("start tensor must have rank zero or one");
  if (limitTensorTy.getShape().size() > 1)
    return emitError("limit tensor must have rank zero or one");
  if (deltaTensorTy.getShape().size() > 1)
    return emitError("delta tensor must have rank zero or one");

  // If tensor is rank 1 then the dimension has to be 1.
  if (startTensorTy.getShape().size() == 1 && startTensorTy.getShape()[0] > 1)
    return emitError("start tensor of rank one must have size one");
  if (limitTensorTy.getShape().size() == 1 && limitTensorTy.getShape()[0] > 1)
    return emitError("limit tensor of rank one must have size one");
  if (deltaTensorTy.getShape().size() == 1 && deltaTensorTy.getShape()[0] > 1)
    return emitError("delta tensor of rank one must have size one");

  // Only integer or floating-point input types are supported.
  if (!startTensorTy.getElementType().isIntOrFloat())
    return emitError("start tensor type is not int or float");
  if (!limitTensorTy.getElementType().isIntOrFloat())
    return emitError("limit tensor type is not int or float");
  if (!deltaTensorTy.getElementType().isIntOrFloat())
    return emitError("delta tensor type is not int or float");

  // Additional condition for simplicity, enforce that all inputs have the
  // exact same element type:
  if (startTensorTy.getElementType() != limitTensorTy.getElementType() ||
      startTensorTy.getElementType() != deltaTensorTy.getElementType())
    return emitError("all inputs must have the exact same input type");

  return success();
}

//===----------------------------------------------------------------------===//
// Shape Inference
//===----------------------------------------------------------------------===//

LogicalResult ONNXRangeOp::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  // All inputs must be valid ranked tensors.

  if (!hasShapeAndRank(getStart()))
    return success();
  if (!hasShapeAndRank(getLimit()))
    return success();
  if (!hasShapeAndRank(getDelta()))
    return success();

  Type elementType =
      mlir::cast<RankedTensorType>(getStart().getType()).getElementType();
  ONNXRangeOpShapeHelper shapeHelper(getOperation(), {});
  return shapeHelper.computeShapeAndUpdateType(elementType);
}

//===----------------------------------------------------------------------===//
// Template instantiation
//===----------------------------------------------------------------------===//

namespace onnx_mlir {
template struct ONNXNonSpecificOpShapeHelper<ONNXRangeOp>;
} // namespace onnx_mlir
