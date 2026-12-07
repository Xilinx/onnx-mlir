/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------------- CenterCropPad.cpp - ONNX Operations -----------------===//
//
// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates.
//
// =============================================================================
//
// This file defines shape inference for the ONNX CenterCropPad operation.
//
//===----------------------------------------------------------------------===//

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace onnx_mlir;

namespace onnx_mlir {

template <>
LogicalResult ONNXCenterCropPadOpShapeHelper::computeShape() {
  auto cropPadOp = cast<ONNXCenterCropPadOp>(op);
  ONNXCenterCropPadOpAdaptor operandAdaptor(operands);
  Value input = operandAdaptor.getInputData();
  Value shape = operandAdaptor.getShape();
  int64_t rank = createIE->getShapedTypeRank(input);
  auto shapeType = cast<ShapedType>(shape.getType());
  if (shapeType.getRank() != 1)
    return op->emitError("shape must be a rank-one tensor");

  SmallVector<int64_t> axes;
  if (ArrayAttr axesAttr = cropPadOp.getAxesAttr())
    ArrayAttrIntVals(axesAttr, axes);
  else
    for (int64_t axis = 0; axis < rank; ++axis)
      axes.push_back(axis);

  int64_t shapeLength = shapeType.getDimSize(0);
  if (!ShapedType::isDynamic(shapeLength) &&
      shapeLength != static_cast<int64_t>(axes.size()))
    return op->emitError("shape length must match the number of axes");

  SmallVector<bool> seenAxes(rank, false);
  for (int64_t &axis : axes) {
    if (axis < -rank || axis >= rank)
      return op->emitError("axis is out of range for the input rank");
    if (axis < 0)
      axis += rank;
    if (seenAxes[axis])
      return op->emitError("axes must not contain duplicates");
    seenAxes[axis] = true;
  }

  // Only the selected axes change; each takes its target size from shape.
  DimsExpr outputDims;
  createIE->getShapeAsDims(input, outputDims);
  for (size_t i = 0; i < axes.size(); ++i) {
    IndexExpr targetDim = createIE->getIntFromArrayAsDim(shape, i, axes.size());
    if (targetDim.isLiteralAndSmallerThan(0))
      return op->emitError("target dimensions must be nonnegative");
    outputDims[axes[i]] = targetDim;
  }
  setOutputDims(outputDims);
  return success();
}

template struct ONNXNonSpecificOpShapeHelper<ONNXCenterCropPadOp>;

} // namespace onnx_mlir

LogicalResult ONNXCenterCropPadOp::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  if (!hasShapeAndRank(getInputData()) || !hasShapeAndRank(getShape()))
    return success();

  ONNXCenterCropPadOpShapeHelper shapeHelper(getOperation(), {});
  return shapeHelper.computeShapeAndUpdateType(
      getElementTypeOrSelf(getInputData().getType()));
}
