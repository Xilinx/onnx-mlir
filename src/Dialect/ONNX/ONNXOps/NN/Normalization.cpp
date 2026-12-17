/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------ Normalization.cpp - ONNX Operations ---------------===//
//
// Copyright 2019-2024 The IBM Research Authors.
//
// =============================================================================
//
// This file provides definition of ONNX dialect Normalization operation.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace mlir::OpTrait::util;
using namespace onnx_mlir;

//===----------------------------------------------------------------------===//
// BatchNormalizationInferenceMode
//===----------------------------------------------------------------------===//

namespace onnx_mlir {

template <>
LogicalResult ONNXBatchNormalizationInferenceModeOpShapeHelper::computeShape() {
  // Single output in inference mode, Y same shape as X.
  ONNXBatchNormalizationInferenceModeOpAdaptor operandAdaptor(operands);
  return setOutputDimsFromOperand(operandAdaptor.getX());
}

template <>
LogicalResult ONNXBatchNormalizationOpShapeHelper::computeShape() {
  // Single output in inference mode, Y same shape as X.
  ONNXBatchNormalizationOpAdaptor operandAdaptor(operands);

  // Input, RunningMean and RunningVar have the same dimensions as their inputs
  // counterparts.
  auto inputShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getX()).succeeded();
  auto meanShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getInputMean(), 1).succeeded();
  auto varShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getInputVar(), 2).succeeded();
  return LogicalResult::success(
      inputShapeInferRes && meanShapeInferRes && varShapeInferRes);
}

template <typename BatchNormOpShapeHelper>
LogicalResult inferShapesForBatchNorm(Operation *op, Value input, Value scale,
    Value bias, Value mean, Value variance) {
  if (!hasShapeAndRank(input) || !hasShapeAndRank(scale) ||
      !hasShapeAndRank(bias) || !hasShapeAndRank(mean) ||
      !hasShapeAndRank(variance))
    return success();

  // Verifier code.
  auto inputTensorTy = cast<RankedTensorType>(input.getType());
  auto scaleTensorTy = cast<RankedTensorType>(scale.getType());
  auto biasTensorTy = cast<RankedTensorType>(bias.getType());
  auto meanTensorTy = cast<RankedTensorType>(mean.getType());
  auto varianceTensorTy = cast<RankedTensorType>(variance.getType());

  // Check whether the shapes of scale, bias, mean and variance are valid.
  // Operand's dimensions can be in the form of NxCxD1xD2x...xDn or N.
  // In case of N, C is assumed to be 1.
  // 2-D tensors are assumed to be of shape NxC
  // Shapes of scale, bias, mean and variance must be C.
  int64_t c = ShapedType::kDynamic;
  if (inputTensorTy.getShape().size() == 1) {
    c = 1;
  } else if (inputTensorTy.getShape().size() >= 2) {
    c = (!inputTensorTy.isDynamicDim(1)) ? inputTensorTy.getShape()[1]
                                         : ShapedType::kDynamic;
  }

  if (!ShapedType::isDynamic(c)) {
    auto s = scaleTensorTy.getShape();
    auto b = biasTensorTy.getShape();
    auto m = meanTensorTy.getShape();
    auto v = varianceTensorTy.getShape();

    if ((s.size() != 1) || (!ShapedType::isDynamic(s[0]) && s[0] != c))
      return op->emitError("Wrong rank for the scale");
    if ((b.size() != 1) || (!ShapedType::isDynamic(b[0]) && b[0] != c))
      return op->emitError("Wrong rank for the bias");
    if ((m.size() != 1) || (!ShapedType::isDynamic(m[0]) && m[0] != c))
      return op->emitError("Wrong rank for the mean");
    if ((v.size() != 1) || (!ShapedType::isDynamic(v[0]) && v[0] != c))
      return op->emitError("Wrong rank for the variance");
  }

  // The output tensor of the same shape as the input.
  Type elementType = inputTensorTy.getElementType();
  BatchNormOpShapeHelper shapeHelper(op, {});
  return shapeHelper.computeShapeAndUpdateType(elementType);
}

template <>
LogicalResult ONNXBatchNormalizationV9OpShapeHelper::computeShape() {
  // Single output in inference mode, Y same shape as X.
  ONNXBatchNormalizationV9OpAdaptor operandAdaptor(operands);

  // Input, RunningMean and RunningVar have the same dimensions as their inputs
  // counterparts.
  auto inputShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getX()).succeeded();
  auto meanShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getMean(), 1).succeeded();
  auto varShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getVar(), 2).succeeded();
  auto savedMeanShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getMean(), 3).succeeded();
  auto savedVarShapeInferRes =
      setOutputDimsFromOperand(operandAdaptor.getVar(), 4).succeeded();
  return LogicalResult::success(inputShapeInferRes && meanShapeInferRes &&
                                varShapeInferRes && savedMeanShapeInferRes &&
                                savedVarShapeInferRes);
}

} // namespace onnx_mlir

LogicalResult ONNXBatchNormalizationInferenceModeOp::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  return inferShapesForBatchNorm<
      ONNXBatchNormalizationInferenceModeOpShapeHelper>(
      getOperation(), getX(), getScale(), getB(), getMean(), getVar());
}

LogicalResult ONNXBatchNormalizationOp::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  // Cannot infer shape if no shape exists.

  return inferShapesForBatchNorm<ONNXBatchNormalizationOpShapeHelper>(
      getOperation(), getX(), getScale(), getB(), getInputMean(),
      getInputVar());
}

LogicalResult ONNXBatchNormalizationV9Op::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  return inferShapesForBatchNorm<ONNXBatchNormalizationV9OpShapeHelper>(
      getOperation(), getX(), getScale(), getB(), getMean(), getVar());
}

namespace onnx_mlir {
template struct ONNXNonSpecificOpShapeHelper<
    ONNXBatchNormalizationInferenceModeOp>;

template struct ONNXNonSpecificOpShapeHelper<ONNXBatchNormalizationOp>;
} // namespace onnx_mlir

//===----------------------------------------------------------------------===//
// InstanceNormalization
//===----------------------------------------------------------------------===//

LogicalResult ONNXInstanceNormalizationOp::verify() {
  ONNXInstanceNormalizationOpAdaptor operandAdaptor =
      ONNXInstanceNormalizationOpAdaptor(*this);
  // Get operands.
  auto input = operandAdaptor.getInput();
  auto scale = operandAdaptor.getScale();
  auto B = operandAdaptor.getB();

  // Check input.
  if (!hasShapeAndRank(input)) {
    // Won't be able to do any checking at this stage.
    return success();
  }
  auto inputType = mlir::cast<ShapedType>(input.getType());
  auto inputShape = inputType.getShape();
  auto inputElementType = inputType.getElementType();
  int64_t spatialRank = inputShape.size() - 2;
  // If ranked, verify ranks of inputs.
  if (spatialRank < 1)
    return emitOpError("Spatial rank must be strictly positive");

  // Check bias B.
  if (hasShapeAndRank(B)) {
    // Can check at this stage.
    auto bType = mlir::cast<ShapedType>(B.getType());
    auto bShape = bType.getShape();
    if (bShape.size() != 1)
      return emitOpError("Bias should have a rank of one");
    if (bShape[0] != ShapedType::kDynamic &&
        inputShape[1] != ShapedType::kDynamic && bShape[0] != inputShape[1])
      return emitOpError(
          "Bias should have same dimension as the second dimension of input");
    if (!mlir::isa<mlir::quant::QuantizedType>(inputElementType) &&
        bType.getElementType() != inputElementType)
      return emitOpError("Bias should have same element type as input");
  }

  // Check scale.
  if (hasShapeAndRank(scale)) {
    // Can check at this stage.
    auto scaleType = mlir::cast<ShapedType>(scale.getType());
    auto scaleShape = scaleType.getShape();
    if (scaleShape.size() != 1)
      return emitOpError("Scale should have a rank of one");
    if (scaleShape[0] != ShapedType::kDynamic &&
        inputShape[1] != ShapedType::kDynamic && scaleShape[0] != inputShape[1])
      return emitOpError(
          "Scale should have same dimension as the second dimension of input");
    if (!mlir::isa<mlir::quant::QuantizedType>(inputElementType) &&
        scaleType.getElementType() != inputElementType)
      return emitOpError("Scale should have same element type as input");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// GroupNormalizationV18
//===----------------------------------------------------------------------===//
LogicalResult ONNXGroupNormalizationV18Op::verify() {
  ONNXGroupNormalizationV18OpAdaptor(*this);
  llvm::outs()
      << "\nWarning: The previous understanding of Opset 18 for "
         "GroupNormalization "
         "is incorrect. As shown in the following issue: "
         "https://github.com/onnx/onnx/issues/5466.Rather, use Opset 21 for "
         "GroupNormalization instead."
      << "\n\n";
  return success();
}

// TODO: should there be a shape inference for this one?

//===----------------------------------------------------------------------===//
// Normalization verification
//===----------------------------------------------------------------------===//

static Type getExpressedElementType(Value value) {
  Type elementType = cast<ShapedType>(value.getType()).getElementType();
  if (auto quantType = dyn_cast<quant::QuantizedType>(elementType))
    return quantType.getExpressedType();
  return elementType;
}

static LogicalResult verifyNormalizationAxis(
    Operation *op, int64_t axis, int64_t rank) {
  if (!isAxisInRange(axis, rank))
    return op->emitOpError("axis must be in [-r, r) range]");
  return success();
}

static LogicalResult verifyLayerNormOperand(
    ONNXLayerNormalizationOp op, Value operand, StringRef name) {
  if (!hasShapeAndRank(operand))
    return success();

  ArrayRef<int64_t> inputShape =
      cast<ShapedType>(op.getX().getType()).getShape();
  ArrayRef<int64_t> operandShape =
      cast<ShapedType>(operand.getType()).getShape();
  SmallVector<int64_t> broadcastShape;
  if (!getBroadcastedShape(inputShape, operandShape, broadcastShape))
    return op.emitOpError("LayerNormalization op with incompatible ")
           << name << " shapes (broadcast)";
  if (broadcastShape.size() != inputShape.size())
    return op.emitOpError("LayerNormalization op with incompatible ")
           << name << " shapes (unidirectional broadcast)";
  if (getExpressedElementType(operand) != getExpressedElementType(op.getX()))
    return op.emitOpError("LayerNormalization op with incompatible ")
           << name << " type";
  return success();
}

namespace onnx_mlir {

template <typename OP_TYPE>
mlir::LogicalResult ONNXLNOpShapeHelper<OP_TYPE>::computeShape() {
  typename OP_TYPE::Adaptor operandAdaptor(operands);
  OP_TYPE lnOp = llvm::cast<OP_TYPE>(op);

  // Get rank and axis attribute.
  Value X = operandAdaptor.getX();
  int64_t XRank = mlir::cast<ShapedType>(X.getType()).getRank();
  int64_t axis = getAxisInRange(lnOp.getAxis(), XRank);

  // Compute the shape of the first output and all the inputs.
  llvm::SmallVector<Value, 3> operandsForBroadcast;
  operandsForBroadcast.emplace_back(X);
  operandsForBroadcast.emplace_back(operandAdaptor.getScale());
  if (!isNoneValue(operandAdaptor.getB()))
    operandsForBroadcast.emplace_back(operandAdaptor.getB());
  if (failed(ONNXBroadcastOpShapeHelper::customComputeShape(
          operandsForBroadcast, nullptr)))
    return failure();

  // The optional statistics use the same reduced shape.
  for (unsigned index : {1, 2}) {
    if (isNoneValue(lnOp->getResult(index)))
      continue;
    DimsExpr statisticsShape(getOutputDims(0));
    for (int64_t r = axis; r < XRank; ++r)
      statisticsShape[r] = LitIE(1);
    setOutputDims(statisticsShape, index, false);
  }
  return success();
}
} // namespace onnx_mlir

//===----------------------------------------------------------------------===//
// LayerNormalization
//===----------------------------------------------------------------------===//

LogicalResult ONNXLayerNormalizationOp::verify() {
  if (!hasShapeAndRank(getX()))
    return success();
  int64_t rank = cast<ShapedType>(getX().getType()).getRank();
  if (failed(verifyNormalizationAxis(getOperation(), getAxis(), rank)) ||
      failed(verifyLayerNormOperand(*this, getB(), "B")))
    return failure();
  return verifyLayerNormOperand(*this, getScale(), "scale");
}

std::vector<Type> ONNXLayerNormalizationOp::resultTypeInference() {
  Type inputElementType = cast<ShapedType>(getX().getType()).getElementType();
  // Statistics use stash_type independently of the input's element type,
  // unless stash_type has no MLIR element type (e.g. 0, UNDEFINED).
  Type statisticsElementType =
      mlirTypeOfBType(btypeOfOnnxDataType(getStashType()), getContext());
  if (!statisticsElementType)
    statisticsElementType = inputElementType;
  const Type outputType = UnrankedTensorType::get(inputElementType);
  const Type statisticsType = UnrankedTensorType::get(statisticsElementType);
  return {outputType, statisticsType, statisticsType};
}

LogicalResult ONNXLayerNormalizationOp::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  // If any input is not ranked tensor, do nothing. Account for possibly null
  // inputs (B).
  if (!hasShapeAndRank(getX()) || !hasShapeAndRank(getScale()) ||
      (!isNoneValue(getB()) && !hasShapeAndRank(getB())))
    return success();
  SmallVector<Type, 3> elementTypes;
  for (Type type : resultTypeInference())
    elementTypes.push_back(cast<ShapedType>(type).getElementType());
  ONNXLayerNormalizationOpShapeHelper shapeHelper(getOperation(), {});
  return shapeHelper.computeShapeAndUpdateTypes(elementTypes);
}

//===----------------------------------------------------------------------===//
// RMSNormalization
//===----------------------------------------------------------------------===//

LogicalResult ONNXRMSNormalizationOpShapeHelper::computeShape() {
  return setOutputDimsFromOperand(operands.front());
}

LogicalResult ONNXRMSNormalizationOp::verify() {
  Type stashType =
      mlirTypeOfBType(btypeOfOnnxDataType(getStashType()), getContext());
  if (!isa_and_nonnull<Float16Type, Float32Type, Float64Type, BFloat16Type>(
          stashType))
    return emitOpError("stash_type must be FLOAT16, FLOAT, DOUBLE or BFLOAT16");

  if (getExpressedElementType(getX()) != getExpressedElementType(getScale()))
    return emitOpError("incompatible scale type");

  if (hasShapeAndRank(getX())) {
    int64_t rank = cast<ShapedType>(getX().getType()).getRank();
    if (failed(verifyNormalizationAxis(getOperation(), getAxis(), rank)))
      return failure();
    if (hasShapeAndRank(getScale()) &&
        !isUnidirectionallyBroadcastable(
            cast<ShapedType>(getScale().getType()).getShape(),
            cast<ShapedType>(getX().getType()).getShape()))
      return emitOpError("scale must be unidirectionally broadcastable to X");
  }
  return success();
}

LogicalResult ONNXRMSNormalizationOp::inferShapes(
    std::function<void(Region &)> /*doShapeInference*/) {
  if (!hasShapeAndRank(getX()))
    return success();
  Type elementType = cast<ShapedType>(getX().getType()).getElementType();
  ONNXRMSNormalizationOpShapeHelper shapeHelper(
      getOperation(), {}, nullptr, nullptr);
  return shapeHelper.computeShapeAndUpdateType(elementType);
}
