// (c) Copyright 2022 - 2025 Advanced Micro Devices, Inc. All Rights Reserved.

// =============================================================================
//
// This file provides definition of ONNX dialect Attention operation.
//
//===----------------------------------------------------------------------===//

#include "src/Dialect/ONNX/ONNXOps.hpp"

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace mlir::OpTrait::util;
using namespace onnx_mlir;

namespace onnx_mlir {

template <>
LogicalResult ONNXAttentionOpShapeHelper::computeShape() {
  auto attentionOp = cast<ONNXAttentionOp>(op);

  const int64_t rank = createIE->getShapedTypeRank(attentionOp.getQ());
  if (rank != 3 && rank != 4)
    return failure();

  DimsExpr qShape;
  createIE->getShapeAsDims(attentionOp.getQ(), qShape);
  DimsExpr kShape;
  createIE->getShapeAsDims(attentionOp.getK(), kShape);
  DimsExpr vShape;
  createIE->getShapeAsDims(attentionOp.getV(), vShape);

  const auto qNumHeads = attentionOp.getQNumHeads();
  const auto kvNumHeads = attentionOp.getKvNumHeads();

  const auto normalizeInputTo4D =
      [](DimsExpr inputShape, std::optional<int64_t> numHeads) -> DimsExpr {
    DimsExpr shape4D = inputShape;
    if (inputShape.size() == 4)
      return shape4D;

    assert(numHeads && "*_num_heads attributes must be present with 3D inputs");
    shape4D.insert(shape4D.begin() + 1, LitIE(*numHeads));
    shape4D[3] = shape4D[3].floorDiv(shape4D[1]);

    return shape4D;
  };

  const DimsExpr qShape4D = normalizeInputTo4D(qShape, qNumHeads);
  const DimsExpr kShape4D = normalizeInputTo4D(kShape, kvNumHeads);
  const DimsExpr vShape4D = normalizeInputTo4D(vShape, kvNumHeads);

  DimsExpr outputDims = qShape;
  if (rank == 4) {
    outputDims[3] = vShape4D[3];
  } else /*if (rank == 3)*/ {
    outputDims[2] = qShape4D[1] * vShape4D[3];
  }
  setOutputDims(outputDims, 0);

  DimsExpr presentKeyDims = kShape4D;
  DimsExpr presentValueDims = vShape4D;
  IndexExpr totalSeqLength = kShape4D[2];
  if (!isNoneValue(attentionOp.getPastKey())) {
    // A supplied cache with unknown shape is not an empty cache. Its length
    // remains unknown unless either member of the cache pair has known rank.
    IndexExpr pastSeqLength = QuestionmarkIndexExpr(/*isFloat*/ false);
    for (Value past : {attentionOp.getPastKey(), attentionOp.getPastValue()}) {
      if (!hasShapeAndRank(past))
        continue;
      DimsExpr pastShape;
      createIE->getShapeAsDims(past, pastShape);
      if (pastShape.size() != 4)
        return failure();
      pastSeqLength = pastShape[2];
      if (pastSeqLength.isLiteral())
        break;
    }
    totalSeqLength = pastSeqLength + kShape4D[2];
  }
  presentKeyDims[2] = totalSeqLength;
  presentValueDims[2] = totalSeqLength;
  if (!isNoneValue(attentionOp.getPresentKey()))
    setOutputDims(presentKeyDims, 1);
  if (!isNoneValue(attentionOp.getPresentValue()))
    setOutputDims(presentValueDims, 2);
  if (!isNoneValue(attentionOp.getQkMatmulOutput())) {
    DimsExpr qkOutputDims = qShape4D;
    qkOutputDims[3] = totalSeqLength;
    setOutputDims(qkOutputDims, 3);
  }

  return success();
}

} // namespace onnx_mlir

//===----------------------------------------------------------------------===//
// Verify
//===----------------------------------------------------------------------===//

LogicalResult ONNXAttentionOp::verify() {
  if (getLeftWindowSize() < -1 || getRightWindowSize() < -1)
    return emitOpError("window sizes must be -1 or nonnegative");

  const bool hasPastKey = !isNoneValue(getPastKey());
  const bool hasPastValue = !isNoneValue(getPastValue());
  if (hasPastKey != hasPastValue)
    return emitOpError(
        "inputs 'past_key' and 'past_value' must be used together");
  if (isNoneValue(getPresentKey()) != isNoneValue(getPresentValue()))
    return emitOpError(
        "outputs 'present_key' and 'present_value' must be used together");
  for (Value past : {getPastKey(), getPastValue()})
    if (hasShapeAndRank(past) &&
        cast<ShapedType>(past.getType()).getRank() != 4)
      return emitOpError("past key/value caches must have rank 4");
  if ((getQNumHeads() && *getQNumHeads() <= 0) ||
      (getKvNumHeads() && *getKvNumHeads() <= 0))
    return emitOpError("q_num_heads and kv_num_heads must be positive");
  if (!isNoneValue(getNonpadKvSeqlen())) {
    if (hasPastKey || hasPastValue || !isNoneValue(getPresentKey()) ||
        !isNoneValue(getPresentValue()))
      return emitOpError("input 'nonpad_kv_seqlen' cannot be used with past or "
                         "present key/value caches");
    if (hasShapeAndRank(getNonpadKvSeqlen())) {
      const auto lengthsType = cast<ShapedType>(getNonpadKvSeqlen().getType());
      if (lengthsType.getRank() != 1)
        return emitOpError("input 'nonpad_kv_seqlen' must have rank 1");
      if (hasShapeAndRank(getQ())) {
        const auto qType = cast<ShapedType>(getQ().getType());
        if (qType.getRank() > 0 && !qType.isDynamicDim(0) &&
            !lengthsType.isDynamicDim(0) &&
            qType.getDimSize(0) != lengthsType.getDimSize(0))
          return emitOpError(
              "input 'nonpad_kv_seqlen' must match the batch size");
      }
    }
  }

  ONNXAttentionOpAdaptor adaptor(*this);

  Value q = adaptor.getQ();
  if (!hasShapeAndRank(q))
    return success(); // Won't be able to do any more checking at this stage.

  const auto qType = cast<ShapedType>(q.getType());
  const int64_t qRank = qType.getShape().size();
  if (qRank != 3 && qRank != 4)
    return onnx_mlir::Diagnostic::emitOperandHasUnexpectedRankError(
        *this->getOperation(), q, qRank, "3 or 4");

  // check q_num_heads is present for 3D input
  const auto qNumHeads = adaptor.getQNumHeads();
  if (qRank == 3 && !qNumHeads)
    return emitOpError("attribute 'q_num_heads' must be provided when input "
                       "'q' is a 3D tensor.");

  Value k = adaptor.getK();
  Value v = adaptor.getV();
  if (!hasShapeAndRank(k) || !hasShapeAndRank(v))
    return success(); // Won't be able to do any more checking at this stage.

  const auto kType = cast<ShapedType>(k.getType());
  const int64_t kRank = kType.getShape().size();
  if (kRank != 3 && kRank != 4)
    return onnx_mlir::Diagnostic::emitOperandHasUnexpectedRankError(
        *this->getOperation(), k, kRank, "3 or 4");

  const auto vType = cast<ShapedType>(v.getType());
  const int64_t vRank = vType.getShape().size();
  if (vRank != 3 && vRank != 4)
    return onnx_mlir::Diagnostic::emitOperandHasUnexpectedRankError(
        *this->getOperation(), v, vRank, "3 or 4");

  // check kv_num_heads is present for 3D inputs
  const auto kvNumHeads = adaptor.getKvNumHeads();
  if ((kRank == 3 || vRank == 3) && !kvNumHeads)
    return emitOpError("attribute 'kv_num_heads' must be provided when inputs "
                       "'k' or 'v' are 3D tensors.");

  const auto divisibleByNumHeads = [&](const ShapedType &type,
                                       std::optional<int64_t> numHeads,
                                       Value &operand) {
    if (type.getRank() == 3 && !type.isDynamicDim(2)) {
      const auto shape = type.getShape();
      if (type.getRank() == 3 && numHeads && shape[2] % *numHeads != 0)
        return onnx_mlir::Diagnostic::emitDimensionHasUnexpectedValueError(
            *this->getOperation(), operand, 2, shape[2],
            "divisible by " + std::to_string(*numHeads));
    }
    return success();
  };

  const auto qTypeDivisibleByQNumHeads =
      divisibleByNumHeads(qType, qNumHeads, q);
  if (!succeeded(qTypeDivisibleByQNumHeads))
    return qTypeDivisibleByQNumHeads;

  const auto kTypeDivisibleByKVNumHeads =
      divisibleByNumHeads(kType, kvNumHeads, k);
  if (!succeeded(kTypeDivisibleByKVNumHeads))
    return kTypeDivisibleByKVNumHeads;

  const auto vTypeDivisibleByKVNumHeads =
      divisibleByNumHeads(vType, kvNumHeads, v);
  if (!succeeded(vTypeDivisibleByKVNumHeads))
    return vTypeDivisibleByKVNumHeads;

  // Normalize known input shapes to the rank-4 contract before comparing
  // dimensions. Dynamic dimensions defer equality checks.
  const auto normalizeShape = [](ShapedType type,
                                  std::optional<int64_t> numHeads) {
    SmallVector<int64_t, 4> dims(type.getShape());
    if (dims.size() == 3) {
      dims.insert(dims.begin() + 1, *numHeads);
      if (!ShapedType::isDynamic(dims[3]))
        dims[3] /= *numHeads;
    }
    return dims;
  };
  const auto qDims = normalizeShape(qType, qNumHeads);
  const auto kDims = normalizeShape(kType, kvNumHeads);
  const auto vDims = normalizeShape(vType, kvNumHeads);
  const auto differ = [](int64_t lhs, int64_t rhs) {
    return !ShapedType::isDynamic(lhs) && !ShapedType::isDynamic(rhs) &&
           lhs != rhs;
  };
  if (differ(qDims[0], kDims[0]) || differ(qDims[0], vDims[0]))
    return emitOpError("Q, K, and V batch sizes must match");
  if (differ(kDims[1], vDims[1]))
    return emitOpError("K and V head counts must match");
  if (differ(kDims[2], vDims[2]))
    return emitOpError("K and V sequence lengths must match");
  if (differ(qDims[3], kDims[3]))
    return emitOpError("Q and K head sizes must match");
  if (!ShapedType::isDynamic(qDims[1]) && !ShapedType::isDynamic(kDims[1]) &&
      (qDims[1] <= 0 || kDims[1] <= 0 || qDims[1] % kDims[1] != 0))
    return emitOpError(
        "query head count must be a positive multiple of KV head count");

  const auto checkPastShape =
      [&](Value past, ArrayRef<int64_t> currentDims) -> LogicalResult {
    if (!hasShapeAndRank(past))
      return success();
    const auto pastDims = cast<ShapedType>(past.getType()).getShape();
    for (unsigned axis : {0u, 1u, 3u})
      if (differ(pastDims[axis], currentDims[axis]))
        return emitOpError("past cache batch size, head count, and head size "
                           "must match the current key/value");
    return success();
  };
  if (failed(checkPastShape(getPastKey(), kDims)) ||
      failed(checkPastShape(getPastValue(), vDims)))
    return failure();
  if (hasShapeAndRank(getPastKey()) && hasShapeAndRank(getPastValue())) {
    const auto pastKType = cast<ShapedType>(getPastKey().getType());
    const auto pastVType = cast<ShapedType>(getPastValue().getType());
    if (differ(pastKType.getDimSize(2), pastVType.getDimSize(2)))
      return emitOpError("past key/value sequence lengths must match");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Shape Inference
//===----------------------------------------------------------------------===//

LogicalResult ONNXAttentionOp::inferShapes(
    std::function<void(Region &)> /*shapeInferenceFunc*/) {

  // Cannot infer the output shape if the q, k, v operands' shapes are not yet
  // known.
  for (size_t i = 0; i < 3; i++)
    if (!hasShapeAndRank(this->getOperand(i)))
      return success();

  const Type elementType = getElementTypeOrSelf(getQ().getType());
  ONNXAttentionOpShapeHelper shapeHelper(getOperation(), {});
  const Type valueElementType = getElementTypeOrSelf(getV().getType());
  return shapeHelper.computeShapeAndUpdateTypes(
      {elementType, elementType, valueElementType, elementType});
}

//===----------------------------------------------------------------------===//
// Template instantiation
//===----------------------------------------------------------------------===//

namespace onnx_mlir {
template struct ONNXNonSpecificOpShapeHelper<ONNXAttentionOp>;
} // namespace onnx_mlir
