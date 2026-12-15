/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------------- Gather.cpp - Gather Op ------------------------------===//
//
// Copyright (c) 2022-2026 Advanced Micro Devices, Inc.
//
// =============================================================================
//
// This file lowers ONNX GatherOp to TOSA dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSACommon.hpp"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSALegalizeUtils.hpp"
#include "src/Dialect/ONNX/DialectBuilder.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Support/TypeUtilities.hpp"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace onnx_mlir {

namespace {

class ONNXGatherLoweringToTOSA : public OpConversionPattern<ONNXGatherOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  using OpAdaptor = typename ONNXGatherOp::Adaptor;
  LogicalResult matchAndRewrite(ONNXGatherOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticTensorShapes(op, rewriter)))
      return failure();

    auto loc = op.getLoc();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(rewriter, loc);

    Value input = adaptor.getData();
    Value indices = adaptor.getIndices();
    int64_t axis = adaptor.getAxis();

    auto result = op.getResult();

    auto inputType = dyn_cast<TensorType>(input.getType());
    if (!onnx_mlir::isRankedShapedType(inputType))
      return rewriter.notifyMatchFailure(op, "input is not a ranked tensor");

    if (!hasStaticShape(inputType) || !hasStaticShape(indices.getType()) ||
        !hasStaticShape(result.getType()))
      return rewriter.notifyMatchFailure(op, "dynamic shapes not supported");

    auto resultTy = dyn_cast<TensorType>(op.getType());
    if (!onnx_mlir::isRankedShapedType(resultTy))
      return rewriter.notifyMatchFailure(op, "result is not a ranked tensor");
    int64_t inputRank = onnx_mlir::getRank(inputType);

    // onnx allows values beetween [-r, r-1] where r is the rank
    axis = tosa::convertNegativeAxis(axis, inputRank);

    auto indicesType = cast<ShapedType>(indices.getType());

    APInt indicesVal;
    if (indicesType.getRank() == 0 &&
        matchPattern(indices, m_ConstantInt(&indicesVal))) {
      llvm::SmallVector<int64_t, 4> starts(inputType.getRank(), 0);
      llvm::SmallVector<int64_t, 4> size{inputType.getShape()};

      // onnx allows indices to be negative integer
      int64_t indicesValInteger = indicesVal.getSExtValue();
      starts[axis] = indicesValInteger >= 0 ? indicesValInteger
                                            : indicesValInteger + size[axis];

      size[axis] = 1;
      Value sliceOp = create.onnx.slice(input, starts, size);
      auto reshape = create.onnx.reshape(sliceOp, resultTy.getShape());
      tosa::replaceOpPreservingResultNames(rewriter, op, reshape);
      return success();
    }

    ArrayRef<int64_t> inputShape = cast<ShapedType>(inputType).getShape();

    auto indicesElemType = dyn_cast<IntegerType>(indicesType.getElementType());
    // Unsigned indices cannot be negative and so do not need to be normalized
    const bool skipNegativeIndexNormalization =
        indicesElemType && indicesElemType.isUnsigned();

    Value gatherIndices = indices;
    if (!skipNegativeIndexNormalization) {
      // ONNX allows negative indices and TOSA doesn't.
      // We will emit ops to compute
      //   newIndices = indices >= 0 ? indices : indices + dimSize
      // element-wise.

      // Create an 1x..x1 constant containing the size of the gathered
      // dimension.
      auto dimSize = create.tosa.getSplattedConst(inputShape[axis],
          indicesType.getElementType(), indicesType.getRank());
      auto indicesPlusDimSize = create.onnx.add(indices, dimSize);

      auto zero = create.tosa.getSplattedConst(
          (int64_t)0, indicesType.getElementType(), indicesType.getRank());
      Value indicesPositive =
          create.onnx.createOpAndInferShapes<ONNXGreaterOrEqualOp>(
              indices, zero);

      gatherIndices = create.onnx.where(
          indices.getType(), indicesPositive, indices, indicesPlusDimSize);
    }

    auto newGather =
        create.tosa.gather(result, input, gatherIndices, 0, (int32_t)axis);

    if (!newGather.has_value()) {
      return failure();
    }
    tosa::replaceOpPreservingResultNames(rewriter, op, newGather.value());

    return success();
  }
};

} // namespace

void populateLoweringONNXGatherOpToTOSAPattern(ConversionTarget & /*target*/,
    RewritePatternSet &patterns, TypeConverter &typeConverter,
    MLIRContext *ctx) {
  patterns.insert<ONNXGatherLoweringToTOSA>(typeConverter, ctx);
}

} // namespace onnx_mlir
