/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------- ONNXQuantizeLinearOp.cpp - ONNXQuantizeLinearOp---------===//
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
//
// =============================================================================
//
// This file lowers ONNXQuantizeLinearOp operator to TOSA dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "src/Conversion/ONNXToTOSA/DialectBuilder.hpp"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSACommon.hpp"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSALegalizeUtils.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"
#include <src/Dialect/Mlir/IndexExpr.hpp>

using namespace mlir;

namespace onnx_mlir {

namespace {

class ONNXQuantizeLinearOpLoweringToTOSA
    : public OpConversionPattern<ONNXQuantizeLinearOp> {
public:
  ONNXQuantizeLinearOpLoweringToTOSA(
      TypeConverter &typeConverter, MLIRContext *ctx, bool castIsExcluded)
      : OpConversionPattern(typeConverter, ctx),
        castIsExcluded(castIsExcluded) {}

  LogicalResult matchAndRewrite(ONNXQuantizeLinearOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticTensorShapes(op, rewriter)))
      return failure();

    Location loc = op->getLoc();
    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(rewriter, loc);
    auto resultType = dyn_cast_if_present<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!resultType || !resultType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(
          loc, "expected valid tensor result type");
    }

    auto inputType = cast<RankedTensorType>(adaptor.getX().getType());
    if (inputType.getShape() != resultType.getShape())
      return rewriter.notifyMatchFailure(op, "input and result shapes differ");

    if (auto zpTy = dyn_cast<ShapedType>(adaptor.getYZeroPoint().getType());
        zpTy && !zpTy.hasStaticShape()) {
      return rewriter.notifyMatchFailure(
          loc, "expected zero point to have static shape");
    }
    auto scaleTy = dyn_cast<ShapedType>(adaptor.getYScale().getType());
    if (scaleTy && !scaleTy.hasStaticShape()) {
      return rewriter.notifyMatchFailure(
          loc, "expected scale to have static shape");
    }

    if (op.getBlockSize() != 0 || scaleTy.getRank() > 1) {
      return rewriter.notifyMatchFailure(
          loc, "block quantization is not yet supported");
    }

    Type precision = scaleTy.getElementType();
    using DType = onnx::TensorProto;
    switch (op.getPrecision()) {
    case DType::UNDEFINED:
      break;
    case DType::FLOAT:
    case DType::FLOAT16:
    case DType::BFLOAT16:
      precision = convertONNXTypeToMLIRType(
          rewriter, static_cast<DType::DataType>(op.getPrecision()));
      break;
    default:
      precision = Type();
      break;
    }
    if (!precision ||
        (!precision.isF32() && !precision.isF16() && !precision.isBF16()))
      return rewriter.notifyMatchFailure(
          op, "unsupported TOSA QuantizeLinear division precision");
    auto storageType = dyn_cast<IntegerType>(resultType.getElementType());
    if (!storageType || storageType.getWidth() > 16)
      return rewriter.notifyMatchFailure(
          op, "TOSA QuantizeLinear requires integer output up to 16 bits");

    auto axis = tosa::getLinearQuantizationAxis(
        op.getAxis(), resultType.getRank(), scaleTy);
    if (!axis)
      return rewriter.notifyMatchFailure(loc, "axis is invalid");

    Value x = create.onnx.castToNewTensorElementType(adaptor.getX(), precision);

    // TOSA multiplication requires equal operand ranks. ONNX Div lowers to
    // reciprocal followed by multiplication.
    Value scale = tosa::expandShape(
        rewriter, loc, adaptor.getYScale(), *axis, resultType.getRank());
    scale = create.onnx.castToNewTensorElementType(scale, precision);
    Value scaledResult = create.onnx.div(x, scale);

    // Bound the intermediate before conversion to i32 and zero-point addition.
    // The bounds exceed the difference between any two supported output values.
    scaledResult = create.onnx.castToNewTensorElementType(
        scaledResult, rewriter.getF32Type());
    constexpr int64_t limit = 65536;
    scaledResult = tosa::CreateOpAndInfer<mlir::tosa::ClampOp>(rewriter, loc,
        scaledResult.getType(), scaledResult,
        rewriter.getI64IntegerAttr(-limit), rewriter.getI64IntegerAttr(limit),
        rewriter.getF32FloatAttr(-limit), rewriter.getF32FloatAttr(limit));
    // Round the quotient to nearest even before adding the zero point. For
    // example, rounding 8.5 then adding 1 gives 9, while rounding 9.5 gives 10.
    Type arithType = rewriter.getI32Type();
    if (castIsExcluded) {
      // ONNX Cast truncates towards zero, so round explicitly.
      Value rounded = create.onnx.createOpAndInferShapes<ONNXRoundOp>(
          scaledResult.getType(), scaledResult);
      scaledResult = create.onnx.castToNewTensorElementType(rounded, arithType);
    } else {
      // TOSA Cast rounds floating-point values to the nearest even integer.
      scaledResult = tosa::CreateOpAndInfer<mlir::tosa::CastOp>(
          rewriter, loc, resultType.cloneWith({}, arithType), scaledResult)
                         .getResult();
    }

    Value shifted = scaledResult;
    if (!isa<NoneType>(adaptor.getYZeroPoint().getType())) {
      // Match the quotient's rank and use i32 for the zero-point addition.
      Value zp = tosa::expandShape(
          rewriter, loc, adaptor.getYZeroPoint(), *axis, resultType.getRank());
      shifted = create.onnx.add(
          scaledResult, create.onnx.castToNewTensorElementType(zp, arithType));
    }

    // Saturate to the destination integer range before narrowing.
    unsigned width = storageType.getWidth();
    int64_t min = storageType.isUnsigned()
                      ? 0
                      : APInt::getSignedMinValue(width).getSExtValue();
    int64_t max = storageType.isUnsigned()
                      ? APInt::getMaxValue(width).getZExtValue()
                      : APInt::getSignedMaxValue(width).getSExtValue();
    Value clampedRes = tosa::CreateOpAndInfer<mlir::tosa::ClampOp>(rewriter,
        loc, shifted.getType(), shifted, rewriter.getI64IntegerAttr(min),
        rewriter.getI64IntegerAttr(max), rewriter.getF32FloatAttr(min),
        rewriter.getF32FloatAttr(max));

    Value result = create.onnx.castToNewTensorElementType(
        clampedRes, resultType.getElementType());

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  /// Whether onnx.Cast is kept out of the TOSA conversion, in which case this
  /// pattern must not create tosa.cast operations either.
  bool castIsExcluded;
};

} // namespace

void populateLoweringONNXQuantizeLinearOpToTOSAPattern(ConversionTarget &target,
    RewritePatternSet &patterns, TypeConverter &typeConverter,
    MLIRContext *ctx) {
  const bool castIsExcluded =
      target.getOpAction(OperationName(ONNXCastOp::getOperationName(), ctx)) ==
      ConversionTarget::LegalizationAction::Legal;
  patterns.insert<ONNXQuantizeLinearOpLoweringToTOSA>(
      typeConverter, ctx, castIsExcluded);
}

} // namespace onnx_mlir
