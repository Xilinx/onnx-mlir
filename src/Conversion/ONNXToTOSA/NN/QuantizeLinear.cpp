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
  ONNXQuantizeLinearOpLoweringToTOSA(TypeConverter &typeConverter,
      MLIRContext *ctx, bool castIsExcluded, bool clipIsExcluded)
      : OpConversionPattern(typeConverter, ctx), castIsExcluded(castIsExcluded),
        clipIsExcluded(clipIsExcluded) {}

  LogicalResult matchAndRewrite(ONNXQuantizeLinearOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticTensorShapes(op, rewriter)))
      return failure();

    Location loc = op->getLoc();
    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(rewriter, loc);
    auto resultType = dyn_cast_if_present<ShapedType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!resultType || !resultType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(
          loc, "expected valid tensor result type");
    }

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

    if (scaleTy.getRank() > 1) {
      return rewriter.notifyMatchFailure(
          loc, "block quantization is not yet supported");
    }

    if (const auto outputDtype =
            static_cast<onnx::TensorProto_DataType>(op.getOutputDtype());
        outputDtype != onnx::TensorProto_DataType_UNDEFINED) {
      return rewriter.notifyMatchFailure(
          loc, "custom output dtype not yet supported");
    }

    if (!op.getSaturate()) {
      return rewriter.notifyMatchFailure(loc, "Only saturate=1 is supported");
    }

    int64_t axis = op.getAxis();
    // See https://github.com/onnx/onnx/issues/6067
    if (axis == 1 && (resultType.getRank() == 1 || resultType.getRank() == 0))
      axis = 0;
    if (resultType.getRank() != 0 &&
        (axis < -resultType.getRank() || axis >= resultType.getRank())) {
      return rewriter.notifyMatchFailure(loc, "axis is invalid");
    }
    if (axis < 0)
      axis += resultType.getRank();

    Value x = adaptor.getX();

    // Quantization formula is saturate((x / y_scale) + y_zero_point)
    // tosa.mul doesn't allow different ranks
    auto expandedScaleFactorConst = tosa::expandShape(
        rewriter, loc, adaptor.getYScale(), axis, resultType.getRank());
    // Replace the division by a reciprocal followed by a mul
    Value recOp = tosa::CreateOpAndInfer<mlir::tosa::ReciprocalOp>(rewriter,
        loc, expandedScaleFactorConst.getType(), expandedScaleFactorConst)
                      .getResult();
    Value scaledResult = create.onnx.mul(x, recOp);

    // Quantization to i4/i8/16/ is particular since the intermediate result of
    // (x / y_scale) must round to the nearest even. This is particularly
    // important if the intermediate result is e.g. 8.5. If we don't round to
    // the nearest even before adding the (potentially odd) zero point, we would
    // end up with a different result
    bool quantizingToInt = isa<IntegerType>(resultType.getElementType());
    if (quantizingToInt) {
      // ONNX QuantizeLinear op supports those integer zero point types:
      // int16, int4, int8, uint16, uint4, uint8
      // Convert the scaled result to a safe bitwith (i32) that avoids
      // underflows/overflows
      Type arithType = rewriter.getI32Type();
      if (castIsExcluded) {
        // Round before casting: ONNX Cast truncates towards zero.
        Value rounded = create.onnx.createOpAndInferShapes<ONNXRoundOp>(
            scaledResult.getType(), scaledResult);
        scaledResult =
            create.onnx.castToNewTensorElementType(rounded, arithType);
      } else {
        // tosa.cast rounds half-to-even, so it doesn't require an explicit
        // rounding op.
        scaledResult = tosa::CreateOpAndInfer<mlir::tosa::CastOp>(
            rewriter, loc, resultType.cloneWith({}, arithType), scaledResult)
                           .getResult();
      }
    }

    // If there is no zero point, we are done
    if (isa<NoneType>(adaptor.getYZeroPoint().getType())) {
      Value result = create.onnx.castToNewTensorElementType(
          scaledResult, resultType.getElementType());
      tosa::replaceOpPreservingResultNames(rewriter, op, result);
      return success();
    }

    Value expandedZpConst = tosa::expandShape(
        rewriter, loc, adaptor.getYZeroPoint(), axis, resultType.getRank());

    // Cast the expandedZpConst to have the same rank and element type as
    // the scaledResult. tosa.add doesn't allow different ranks
    Value castedZp;
    if (quantizingToInt) {
      castedZp = create.onnx.castToNewTensorElementType(
          expandedZpConst, rewriter.getI32Type());
    } else {
      // zpConst has the same type as the result of QLinear which is always
      // smaller than the input type. Cast it to the input type.
      auto castedZpType = cast<ShapedType>(expandedScaleFactorConst.getType());
      castedZp = create.onnx.castToNewTensorElementType(
          expandedZpConst, castedZpType.getElementType());
    }

    Value addOp = create.onnx.add(scaledResult, castedZp);

    Value clampedRes = addOp;
    if (auto integerType = dyn_cast<IntegerType>(resultType.getElementType()))
      clampedRes = saturateIntegerResult(rewriter, loc, addOp, integerType);

    // Cast into the result type
    Value result = create.onnx.castToNewTensorElementType(
        clampedRes, resultType.getElementType());

    tosa::replaceOpPreservingResultNames(rewriter, op, result);
    return success();
  }

private:
  Value saturateIntegerResult(ConversionPatternRewriter &rewriter, Location loc,
      Value value, IntegerType destination) const {
    unsigned width = destination.getWidth();
    APInt minVal = destination.isUnsigned() ? APInt::getZero(width)
                                            : APInt::getSignedMinValue(width);
    APInt maxVal = destination.isUnsigned() ? APInt::getMaxValue(width)
                                            : APInt::getSignedMaxValue(width);
    if (clipIsExcluded) {
      auto integerType =
          cast<IntegerType>(cast<ShapedType>(value.getType()).getElementType());
      auto scalarType = RankedTensorType::get({}, integerType);
      OnnxBuilder onnx(rewriter, loc);
      Value min = onnx.constant(DenseElementsAttr::get(
          scalarType, minVal.sextOrTrunc(integerType.getWidth())));
      Value max = onnx.constant(DenseElementsAttr::get(
          scalarType, maxVal.zextOrTrunc(integerType.getWidth())));
      return ONNXClipOp::create(
          rewriter, loc, value.getType(), value, min, max);
    }
    return tosa::CreateOpAndInfer<mlir::tosa::ClampOp>(rewriter, loc,
        value.getType(), value,
        rewriter.getIntegerAttr(rewriter.getI64Type(), minVal.sext(64)),
        rewriter.getIntegerAttr(rewriter.getI64Type(), maxVal.zext(64)),
        rewriter.getFloatAttr(
            rewriter.getF32Type(), (float)minVal.getSExtValue()),
        rewriter.getFloatAttr(
            rewriter.getF32Type(), (float)maxVal.getZExtValue()));
  }

  /// These ONNX operations are preserved by the conversion target.
  bool castIsExcluded;
  bool clipIsExcluded;
};

} // namespace

void populateLoweringONNXQuantizeLinearOpToTOSAPattern(ConversionTarget &target,
    RewritePatternSet &patterns, TypeConverter &typeConverter,
    MLIRContext *ctx) {
  const bool castIsExcluded =
      target.getOpAction(OperationName(ONNXCastOp::getOperationName(), ctx)) ==
      ConversionTarget::LegalizationAction::Legal;
  const bool clipIsExcluded =
      target.getOpAction(OperationName(ONNXClipOp::getOperationName(), ctx)) ==
      ConversionTarget::LegalizationAction::Legal;
  patterns.insert<ONNXQuantizeLinearOpLoweringToTOSA>(
      typeConverter, ctx, castIsExcluded, clipIsExcluded);
}

} // namespace onnx_mlir
