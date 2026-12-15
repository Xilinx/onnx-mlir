/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------------- Elementwise.cpp - Elementwise Op --------------------===//
//
// Copyright (c) 2022-2026 Advanced Micro Devices, Inc.
//
// =============================================================================
//
// This file lowers ONNX element-wise operators to TOSA dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/LogicalResult.h"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSACommon.hpp"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSALegalizeUtils.hpp"
#include <src/Conversion/ONNXToTOSA/DialectBuilder.hpp>

using namespace mlir;

namespace onnx_mlir {

template <>
struct TOSADialectOp<ONNXNegOp> {
  using Op = mlir::tosa::NegateOp;
};

struct IsIntOrFloat {
  static LogicalResult checkType(
      ConversionPatternRewriter &rewriter, Type scalarType, Operation *op) {
    if (!isa<FloatType>(scalarType) && !isTOSAInt(scalarType)) {
      return rewriter.notifyMatchFailure(
          op, "this operation only supports signed integer or float types");
    }
    return success();
  }
};

struct IsInt {
  static LogicalResult checkType(
      ConversionPatternRewriter &rewriter, Type scalarType, Operation *op) {
    if (!isTOSAInt(scalarType)) {
      return rewriter.notifyMatchFailure(
          op, "this operation only supports int types");
    }
    return success();
  }
};

struct IsFloat {
  static LogicalResult checkType(
      ConversionPatternRewriter &rewriter, Type scalarType, Operation *op) {
    if (!isa<FloatType>(scalarType)) {
      return rewriter.notifyMatchFailure(
          op, "this operation only supports float types");
    }
    return success();
  }
};

struct IsBool {
  static LogicalResult checkType(
      ConversionPatternRewriter &rewriter, Type scalarType, Operation *op) {
    if (!isTOSABool(scalarType)) {
      return rewriter.notifyMatchFailure(
          op, "this operation only supports bool type");
    }
    return success();
  }
};

template <typename OpAdaptorT, typename TypeChecker, typename TosaOpT>
LogicalResult checkBasicTosaRequirementsForBinaryOps(
    ConversionPatternRewriter &rewriter, Operation *op, OpAdaptorT adaptor,
    Type resultType) {
  Value lhs = adaptor.getOperands()[0];
  auto lhsType = dyn_cast<TensorType>(lhs.getType());

  Value rhs = adaptor.getOperands()[1];
  auto rhsType = dyn_cast<TensorType>(rhs.getType());

  auto resultTensorType = dyn_cast<TensorType>(resultType);
  if (!lhsType || !rhsType || !resultTensorType) {
    return rewriter.notifyMatchFailure(op, "Tosa only supports TensorTypes");
  }

  Type resultElementType = resultTensorType.getElementType();

  if (TosaOpT::template hasTrait<
          ::mlir::OpTrait::SameOperandsAndResultElementType>()) {
    if (lhsType.getElementType() != rhsType.getElementType() ||
        lhsType.getElementType() != resultElementType) {
      return rewriter.notifyMatchFailure(
          op, "lhs, rhs and result must have the same type");
    }
  }

  if (failed(TypeChecker::checkType(rewriter, resultElementType, op))) {
    return failure();
  }

  return success();
}

// Element-wise unary ops lowering to TOSA dialect.
//===----------------------------------------------------------------------===//
template <typename ElementwiseUnaryOpONNX, typename ElementwiseUnaryOpTOSA,
    typename InputType, typename OutputType>
class ONNXElementwiseUnaryOpLoweringToTOSA
    : public OpConversionPattern<ElementwiseUnaryOpONNX> {
public:
  using OpConversionPattern<ElementwiseUnaryOpONNX>::OpConversionPattern;
  using OpAdaptor = typename ElementwiseUnaryOpONNX::Adaptor;
  LogicalResult matchAndRewrite(ElementwiseUnaryOpONNX op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    Value input = *adaptor.getODSOperands(0).begin();
    auto inputType = dyn_cast<TensorType>(input.getType());
    Value output = op.getResult();
    auto outputType = dyn_cast<TensorType>(output.getType());

    if (!inputType || !outputType) {
      return rewriter.notifyMatchFailure(op, "Tosa only supports TensorTypes");
    }

    Type inputElementType = inputType.getElementType();
    Type outputElementType = outputType.getElementType();

    if (failed(InputType::checkType(rewriter, inputElementType, op)))
      return failure();

    if (failed(InputType::checkType(rewriter, outputElementType, op)))
      return failure();

    tosa::replaceOpWithNewOpPreservingResultNames<ElementwiseUnaryOpTOSA>(
        rewriter, op, op.getType(), *adaptor.getODSOperands(0).begin());
    return success();
  }
};

template <typename ONNXOpT, typename TosaOpT, typename TypeChecker>
class ONNXBinaryElementwiseOpLoweringToTOSA
    : public OpConversionPattern<ONNXOpT> {
public:
  using OpConversionPattern<ONNXOpT>::OpConversionPattern;
  using OpAdaptor = typename ONNXOpT::Adaptor;
  LogicalResult matchAndRewrite(ONNXOpT op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    if (failed(checkBasicTosaRequirementsForBinaryOps<OpAdaptor, TypeChecker,
            TosaOpT>(rewriter, op, adaptor, op.getResult().getType())))
      return failure();

    auto loc = op.getLoc();
    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];

    if (TosaOpT::template hasTrait<
            mlir::OpTrait::ResultsBroadcastableShape>()) {
      OnnxBuilder onnxBuilder(rewriter, loc);
      tosa::equalizeRanks(onnxBuilder, lhs, rhs);
    }

    tosa::replaceOpWithNewOpPreservingResultNames<TosaOpT>(
        rewriter, op, op.getType(), lhs, rhs);

    return success();
  }
};

class ONNXMulOpLoweringToTosa : public OpConversionPattern<ONNXMulOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXMulOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    if (failed(checkBasicTosaRequirementsForBinaryOps<OpAdaptor, IsIntOrFloat,
            mlir::tosa::MulOp>(
            rewriter, op, adaptor, op.getResult().getType())))
      return failure();

    Value lhs = adaptor.getA();
    Value rhs = adaptor.getB();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());
    tosa::equalizeRanks(create.onnx, lhs, rhs);
    Value mulOp = create.tosa.mul(lhs, rhs);
    copySingleResultType(op, mulOp);
    tosa::replaceOpPreservingResultNames(rewriter, op, mulOp);

    return success();
  }
};

class ONNXRoundOpLoweringToTOSA : public OpConversionPattern<ONNXRoundOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(ONNXRoundOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticTensorShapes(op, rewriter)))
      return failure();
    Value input = adaptor.getX();
    auto type = cast<ShapedType>(input.getType());
    if (failed(IsFloat::checkType(rewriter, type.getElementType(), op)))
      return failure();
    OnnxBuilder create(rewriter, op.getLoc());
    // Select the nearest integer, resolving ties to the even neighbour.
    // Emit ONNX operations so each lowering can be excluded independently.
    Type elementType = type.getElementType();
    auto constantType = RankedTensorType::get(
        SmallVector<int64_t>(type.getRank(), 1), elementType);
    auto splat = [&](double value) {
      return create.constant(DenseElementsAttr::get(
          constantType, rewriter.getFloatAttr(elementType, value)));
    };
    Value one = splat(1.0);
    Value two = splat(2.0);
    Value half = splat(0.5);

    Value y =
        create.createOpAndInferShapes<ONNXFloorOp>(input.getType(), input);
    Value r = create.sub(input, y);
    Value yPlusOne = create.add(y, one);
    Value roundUp = create.createOpAndInferShapes<ONNXGreaterOp>(r, half);
    Value nearest = create.where(input.getType(), roundUp, yPlusOne, y);

    Value halfX = create.mul(input, half);
    Value shifted = create.add(halfX, half);
    Value floored =
        create.createOpAndInferShapes<ONNXFloorOp>(shifted.getType(), shifted);
    Value evenNeighbour = create.mul(floored, two);

    Value isTie = create.createOpAndInferShapes<ONNXEqualOp>(r, half);
    Value result = create.where(input.getType(), isTie, evenNeighbour, nearest);
    tosa::replaceOpPreservingResultNames(rewriter, op, result);
    return success();
  }
};

class ONNXReluOpLoweringToTOSA : public OpConversionPattern<ONNXReluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXReluOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    Value input = adaptor.getX();

    // Quantized types are not supported right now (in type conversion).
    // Once they are, the input should be rescaled for quantized types. (TBD)
    // Maps to `tosa.clamp` which has both int and fp limits.
    tosa::replaceOpWithNewOpPreservingResultNames<mlir::tosa::ClampOp>(rewriter,
        op, op.getType(), input, rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(std::numeric_limits<int32_t>::max()),
        rewriter.getF32FloatAttr(0.0f),
        rewriter.getF32FloatAttr(std::numeric_limits<float>::max()));
    return success();
  }
};

// Support for prelu/leakyrelu adapted from tensorflow to tosa implementation
static LogicalResult legalizeFloatingPointPrelu(Operation *op,
    ConversionPatternRewriter &rewriter, Value input, Value alphaOrSlope,
    TensorType outputType) {
  auto loc = op->getLoc();
  MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(rewriter, loc);
  Value constZero = create.tosa.getSplattedConst(
      0.0, outputType.getElementType(), outputType.getRank());

  tosa::equalizeRanks(create.onnx, input, alphaOrSlope);
  auto mul = create.onnx.mul(input, alphaOrSlope);
  Value greaterEqual = create.onnx.greaterEqual(input, constZero);
  auto select = create.onnx.where(outputType, greaterEqual, input, mul);
  copySingleResultType(op, select);
  tosa::replaceOpPreservingResultNames(rewriter, op, select);
  return success();
}

class ONNXLeakyReluOpLoweringToTOSA
    : public OpConversionPattern<ONNXLeakyReluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  using OpAdaptor = ONNXLeakyReluOp::Adaptor;
  LogicalResult matchAndRewrite(ONNXLeakyReluOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    auto outputType = cast<TensorType>(op.getResult().getType());
    if (failed(IsIntOrFloat::checkType(
            rewriter, outputType.getElementType(), op))) {
      return failure();
    }
    if (!outputType.hasRank()) {
      return rewriter.notifyMatchFailure(
          op, "ONNXLeakyReluOp: Rank required to create splatted const");
    }

    // ONNX docs: alpha : float (default 0.01)
    float alpha = 0.01;
    FloatAttr alphaAttr = adaptor.getAlphaAttr();
    if (alphaAttr) {
      // No easy interface in MLIR to get value as float
      alpha = alphaAttr.getValueAsDouble();
    }
    auto loc = op->getLoc();
    TosaBuilder tosaBuilder(rewriter, loc);
    return legalizeFloatingPointPrelu(op, rewriter, adaptor.getX(),
        tosaBuilder.getSplattedConst(
            alpha, outputType.getElementType(), outputType.getRank()),
        outputType);
  }
};

template <typename OnnxCompOp>
class ONNXComparisonOpLoweringToTOSA : public OpConversionPattern<OnnxCompOp> {
public:
  using OpConversionPattern<OnnxCompOp>::OpConversionPattern;
  using OpAdaptor = typename OnnxCompOp::Adaptor;
  LogicalResult matchAndRewrite(OnnxCompOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    Value input1 = adaptor.getA();
    auto input1ElemType = cast<TensorType>(input1.getType()).getElementType();
    if (failed(IsIntOrFloat::checkType(rewriter, input1ElemType, op))) {
      return failure();
    }

    Value input2 = adaptor.getB();
    auto input2ElemType = cast<TensorType>(input2.getType()).getElementType();
    if (input1ElemType != input2ElemType) {
      return failure();
    }

    Value res;
    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());
    tosa::equalizeRanks(create.onnx, input1, input2);
    if constexpr (std::is_same_v<OnnxCompOp, ONNXEqualOp>) {
      res = create.tosa.equal(input1, input2);
    } else if constexpr (std::is_same_v<OnnxCompOp, ONNXGreaterOrEqualOp>) {
      res = create.tosa.greaterEqual(input1, input2);
    } else if constexpr (std::is_same_v<OnnxCompOp, ONNXGreaterOp>) {
      res = create.tosa.greater(input1, input2);
    } else if constexpr (std::is_same_v<OnnxCompOp, ONNXLessOrEqualOp>) {
      res = create.tosa.lessEqual(input1, input2);
    } else if constexpr (std::is_same_v<OnnxCompOp, ONNXLessOp>) {
      res = create.tosa.less(input1, input2);
    }
    copySingleResultType(op, res);
    tosa::replaceOpPreservingResultNames(rewriter, op, res);
    return success();
  }
};

class ONNXClipOpLoweringToTOSA : public OpConversionPattern<ONNXClipOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  using OpAdaptor = ONNXClipOp::Adaptor;
  LogicalResult matchAndRewrite(ONNXClipOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    auto res = adaptor.getInput();
    auto min = adaptor.getMin();
    auto max = adaptor.getMax();
    OnnxBuilder onnxBuilder(rewriter, op->getLoc());
    auto equalizeRanks = [&](Value &lhs, Value &rhs) {
      if (!isa<RankedTensorType>(lhs.getType()) ||
          !isa<RankedTensorType>(rhs.getType()))
        return failure();
      auto lhsShape = cast<RankedTensorType>(lhs.getType()).getShape();
      auto rhsShape = cast<RankedTensorType>(rhs.getType()).getShape();
      if (lhsShape.size() == rhsShape.size())
        return success();
      if (lhsShape.size() < rhsShape.size())
        std::swap(lhsShape, rhsShape);
      // Preserve the broadcast checks of TOSA's EqualizeRanks helper.
      for (size_t i = 0; i < rhsShape.size(); ++i) {
        int64_t higherDim = lhsShape[lhsShape.size() - 1 - i];
        int64_t lowerDim = rhsShape[rhsShape.size() - 1 - i];
        if (higherDim != lowerDim && !(lowerDim == 1 && higherDim > 1) &&
            !(lowerDim > 1 && higherDim == 1))
          return failure();
      }
      tosa::equalizeRanks(onnxBuilder, lhs, rhs);
      return success();
    };

    auto matchIntOrFloat = [&](Value val) -> std::tuple<bool, int64_t, float> {
      APInt valueInt(64, 0);
      APFloat valueFloat(0.0f);
      if (matchPattern(val, m_ConstantInt(&valueInt))) {
        auto intVal = valueInt.getSExtValue();
        return {true, intVal, static_cast<float>(intVal)};
      }
      if (matchPattern(val, m_ConstantFloat(&valueFloat))) {
        float floatVal = valueFloat.convertToFloat();
        return {true, static_cast<int64_t>(floatVal), floatVal};
      }
      return {false, 0, 0.0};
    };

    // Use ClampOp if min and max are splat constants.
    // Otherwise, generate ONNX Max and Min, which lower separately.
    auto [isSplatConstMin, minInt, minFloat] = matchIntOrFloat(min);
    auto [isSplatConstMax, maxInt, maxFloat] = matchIntOrFloat(max);
    if (isSplatConstMin && isSplatConstMax) {
      tosa::replaceOpWithNewOpPreservingResultNames<mlir::tosa::ClampOp>(
          rewriter, op, op.getType(), res, rewriter.getI64IntegerAttr(minInt),
          rewriter.getI64IntegerAttr(maxInt),
          rewriter.getF32FloatAttr(minFloat),
          rewriter.getF32FloatAttr(maxFloat));
    } else {
      if (!isNoneValue(min)) {
        if (equalizeRanks(res, min).failed())
          return failure();
        res = onnxBuilder.max({res, min});
      }
      if (!isNoneValue(max)) {
        if (equalizeRanks(res, max).failed())
          return failure();
        res = onnxBuilder.min({res, max});
      }
      if (res == adaptor.getInput())
        rewriter.replaceOp(op, res);
      else
        tosa::replaceOpPreservingResultNames(rewriter, op, res);
    }
    return success();
  }
};

class ONNXCastOpLoweringToTOSA : public OpConversionPattern<ONNXCastOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXCastOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());

    auto resultTy = dyn_cast_if_present<ShapedType>(
        getTypeConverter()->convertType(op.getType()));
    if (!resultTy) {
      return rewriter.notifyMatchFailure(op, "expected valid result type");
    }
    auto input = adaptor.getInput();
    auto inputTy = dyn_cast<ShapedType>(input.getType());
    if (!inputTy) {
      return rewriter.notifyMatchFailure(op, "expected valid input type");
    }
    if (isa<FloatType>(inputTy.getElementType()) &&
        resultTy.getElementType().isUnsignedInteger()) {
      return rewriter.notifyMatchFailure(
          op, "TOSA does not support cast from float to unsigned integer");
    }
    if (isa<FloatType>(inputTy.getElementType()) &&
        isa<IntegerType>(resultTy.getElementType())) {
      // ONNX.Cast has truncating behavior, and tosa.cast has rounds
      // half-to-even. We simulate truncate by floor for positive values and
      // ceil for negative ones. Conversion to boolean works the same between
      // onnx.Cast and tosa.cast.
      if (resultTy.getElementType().getIntOrFloatBitWidth() != 1) {
        auto zero = create.tosa.getSplattedConst(
            0.0f, inputTy.getElementType(), resultTy.getRank());
        Value positive = create.onnx.greaterEqual(input, zero);

        auto floor = create.tosa.unaryOp<mlir::tosa::FloorOp>(input);
        auto ceil = create.tosa.unaryOp<mlir::tosa::CeilOp>(input);
        input = create.onnx.where(input.getType(), positive, floor, ceil);
      }
    }

    tosa::replaceOpWithNewOpPreservingResultNames<mlir::tosa::CastOp>(
        rewriter, op, resultTy, input);
    return success();
  }
};

class ONNXDivOpLoweringToTOSA : public OpConversionPattern<ONNXDivOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXDivOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    Value lhs = adaptor.getA();
    Value rhs = adaptor.getB();
    auto resultType = mlir::cast<TensorType>(op.getResult().getType());
    Type resultElementType = resultType.getElementType();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());
    if (isa<IntegerType>(resultElementType)) {
      tosa::equalizeRanks(create.onnx, lhs, rhs);
      Value divOp = create.tosa.intdiv(lhs, rhs);
      copySingleResultType(op, divOp);
      tosa::replaceOpPreservingResultNames(rewriter, op, divOp);
      return success();
    }
    // For floating point types, decompose ONNXDivOp into
    // tosa::ReciprocalOp and ONNXMulOp, which lowers separately.
    Value reciprocalOp = create.tosa.unaryOp<mlir::tosa::ReciprocalOp>(rhs);
    tosa::equalizeRanks(create.onnx, lhs, reciprocalOp);
    Value mulOp = create.onnx.mul(lhs, reciprocalOp);
    copySingleResultType(op, mulOp);
    tosa::replaceOpPreservingResultNames(rewriter, op, mulOp);
    return success();
  }
};

class ONNXSqrtOpLoweringToTOSA : public OpConversionPattern<ONNXSqrtOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXSqrtOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto resultTensorType = cast<TensorType>(op.getResult().getType());
    if (failed(IsFloat::checkType(
            rewriter, resultTensorType.getElementType(), op))) {
      return failure();
    }

    Value input = adaptor.getX();
    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());
    auto inputType = cast<ShapedType>(input.getType());
    auto oneHalf = create.tosa.getSplattedConst(
        0.5, inputType.getElementType(), inputType.getRank());
    Value sqrtOp =
        create.onnx.createOpAndInferShapes<ONNXPowOp>(input, oneHalf);
    tosa::replaceOpPreservingResultNames(rewriter, op, sqrtOp);
    return success();
  }
};

class ONNXEluOpLoweringToTOSA : public OpConversionPattern<ONNXEluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXEluOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    // ELU(x) = x                     if x >= 0
    //         alpha * (exp(x) - 1.)  if x <  0

    auto resultTensorType = cast<TensorType>(op.getResult().getType());
    if (failed(IsFloat::checkType(
            rewriter, resultTensorType.getElementType(), op))) {
      return failure();
    }

    Value input = adaptor.getX();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());

    Value one = create.tosa.getSplattedConst(
        1.0, resultTensorType.getElementType(), resultTensorType.getRank());
    Value alpha =
        create.tosa.getSplattedConst(adaptor.getAlpha().convertToDouble(),
            resultTensorType.getElementType(), resultTensorType.getRank());
    Value constZero = create.tosa.getSplattedConst(
        0.0, resultTensorType.getElementType(), resultTensorType.getRank());

    Value exp = create.tosa.unaryOp<mlir::tosa::ExpOp>(input);
    copySingleResultType(op, exp);
    Value expMinusOne = create.onnx.sub(exp, one);
    Value alphaTimesExpMinusOne = create.onnx.mul(expMinusOne, alpha);
    Value greaterEqual = create.onnx.greaterEqual(input, constZero);
    auto select = create.onnx.where(
        resultTensorType, greaterEqual, input, alphaTimesExpMinusOne);
    copySingleResultType(op, select);
    tosa::replaceOpPreservingResultNames(rewriter, op, select);
    return success();
  }
};

class ONNXHardSigmoidOpLoweringToTOSA
    : public OpConversionPattern<ONNXHardSigmoidOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXHardSigmoidOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    // ONNXHardSigmoid -> TOSA:
    // - onnx.Add(input, beta/alpha)
    // - tosa.clamp(add) with min = 0, and max = 1/alpha
    // - onnx.Mul(clamp, alpha)
    Value input = adaptor.getX();

    auto resultType = cast<TensorType>(op.getResult().getType());
    auto resultElementType = resultType.getElementType();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());

    auto alpha = adaptor.getAlpha();

    auto betaOverAlpha = adaptor.getBeta();
    betaOverAlpha.divide(alpha, APFloat::rmNearestTiesToEven);

    APFloat oneOverAlpha(alpha.getSemantics(), 1);
    oneOverAlpha.divide(alpha, APFloat::rmNearestTiesToEven);

    if (!resultType.hasRank()) {
      return rewriter.notifyMatchFailure(
          op, "HardSigmoid: Static shape required to create splatted const");
    }

    Value constBetaOverAlpha =
        create.tosa.getSplattedConst(betaOverAlpha.convertToDouble(),
            resultElementType, resultType.getRank());
    Value constAlpha = create.tosa.getSplattedConst(
        alpha.convertToDouble(), resultElementType, resultType.getRank());

    auto addOp = create.onnx.add(input, constBetaOverAlpha);
    Value clampOp = tosa::CreateOpAndInfer<mlir::tosa::ClampOp>(rewriter,
        op->getLoc(), resultType, addOp, rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(oneOverAlpha.convertToDouble()),
        rewriter.getF32FloatAttr(0),
        rewriter.getF32FloatAttr(oneOverAlpha.convertToDouble()));
    auto mulOp = create.onnx.mul(clampOp, constAlpha);
    copySingleResultType(op, mulOp);
    tosa::replaceOpPreservingResultNames(rewriter, op, mulOp);
    return success();
  }
};

class ONNXPReluOpLoweringToTOSA : public OpConversionPattern<ONNXPReluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  using OpAdaptor = ONNXPReluOp::Adaptor;
  LogicalResult matchAndRewrite(ONNXPReluOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    auto outputType = cast<TensorType>(op.getResult().getType());
    if (failed(IsIntOrFloat::checkType(
            rewriter, outputType.getElementType(), op))) {
      return failure();
    }
    if (!outputType.hasRank()) {
      return rewriter.notifyMatchFailure(
          op, "ONNXPReluOp: Rank required to create splatted const");
    }

    return legalizeFloatingPointPrelu(
        op, rewriter, adaptor.getX(), adaptor.getSlope(), outputType);
  }
};

class ONNXSoftplusOpLoweringToTOSA
    : public OpConversionPattern<ONNXSoftplusOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXSoftplusOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto outputType = cast<TensorType>(op.getResult().getType());
    if (failed(IsFloat::checkType(rewriter, outputType.getElementType(), op))) {
      return failure();
    }
    if (!outputType.hasRank()) {
      return rewriter.notifyMatchFailure(
          op, "ONNXSoftplusOp: Rank required to create splatted const");
    }

    Value input = adaptor.getX();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());
    auto one = create.tosa.getSplattedConst(
        1.0, outputType.getElementType(), outputType.getRank());

    auto expOp = create.tosa.unaryOp<mlir::tosa::ExpOp>(input);
    copySingleResultType(op, expOp);
    auto expPlusOne = create.onnx.add(expOp, one);
    auto logOp = create.tosa.unaryOp<mlir::tosa::LogOp>(expPlusOne);
    tosa::replaceOpPreservingResultNames(rewriter, op, logOp);
    return success();
  }
};

class ONNXSeluOpLoweringToTOSA : public OpConversionPattern<ONNXSeluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXSeluOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto outputType = cast<TensorType>(op.getResult().getType());
    if (failed(IsFloat::checkType(rewriter, outputType.getElementType(), op))) {
      return failure();
    }

    Value input = adaptor.getX();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());
    if (!outputType.hasRank()) {
      return rewriter.notifyMatchFailure(
          op, "ONNXSeluOp: Rank required to create splatted const");
    }

    Value alpha =
        create.tosa.getSplattedConst(adaptor.getAlpha().convertToDouble(),
            outputType.getElementType(), outputType.getRank());
    Value gamma =
        create.tosa.getSplattedConst(adaptor.getGamma().convertToDouble(),
            outputType.getElementType(), outputType.getRank());
    Value constZero = create.tosa.getSplattedConst(
        0.0, outputType.getElementType(), outputType.getRank());

    Value exp = create.tosa.unaryOp<mlir::tosa::ExpOp>(input);
    Value expTimesAlpha = create.onnx.mul(exp, alpha);
    Value expTimesAlphaMinusAlpha = create.onnx.sub(expTimesAlpha, alpha);

    Value greater =
        create.onnx.createOpAndInferShapes<ONNXGreaterOp>(input, constZero);
    auto select = create.onnx.where(
        input.getType(), greater, input, expTimesAlphaMinusAlpha);
    Value valTimesGamma = create.onnx.mul(select, gamma);

    tosa::replaceOpPreservingResultNames(rewriter, op, valTimesGamma);
    return success();
  }
};

class ONNXThresholdedReluOpLoweringToTOSA
    : public OpConversionPattern<ONNXThresholdedReluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ONNXThresholdedReluOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto outputType = cast<TensorType>(op.getResult().getType());
    if (failed(IsIntOrFloat::checkType(
            rewriter, outputType.getElementType(), op))) {
      return failure();
    }
    if (!outputType.hasRank()) {
      return rewriter.notifyMatchFailure(
          op, "ONNXThresholdedReluOp: Rank required to create splatted const");
    }

    Value input = adaptor.getX();

    MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(
        rewriter, op->getLoc());
    auto alpha =
        create.tosa.getSplattedConst(adaptor.getAlpha().convertToDouble(),
            outputType.getElementType(), outputType.getRank());
    auto zero = create.tosa.getSplattedConst(
        0.0, outputType.getElementType(), outputType.getRank());

    Value greater =
        create.onnx.createOpAndInferShapes<ONNXGreaterOp>(input, alpha);
    auto select = create.onnx.where(outputType, greater, input, zero);

    tosa::replaceOpPreservingResultNames(rewriter, op, select);
    return success();
  }
};

static void populateLoweringONNXElementwiseBinaryTemplateOpToTOSAPattern(
    RewritePatternSet &patterns, TypeConverter &typeConverter,
    MLIRContext *ctx) {
  patterns.insert<ONNXBinaryElementwiseOpLoweringToTOSA<ONNXAndOp,
                      mlir::tosa::LogicalAndOp, IsBool>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXBitwiseAndOp,
          mlir::tosa::BitwiseAndOp, IsInt>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXOrOp, mlir::tosa::LogicalOrOp,
          IsBool>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXBitwiseOrOp,
          mlir::tosa::BitwiseOrOp, IsInt>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXXorOp, mlir::tosa::LogicalXorOp,
          IsBool>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXBitwiseXorOp,
          mlir::tosa::BitwiseXorOp, IsInt>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXAddOp, mlir::tosa::AddOp,
          IsIntOrFloat>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXSubOp, mlir::tosa::SubOp,
          IsIntOrFloat>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXPowOp, mlir::tosa::PowOp,
          IsFloat>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXMinOp, mlir::tosa::MinimumOp,
          IsIntOrFloat>,
      ONNXBinaryElementwiseOpLoweringToTOSA<ONNXMaxOp, mlir::tosa::MaximumOp,
          IsIntOrFloat>>(typeConverter, ctx);
}

static void populateLoweringONNXElementwiseUnaryTemplateOpToTOSAPattern(
    RewritePatternSet &patterns, TypeConverter &typeConverter,
    MLIRContext *ctx) {
  patterns.insert<ONNXElementwiseUnaryOpLoweringToTOSA<ONNXNegOp,
                      mlir::tosa::NegateOp, IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXCeilOp, mlir::tosa::CeilOp,
          IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXFloorOp, mlir::tosa::FloorOp,
          IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXExpOp, mlir::tosa::ExpOp,
          IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXLogOp, mlir::tosa::LogOp,
          IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXReciprocalOp,
          mlir::tosa::ReciprocalOp, IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXTanhOp, mlir::tosa::TanhOp,
          IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXSigmoidOp, mlir::tosa::SigmoidOp,
          IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXBitwiseNotOp,
          mlir::tosa::BitwiseNotOp, IsInt, IsInt>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXNotOp, mlir::tosa::LogicalNotOp,
          IsBool, IsBool>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXAbsOp, mlir::tosa::AbsOp,
          IsIntOrFloat, IsIntOrFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXErfOp, mlir::tosa::ErfOp,
          IsFloat, IsFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXSinOp, mlir::tosa::SinOp,
          IsFloat, IsFloat>,
      ONNXElementwiseUnaryOpLoweringToTOSA<ONNXCosOp, mlir::tosa::CosOp,
          IsFloat, IsFloat>>(typeConverter, ctx);
}

void populateLoweringONNXElementwiseOpToTOSAPattern(
    ConversionTarget & /*target*/, RewritePatternSet &patterns,
    TypeConverter &typeConverter, MLIRContext *ctx) {
  patterns.insert<ONNXReluOpLoweringToTOSA, ONNXLeakyReluOpLoweringToTOSA,
      ONNXMulOpLoweringToTosa, ONNXCastOpLoweringToTOSA,
      ONNXRoundOpLoweringToTOSA, ONNXClipOpLoweringToTOSA,
      ONNXDivOpLoweringToTOSA, ONNXHardSigmoidOpLoweringToTOSA,
      ONNXSqrtOpLoweringToTOSA, ONNXEluOpLoweringToTOSA,
      ONNXPReluOpLoweringToTOSA, ONNXThresholdedReluOpLoweringToTOSA,
      ONNXSoftplusOpLoweringToTOSA, ONNXSeluOpLoweringToTOSA,
      ONNXComparisonOpLoweringToTOSA<ONNXEqualOp>,
      ONNXComparisonOpLoweringToTOSA<ONNXGreaterOrEqualOp>,
      ONNXComparisonOpLoweringToTOSA<ONNXGreaterOp>,
      ONNXComparisonOpLoweringToTOSA<ONNXLessOrEqualOp>,
      ONNXComparisonOpLoweringToTOSA<ONNXLessOp>>(typeConverter, ctx);

  populateLoweringONNXElementwiseBinaryTemplateOpToTOSAPattern(
      patterns, typeConverter, ctx);
  populateLoweringONNXElementwiseUnaryTemplateOpToTOSAPattern(
      patterns, typeConverter, ctx);
}

} // namespace onnx_mlir
