/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===----------- ONNXRecompose.cpp - ONNX High Level Rewriting ------------===//
//
// Copyright 2023 The IBM Research Authors.
// Copyright 2025-2026 Advanced Micro Devices, Inc. or its affiliates
//
// =============================================================================
//
// This file implements a set of rewriters to Recompose an ONNX operation into
// composition of other ONNX operations.
//
// This pass is applied before any other pass so that there is no need to
// implement shape inference for the Recomposed operation. Hence, it is expected
// that there is no knowledge about tensor shape at this point.
//
// TODO: This file is quite busy as the number of decomposing op is increasing.
// It is better to move decomposition of each operation into a separate file.
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <cmath>
#include <numeric>
#include <optional>

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"

#include "src/Builder/InitializerSource.hpp"
#include "src/Dialect/ONNX/DialectBuilder.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"
#include "src/Dialect/ONNX/Transforms/DeferredFoldable.hpp"
#include "src/Dialect/ONNX/Transforms/Recompose.hpp"
#include "src/Pass/Passes.hpp"
#include "src/Support/TypeUtilities.hpp"

#define DEBUG_TYPE "recompose"

using namespace mlir;

namespace onnx_mlir {
// splits a tensor along a static axis into multiple outputs based on specified
// channel sizes using the ONNX Split operation
ValueRange emitSplitByChannels(PatternRewriter &rewriter, Location loc,
    Value input, ArrayRef<int64_t> splitSizes, int64_t axis) {

  onnx_mlir::MultiDialectBuilder<onnx_mlir::OnnxBuilder> create(rewriter, loc);
  ShapedType inputType = mlir::cast<ShapedType>(input.getType());
  Type elementType = inputType.getElementType();
  ArrayRef<int64_t> inputShape = inputType.getShape();

  // Ensure the axis is within bounds and is a static dimension
  assert(axis < static_cast<int64_t>(inputShape.size()) && axis >= 0 &&
         "Axis out of bounds for input shape.");

  assert(!inputType.isDynamicDim(axis) &&
         "Channel dimension for input tensor must be static.");
  // Validate split sizes
  int64_t totalChannels = inputShape[axis];
  int64_t sumSplitSizes =
      std::accumulate(splitSizes.begin(), splitSizes.end(), 0);

  assert(totalChannels == sumSplitSizes &&
         "Split sizes must sum up to the total number of elements along the "
         "axis.");

  // Create Split Constant
  Value splitConstant = create.onnx.constantInt64(splitSizes);

  // Create output types for each split part
  SmallVector<Type, 4> resultTypes;
  for (int64_t size : splitSizes) {
    SmallVector<int64_t> splitShape(inputShape.begin(), inputShape.end());
    splitShape[axis] = size;
    resultTypes.push_back(RankedTensorType::get(splitShape, elementType));
  }
  // Perform Split Operation
  ValueRange results =
      create.onnx.split(ArrayRef(resultTypes), input, splitConstant, axis);

  return results;
}

} // namespace onnx_mlir

namespace onnx_mlir {
#define GEN_PASS_DEF_RECOMPOSEONNXTOONNXPASS
#include "src/Dialect/ONNX/Transforms/Passes.h.inc"
} // namespace onnx_mlir

namespace {
/// Include the patterns defined in the Declarative Rewrite framework.
// #include "src/Dialect/ONNX/Transforms/ONNXRecompose.inc"

// There could be scenarios that the pattern can be matched as layernorm but the
// axis is not suitable. However, there is a possibility to make the axis
// suitable by transposing the original input tensor and axis. In the following
// example, since the second dimension is being reduced, it's not a layernorm
// but if that dimension is transposed to the last dimension and and change the
// axis of layernorm to 3 and transpose the result back, the transform IR is
// semantically and mathematically correct and legal.
//
// Before:
// %9 = "onnx.ReduceMeanV13"(%8) {axes = [1]} : (<1x4x128xf32>) -> <1x1x128xf32>
// %10 = "onnx.Sub"(%8, %9) (<1x4x128xf32>, <1x1x128xf32>) -> <1x4x128xf32>
// %11 = "onnx.Mul"(%10, %10) (<1x4x128xf32>, <1x4x128xf32>) -> <1x4x128xf32>
// %12 = "onnx.ReduceMeanV13"(%11) {axes = [1]} : (<1x4x128xf32>) ->
// <1x1x128xf32> %13 = "onnx.Add"(%12, %4) : (<1x1x128xf32>, <f32>) ->
// <1x1x128xf32> %14 = "onnx.Sqrt"(%13): (<1x1x128xf32>) -> <1x1x128xf32> %15 =
// "onnx.Div"(%10, %14) : (<1x4x128xf32>, <1x1x128xf32>) -> <1x4x128xf32> %16 =
// "onnx.Mul"(%15, %5) : (<1x4x128xf32>, <4x1x1xf32>) -> <1x4x128xf32>
//
// After:
// %9 = "onnx.Transpose"(%6)
//      {perm = [0, 2, 3, 1]} : (<1x4x128x128xf32>) -> <1x128x128x4xf32>
// %Y = "onnx.LayerNormalization"(%9, %8, %1)
//      {axis = 3 : si64} : (<1x128x128x4xf32>, <1x1x1x4xf32>, none) ->
//      (<1x128x128x4xf32>)
// %10 = "onnx.Transpose"(%Y)
//      {perm = [0, 3, 1, 2]} : (<1x128x128x4xf32>) -> <1x4x128x128xf32>

static bool matchQuantAwareScalarConstant(Value v, double &out);

template <typename DivOperator, bool RecomposeLayernormByTranspose = false>
struct RecomposeLayerNormFromDivPattern : public OpRewritePattern<DivOperator> {
  using OpRewritePattern<DivOperator>::OpRewritePattern;

  FailureOr<mlir::Value> createScaleConstOp(const Type &xType,
      const onnx_mlir::MultiDialectBuilder<onnx_mlir::OnnxBuilder> &builder)
      const {
    mlir::Value scale;
    if (!isa<ShapedType>(xType))
      return failure();

    const auto shapedXType = mlir::cast<ShapedType>(xType);
    const auto xShape = shapedXType.getShape();
    const int64_t xInnerMostDim = xShape[xShape.size() - 1];

    // Inner most dim is required
    if (xInnerMostDim <= 0)
      return failure();

    const Type elementType = shapedXType.getElementType();
    const auto scaleType =
        mlir::RankedTensorType::get({xInnerMostDim}, elementType);

    if (!isa<BFloat16Type, Float64Type, Float32Type, Float16Type>(elementType))
      return failure();

    const auto oneAttr = builder.getBuilder().getFloatAttr(elementType, 1.0);
    const auto attr = mlir::DenseElementsAttr::get(scaleType, oneAttr);

    scale = builder.onnx.constant(attr);
    return success(scale);
  }

  LogicalResult matchAndRewrite(
      DivOperator mulOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;
    // Match
    Value x;
    FloatAttr epsilon;
    int64_t axis;
    bool isRMSLayerNorm;
    SmallVector<Location> layerNormLocations;

    // This will be filled up with the permutation that helps us by transposing
    // the original tensor and adapting the axis, we make unsuitable axis for
    // layer suitable.
    SmallVector<int64_t> permutation;
    if (!matchLayerNormPattern(mulOp, x, axis, epsilon, layerNormLocations,
            isRMSLayerNorm, permutation))
      return failure();

    // Replace
    MultiDialectBuilder<OnnxBuilder> create(
        rewriter, rewriter.getFusedLoc(layerNormLocations));
    Value res;

    if constexpr (RecomposeLayernormByTranspose) {
      // if the permutation is empty, nothing is needed to be permuted.
      // Otherwise, both input and scale must be transposed.
      if (!permutation.empty()) {
        x = create.onnx.transposeInt64(x, permutation);
      }
    }

    // set scale to unity if there is no scale value present in the pattern
    // This is required because RMSLayerNorm and LayerNorm mandates passing a
    // scale value

    // NOTE: The scale is being passed as a tensor instead of a scalar
    // because the pass that generates RMSNormAdf templated graph requires
    // the scale to be a tensor of dimension same as the inner most
    // dimension of input tensor
    auto scale = this->createScaleConstOp(x.getType(), create);
    if (failed(scale))
      return failure();

    if (isRMSLayerNorm) {
      res = create.onnx.rmsNorm(x.getType(), x, scale.value(), axis, epsilon);
    } else {
      res = create.onnx.layerNorm(
          x.getType(), x, scale.value(), create.onnx.none(), axis, epsilon);
    }

    if constexpr (RecomposeLayernormByTranspose) {
      // Transpose back the result if the input and scale got transposed.
      if (!permutation.empty()) {
        res = create.onnx.transposeInt64(
            res, invertPermutationVector(permutation));
      }
    }

    copySingleResultType(mulOp, res);
    rewriter.replaceOp(mulOp, res);
    return success();
  }

  struct MatchDivArgs {
    Operation **isdRecipOp;
    Operation **nDivOp;
    Operation **nMulOp;
    Operation **powOp;
    Operation **sdSqrtOp;
    Operation **veAddOp;
    Value &d;
    Value &invStdDev;
    Value &stdDev;
    Value &varEps;
  };
  /*
  * Implement the variations around the div (see matchLayerNormPattern):
    Since this is the last operation in the layernorm block (we match the scale
  later and fuse it), we use templates to match all different variants.
  */
  template <typename InnerDivOp>
  static bool matchLastOperator([[maybe_unused]] InnerDivOp layernormOp,
      [[maybe_unused]] MatchDivArgs &&m) {
    return reportFailure("RMS missing norm, div, reciprocal or pow op");
  }
  static bool matchLastOperator(ONNXDivOp divOp, MatchDivArgs &&m) {
    // Matched norm = d / stdDev.
    // %norm = "onnx.Div"(%d, %stdDev)
    // %normScaled = "onnx.Mul"(%norm, %scale)

    // Now search for the sqrt.
    // %stdDev = "onnx.Sqrt"(%varEps)
    // %norm = "onnx.Div"(%d, %stdDev)
    *m.nDivOp = divOp;
    if (!onnx_mlir::operandOfOpDefinedBy<ONNXSqrtOp>(
            *m.sdSqrtOp, divOp, m.d, m.stdDev, 1))
      return reportFailure("RMS missing std dev (via div), sqrt op");
    return true;
  }
  static bool matchLastOperator(ONNXMulOp mulOp, MatchDivArgs &&m) {
    using namespace onnx_mlir;
    // Matched norm = d * (invStdDev).
    // %Norm = "onnx.Mul"(%d, %InvStdDev)
    // %NormScaled = "onnx.Mul"(%Norm, %scale)
    *m.nMulOp = mulOp;

    if (operandOfOpDefinedBy<ONNXReciprocalOp>(
            *m.isdRecipOp, *m.nMulOp, m.invStdDev, m.d, 0) ||
        operandOfOpDefinedBy<ONNXReciprocalOp>(
            *m.isdRecipOp, *m.nMulOp, m.d, m.invStdDev, 1)) {
      // Now matched the reciprocal.
      // %InvStdDev = "onnx.Reciprocal"(%StdDev)
      // %Norm = "onnx.Mul"(%d, %InvStdDev)

      // Now search for the sqrt.
      // %StdDev = "onnx.Sqrt"(%varEps)
      // %InvStdDev = "onnx.Reciprocal"(%StdDev)
      if (!operandOfOpDefinedBy<ONNXSqrtOp>(
              *m.sdSqrtOp, *m.isdRecipOp, m.stdDev)) {
        return reportFailure("RMS missing std dev (via reciprocal), sqrt op");
      }
    } else if (operandOfOpDefinedBy<ONNXDivOp>(
                   *m.isdRecipOp, *m.nMulOp, m.invStdDev, m.d, 0) ||
               operandOfOpDefinedBy<ONNXDivOp>(
                   *m.isdRecipOp, *m.nMulOp, m.d, m.invStdDev, 1)) {
      // Now matched the div(1/stddev).
      // %InvStdDev = "onnx.Div"(%one, %StdDev)
      // %Norm = "onnx.Mul"(%d, %InvStdDev)

      // Now search for the sqrt.
      // %StdDev = "onnx.Sqrt"(%varEps)
      // %InvStdDev = "onnx.Reciprocal"(%StdDev)
      Value one;
      if (operandOfOpDefinedBy<ONNXSqrtOp>(
              *m.sdSqrtOp, *m.isdRecipOp, one, m.stdDev, 1)) {
        // Has a match, check that the value one is a scalar/tensor of size
        // one with value 1.
        Location loc = mulOp.getLoc();
        IndexExprScope scope(nullptr, loc);
        IndexExprBuilderForAnalysis createIE(loc);
        // we can be on a false path here and the div input is not a 1 tensor
        // but D this should be matched by matchLastOperator<ONNXDivOp> however
        if (one.getDefiningOp<ONNXSubOp>()) {
          return reportFailure("false path for matching");
        }
        if (createIE.hasShapeAndRank(one) &&
            createIE.getShapedTypeRank(one) < 2 &&
            createIE.getArraySize(one, /*static only*/ true) == 1) {
          IndexExpr floatVal = createIE.getFloatAsNonAffine(one);
          if (!floatVal.isLiteral() || (floatVal.getFloatLiteral() != 1.0))
            return reportFailure(
                "RMS missing std dev (via 1/x), not div of 1.0");
        } else {
          return reportFailure("missing std dev (via 1/x), not div of scalar");
        }
      } else {
        return reportFailure("RMS missing std dev (via 1/x), sqrt op");
      }
    } else if (operandOfOpDefinedBy<ONNXPowOp>(
                   *m.powOp, mulOp, m.invStdDev, m.d, 0) ||
               operandOfOpDefinedBy<ONNXPowOp>(
                   *m.powOp, mulOp, m.d, m.invStdDev, 1)) {
      // The following pattern is now matched
      // %invStdDev = "onnx.Pow"(%varEps, %negHalf)
      // %norm = "onnx.Mul"(%d, %invStdDev)

      // Now verify the value of exponent for pow op
      mlir::Value negHalf;
      if (operandOfOpDefinedBy<ONNXAddOp>(
              *m.veAddOp, *m.powOp, m.varEps, negHalf, 0)) {
        // Verify if the exponent is floating point scalar with value -0.5
        Location loc = (*m.powOp)->getLoc();
        IndexExprScope scope(nullptr, loc);
        IndexExprBuilderForAnalysis createIE(loc);
        if (createIE.hasShapeAndRank(negHalf) &&
            createIE.getArraySize(negHalf, /*static only*/ true) == 1) {
          IndexExpr floatVal = createIE.getFloatAsNonAffine(negHalf);
          if (!floatVal.isLiteral() || (floatVal.getFloatLiteral() != -0.5)) {
            return reportFailure("RMS missing std dev (via pow(var + eps, "
                                 "-0.5)), exp is not -0.5");
          }
        } else {
          return reportFailure(
              "missing std dev (via pow(var + eps, -0.5)), not exp of scalar");
        }
      } else {
        return reportFailure("RMS missing std dev (via pow(var + eps, -0.5)), "
                             "input to pow is not an Add");
      }
    } else {
      return reportFailure("RMS missing inv std dev, reciprocal op");
    }
    return true;
  }
  static bool matchLastOperator(ONNXPowOp powInputOp, MatchDivArgs &&m) {
    using namespace onnx_mlir;
    // The following pattern is now matched
    // %invStdDev = "onnx.Pow"(%varEps, %negHalf)
    // %norm = "onnx.Mul"(%d, %invStdDev)
    *m.powOp = powInputOp;

    // Now verify the value of exponent for pow op
    mlir::Value negHalf;
    if (operandOfOpDefinedBy<ONNXAddOp>(
            *m.veAddOp, *m.powOp, m.varEps, negHalf, 0)) {
      // Verify if the exponent is floating point scalar with value -0.5
      Location loc = (*m.powOp)->getLoc();
      IndexExprScope scope(nullptr, loc);
      IndexExprBuilderForAnalysis createIE(loc);
      if (createIE.hasShapeAndRank(negHalf) &&
          createIE.getArraySize(negHalf, /*static only*/ true) == 1) {
        IndexExpr floatVal = createIE.getFloatAsNonAffine(negHalf);
        if (!floatVal.isLiteral() || (floatVal.getFloatLiteral() != -0.5)) {
          return reportFailure("RMS missing std dev (via pow(var + eps, "
                               "-0.5)), exp is not -0.5");
        }
      } else {
        return reportFailure(
            "missing std dev (via pow(var + eps, -0.5)), not exp of scalar");
      }
    } else {
      return reportFailure("RMS missing std dev (via pow(var + eps, -0.5)), "
                           "input to pow is not an Add");
    }
    return true;
  }

  /*
   * Primary LayerNormalization pattern being matched:

     mean = reduceMean(X)
     D = X - mean
     var = reduceMean(D*D)
     stdDev = sqrt(var + eps)
     normalized = D / stdDev

     y = mul(scale, normalized) (not matched anymore but fused later)


  * Second pattern associated with RMSNormalization:

    var = reduceMean(X * X)
    stdDev = sqrt(var + eps)
    normalized = X / stdDev

    Y = mul(scale, normalized) (not matched anymore but fused later)

  * Third pattern associated with RMSNormalization

    var = reduceMean(X * X)
    invStdDev = pow(var + eps, -0.5)
    Y = mul(X, invStdDev)

  As it can be seen here, the second RMS LN pattern matches the traditional
  LN for the bottom 3 statements. In RMS LN, X is the raw input, whereas in the
  traditional LN, the input to the lower 3 statements are D = X - mean(X).

  * Variations around the div (for both patterns):

     D / stdDev
     D * (1 / stdDev)
     D * recip(stdDev)

  * About third pattern: In the third pattern, sqrt and div/recip ops are
  replaced by a single Pow op with exponent as -0.5. Everything other than the
  last two lines follows a logic common to primary and secondary pattern.
  */
  static bool matchLayerNormPattern(DivOperator LayerNormOp, Value &x,
      int64_t &axis, FloatAttr &epsilonAttr,
      SmallVectorImpl<Location> &layerNormLocations, bool &isRMSLayerNorm,
      SmallVectorImpl<int64_t> &perm) {
    using namespace onnx_mlir;
    Location loc = LayerNormOp.getLoc();
    isRMSLayerNorm = false;

    // 1: Start first to detect if we have the common layer norm pattern.
    // Values that will be gathered and only kept locally.
    Value invStdDev, stdDev, varEps, var, epsilon, dd, d, mean, x1;
    // Replicate of values, check that they are identical to originals.
    Value d1, d2;
    // Operations that will be gathered and kept locally.
    Operation *ddMulOp = nullptr;
    Operation *nDivOp = nullptr;
    Operation *nMulOp = nullptr;
    Operation *isdRecipOp = nullptr;
    Operation *sdSqrtOp = nullptr;
    Operation *veAddOp = nullptr;
    Operation *vReduceOp = nullptr;
    Operation *mReduceOp = nullptr;
    Operation *dSubOp = nullptr;
    Operation *powOp = nullptr;

    if (!matchLastOperator(LayerNormOp, MatchDivArgs{.isdRecipOp = &isdRecipOp,
                                            .nDivOp = &nDivOp,
                                            .nMulOp = &nMulOp,
                                            .powOp = &powOp,
                                            .sdSqrtOp = &sdSqrtOp,
                                            .veAddOp = &veAddOp,
                                            .d = d,
                                            .invStdDev = invStdDev,
                                            .stdDev = stdDev,
                                            .varEps = varEps})) {
      return reportFailure("First operator could not be matched");
    }

    // extract veAddOp and varEps if sqrt pattern is present instead of pow.
    // In case of pow these values have already been extracted above
    if (!powOp) {
      // %varEps = "onnx.Add"(%var, %eps)
      // %stdDev = "onnx.Sqrt"(%varEps)
      if (!sdSqrtOp)
        return reportFailure("Sqrt not defined, wrong path.");
      if (!operandOfOpDefinedBy<ONNXAddOp>(veAddOp, sdSqrtOp, varEps))
        return reportFailure("RMS missing var + eps, add op");
    }
    // %var = "onnx.ReduceMean(V13)"(%dd)
    // %varEps = "onnx.Add"(%var, %eps)
    if ((!operandOfOpDefinedBy<ONNXReduceMeanV13Op>(
             vReduceOp, veAddOp, var, epsilon, 0) &&
            !operandOfOpDefinedBy<ONNXReduceMeanV13Op>(
                vReduceOp, veAddOp, epsilon, var, 1)) &&
        (!operandOfOpDefinedBy<ONNXReduceMeanOp>(
             vReduceOp, veAddOp, var, epsilon, 0) &&
            !operandOfOpDefinedBy<ONNXReduceMeanOp>(
                vReduceOp, veAddOp, epsilon, var, 1)))
      return reportFailure("RMS missing var, reduce mean op");
    // %dd = "onnx.Mul"(%d, %d)
    // %var = "onnx.ReduceMean(V13)"(%dd)
    if (!operandOfOpDefinedBy<ONNXMulOp>(ddMulOp, vReduceOp, dd))
      return reportFailure("RMS missing DD, mul op");

    // 2: Now we have the common pattern, make additional checks
    // Make sure that all of the d's matches.
    d1 = ddMulOp->getOperand(0);
    d2 = ddMulOp->getOperand(1);
    if (d != d1 || d != d2)
      return reportFailure("Various versions of d do not match");
    // Check one usages of the key computations.
    if (!ddMulOp->hasOneUse())
      return reportFailure("RMS dd/mul has too many uses");
    if (!vReduceOp->hasOneUse())
      return reportFailure("RMS var reduce has too many uses");
    if (!veAddOp->hasOneUse())
      return reportFailure("RMS var eps add has too many uses");
    if (sdSqrtOp && !sdSqrtOp->hasOneUse())
      return reportFailure("RMS std dev sqrt has too many uses");
    // Gate the next 3 ops by being nonnull, as there are multiple paths.
    if (isdRecipOp && !isdRecipOp->hasOneUse())
      return reportFailure("RMS norm recip has too many uses");
    // Now check values epsilon.
    if (!isScalarTensor(epsilon))
      return reportFailure("RMS epsilon is expected to be scalar");
    // For small integer constants and f32 scales the helper's double product
    // is exact; the f32 attribute supplies the source DQ's final rounding.
    if (auto dq = epsilon.getDefiningOp<ONNXDequantizeLinearOp>()) {
      auto integerType = dyn_cast<IntegerType>(
          cast<ShapedType>(dq.getX().getType()).getElementType());
      if (!cast<ShapedType>(epsilon.getType()).getElementType().isF32() ||
          !integerType || integerType.getWidth() > 16)
        return reportFailure(
            "RMS quantized epsilon needs small integer to f32");
    }
    double epsilonValue;
    if (!matchQuantAwareScalarConstant(epsilon, epsilonValue))
      return reportFailure("RMS epsilon needs to be a constant");
    epsilonAttr =
        FloatAttr::get(Float32Type::get(epsilon.getContext()), epsilonValue);
    // Check axes.
    if (!hasShapeAndRank(dd))
      return reportFailure("RMS need rank and shape for input dd");
    int64_t ddRank = mlir::cast<ShapedType>(dd.getType()).getRank();
    int64_t varAxis;
    if constexpr (!RecomposeLayernormByTranspose) {
      if (!suitableAxis(vReduceOp, ddRank, varAxis))
        return reportFailure("RMS unsuitable var reduce axes");
    } else {
      if (failed(isAxisSuitableWithTranspose(vReduceOp, ddRank, varAxis)))
        return reportFailure("RMS unsuitable var reduce axes that cannot be "
                             "handled even with transposition");
    }

    // 3: All the conditions are now correct for having an RMS pattern.
    // Now check if we can extend the pattern to a full LM pattern.

    bool hasFullPattern = true;
    // %d = "onnx.Sub"(%X, %mean)
    // %dd = "onnx.Mul"(%d, %d)
    if (!operandOfOpDefinedBy<ONNXSubOp>(dSubOp, ddMulOp, d1, d2, 0))
      hasFullPattern = reportFailure("LN missing D, sub op");
    if (hasFullPattern &&
        !operandOfOpDefinedBy<ONNXSubOp>(dSubOp, ddMulOp, d1, d2, 1))
      hasFullPattern = reportFailure("LN missing D, sub op");
    // %mean = "onnx.ReduceMean(V13)"(%x)
    // %d = "onnx.Sub"(%X, %mean)
    if (hasFullPattern && (!operandOfOpDefinedBy<ONNXReduceMeanV13Op>(
                               mReduceOp, dSubOp, x1, mean, 1) &&
                              !operandOfOpDefinedBy<ONNXReduceMeanOp>(
                                  mReduceOp, dSubOp, x1, mean, 1)))
      hasFullPattern = reportFailure("LN missing mean, reduce mean op");

    // 4: We have the ops for a traditional LM pattern, now check a few more
    // things.

    // d = sub has 3 uses from 2 distinct ops, ignore test for now.

    if (hasFullPattern) {
      // Verify that the mReduceOp uses x as well.
      Value x2 = [](Operation *op) {
        if (auto rmOp = mlir::dyn_cast<ONNXReduceMeanOp>(op)) {
          return rmOp.getData();
        }
        if (auto rmV13Op = mlir::dyn_cast<ONNXReduceMeanV13Op>(op)) {
          return rmV13Op.getData();
        }
        llvm_unreachable("Expected ONNXReduceMeanOp or ONNXReduceMeanV13Op");
      }(mReduceOp);
      if (x1 != x2)
        hasFullPattern = reportFailure(
            "LN input x to mean/ReduceMean and sub are different");
    }
    // A live shared mean favors RMSNorm of the existing centered input.
    if (hasFullPattern && !mReduceOp->hasOneUse())
      hasFullPattern = reportFailure("LN mean reduce has other users");
    if (hasFullPattern) {
      if (!hasShapeAndRank(x1))
        return reportFailure("LN need rank and shape for input x");
      int64_t x1Rank = mlir::cast<ShapedType>(x1.getType()).getRank();
      int64_t meanAxis;
      if constexpr (!RecomposeLayernormByTranspose) {
        if (!suitableAxis(mReduceOp, x1Rank, meanAxis))
          hasFullPattern = reportFailure("LN unsuitable mean reduce axes");
        else if (meanAxis != varAxis)
          hasFullPattern =
              reportFailure("LN mean and var axes must be the same");
      } else {
        auto permutation =
            isAxisSuitableWithTranspose(mReduceOp, x1Rank, meanAxis);
        if (failed(permutation))
          hasFullPattern =
              reportFailure("LN unsuitable mean reduce axes that cannot be "
                            "handled even with transposition");
        else if (meanAxis != varAxis)
          hasFullPattern =
              reportFailure("LN mean and var axes must be the same");
        perm = permutation.value();
      }
    }

    // We have now success, either with the shorter RMS LN pattern or the
    // full/traditional LN pattern. Set the last params and report success.
    axis = varAxis;
    if (hasFullPattern) {
      isRMSLayerNorm = false;
      x = x1;

    } else {
      isRMSLayerNorm = true;
      x = d;
    }

    static const std::string layerNormKind =
        isRMSLayerNorm ? "RMSLayerNorm" : "LayerNorm";
    if (perm.empty()) {
      LLVM_DEBUG(llvm::dbgs() << llvm::formatv(
                     "{0} from mult, axis {1}", layerNormKind, axis));
    } else {
      std::string msg;
      llvm::raw_string_ostream rso(msg);
      llvm::interleaveComma(perm, rso);
      LLVM_DEBUG(llvm::dbgs()
                 << llvm::formatv("{0} from mult with transpose {1} of the "
                                  "original input and new axis {2} \n",
                        layerNormKind, msg, axis));
    }

    // Collect the locations of the recomposed ops
    if (mReduceOp)
      layerNormLocations.push_back(mReduceOp->getLoc());
    if (dSubOp)
      layerNormLocations.push_back(dSubOp->getLoc());
    layerNormLocations.push_back(ddMulOp->getLoc());
    layerNormLocations.push_back(vReduceOp->getLoc());
    layerNormLocations.push_back(veAddOp->getLoc());
    if (sdSqrtOp)
      layerNormLocations.push_back(sdSqrtOp->getLoc());
    else
      layerNormLocations.push_back(powOp->getLoc());
    if (isdRecipOp)
      layerNormLocations.push_back(isdRecipOp->getLoc());
    if (nMulOp)
      layerNormLocations.push_back(nMulOp->getLoc());
    if (nDivOp)
      layerNormLocations.push_back(nDivOp->getLoc());
    layerNormLocations.push_back(loc);

    return true;
  }

private:
  // Return the reduced dimensions as bit vector.
  static bool getReducedAxis(Operation *op, int64_t xRank, int64_t &axis,
      llvm::SmallBitVector &reducedAxis) {
    SmallVector<int64_t> axes; // The axes attribute/operand of the ReduceMeanOp
    reducedAxis.resize(xRank, false);
    if (auto reduceOpV13 = mlir::dyn_cast<ONNXReduceMeanV13Op>(op)) {
      if (reduceOpV13.getKeepdims() != 1)
        return reportFailure("need keepdims = 1");
      ArrayAttr axesAttr = reduceOpV13.getAxesAttr();
      for (size_t i = 0; i < axesAttr.size(); ++i) {
        axes.emplace_back(onnx_mlir::ArrayAttrIntVal(axesAttr, i));
      }
    } else if (auto reduceOp = mlir::dyn_cast<ONNXReduceMeanOp>(op)) {
      if (reduceOp.getKeepdims() != 1)
        return reportFailure("need keepdims = 1");
      Value axesValue = reduceOp.getAxes();
      if (isa<NoneType>(axesValue.getType())) {
        if (reduceOp.getNoopWithEmptyAxes()) {
          // No reduction
          return reportFailure("needs a reduction on at least one dimension");
        } else {
          // Reduction on all dimensions
          axis = 0;
          reducedAxis.set(0, xRank);
          return true;
        }
      }
      if (!onnx_mlir::getI64ValuesFromONNXConstantOp(axesValue, axes)) {
        return reportFailure("only static axes are supported");
      }
    } else {
      llvm_unreachable("ReduceMean is the only supported op");
    }

    // Record axes value in bit vector.
    for (int64_t axe : axes) {
      int64_t a = onnx_mlir::getAxisInRange(axe, xRank);
      reducedAxis[a] = true;
    }
    return true;
  }

  // Check if the axis is suitable for Layernorm.
  static bool suitableAxis(Operation *op, int64_t xRank, int64_t &axis) {
    llvm::SmallBitVector reducedAxis;
    if (!getReducedAxis(op, xRank, axis, reducedAxis))
      return false;

    // Check that we have a "false"* "true"+ pattern.
    bool foundFirstAxis = false;
    for (int64_t i = 0; i < xRank; ++i) {
      if (!foundFirstAxis) {
        if (reducedAxis[i]) {
          foundFirstAxis = true;
          axis = i;
        }
      } else if (!reducedAxis[i]) {
        // Once we found an axis, we must reduce all subsequent dimensions.
        return false;
      }
    }
    // Ensure we had at least one reduction.
    return foundFirstAxis;
  }

  // Checks if the axes with transpose op could be suitable for Layernorm.
  // normalized_axes is [axis, ..., rank of X - 1] in layernorm but the
  // reduce_mean ops in the decomposition have axes = [1,3] in the 4d tensor,
  // that's not suitable for layernorm. However, we transpose the dimensions 1
  // and 3 to the innermost dimension with perm = [0,2,1,3], this can be
  // represented as Layernorm with axis = 2.
  static FailureOr<SmallVector<int64_t>> isAxisSuitableWithTranspose(
      Operation *op, int64_t xRank, int64_t &axis) {
    llvm::SmallBitVector reducedAxis;
    if (!getReducedAxis(op, xRank, axis, reducedAxis))
      return failure();

    SmallVector<int64_t> reducedIdx;
    SmallVector<int64_t> nonReducedIdx;
    for (int64_t i = 0; i < xRank; ++i) {
      auto &array = reducedAxis[i] ? reducedIdx : nonReducedIdx;
      array.push_back(i);
    }

    SmallVector<int64_t> perm;
    perm.append(nonReducedIdx);
    perm.append(reducedIdx);
    axis = nonReducedIdx.size();

    return perm;
  }

  static bool reportFailure(std::string msg) {
    // Can disable line below if not needed.
    LLVM_DEBUG(llvm::dbgs() << "LayerNorm failure:" << msg << "\n");
    return false;
  }
};

// Recompose HardSigmoid from two structurally distinct but equivalent forms,
// where the scale (alpha) is applied either by a Mul or by a Div:
//   * clip(mul(x, a) + b, 0, 1)   -> HardSigmoid(x, alpha=a,   beta=b)
//   * clip(div(x + b, c), 0, 1)   -> HardSigmoid(x, alpha=1/c, beta=b/c)
// The Div form is what the scaled-range HardSigmoid div(clip(x + b, 0, c), c)
// collapses to once DivClipConstDistributive distributes the outer division
// into the clip (and DivConstProp folds the resulting bounds to [0, 1]).
//
// Assumes the Add/Mul constant is on operand 1 (mul(x, a), add(x, b));
// ConstProp's Add/MulConstCommutative1 normalize this before the pass runs.
// Scalar (single-element) constant match, shared by all HardSigmoid
// recompose patterns below.
static bool matchScalarConstant(Value v, double &out) {
  using namespace onnx_mlir;
  if (!isDenseONNXConstant(v))
    return false;
  ElementsAttr attr = getElementAttributeFromONNXValue(v);
  if (!attr || attr.getNumElements() != 1)
    return false;
  out = getScalarValue<double>(attr, attr.getElementType());
  return true;
}

// Scalar constant match that additionally sees through
// `DequantizeLinear(int_const, scale_const, zp_const)`, i.e. the shape a
// scalar coefficient (Add's beta, Mul's/Min's alpha or bound, ...) takes in
// a fully-quantized graph where every value -- including per-op scalar
// constants -- is itself int8-quantized rather than stored as a plain
// float. `matchScalarConstant` alone would never succeed on such a graph.
static bool matchQuantAwareScalarConstant(Value v, double &out) {
  if (matchScalarConstant(v, out))
    return true;
  auto dq = v.getDefiningOp<ONNXDequantizeLinearOp>();
  if (!dq)
    return false;
  double raw, scale;
  if (!matchScalarConstant(dq.getX(), raw) ||
      !matchScalarConstant(dq.getXScale(), scale))
    return false;
  double zeroPoint = 0.0;
  Value zp = dq.getXZeroPoint();
  if (!onnx_mlir::isNoneValue(zp) && !matchScalarConstant(zp, zeroPoint))
    return false;
  out = (raw - zeroPoint) * scale;
  return true;
}

// Scale/zero-point/representable-max of a QuantizeLinear op, used by the
// bare-Relu HardSigmoid pattern below to prove that a missing explicit upper
// clamp is unobservable because quantization saturation already enforces it.
struct QuantInfo {
  double scale;
  double zeroPoint;
  double typeMax;
};

static std::optional<QuantInfo> extractQuantInfo(ONNXQuantizeLinearOp q) {
  double scale;
  if (!matchScalarConstant(q.getYScale(), scale))
    return std::nullopt;
  double zeroPoint = 0.0;
  Value zp = q.getYZeroPoint();
  if (!onnx_mlir::isNoneValue(zp) && !matchScalarConstant(zp, zeroPoint))
    return std::nullopt;
  auto intTy = dyn_cast<IntegerType>(
      cast<ShapedType>(q.getY().getType()).getElementType());
  if (!intTy)
    return std::nullopt;
  unsigned width = intTy.getWidth();
  double typeMax = intTy.isUnsignedInteger()
                       ? static_cast<double>((int64_t{1} << width) - 1)
                       : static_cast<double>((int64_t{1} << (width - 1)) - 1);
  return QuantInfo{scale, zeroPoint, typeMax};
}

// Sees through one QuantizeLinear->DequantizeLinear requantization pair
// feeding `v` (i.e. `v` is a DequantizeLinear whose input is produced by a
// single-use QuantizeLinear), returning the value on the far side of the
// pair. This is the shape emitted when a QAT-quantized graph gives every op
// its own scale/zero-point, rather than a single Q/DQ pair bracketing the
// whole Add/Relu/Mul chain. Returns `v` unchanged, and appends nothing, if
// the shape doesn't match.
static Value skipRequant(Value v, SmallVectorImpl<Operation *> &qdqOps) {
  auto dq = v.getDefiningOp<ONNXDequantizeLinearOp>();
  if (!dq || !dq->hasOneUse())
    return v;
  auto q = dq.getX().getDefiningOp<ONNXQuantizeLinearOp>();
  if (!q || !q->hasOneUse())
    return v;
  // Record consumer before producer so callers can erase in this order once
  // the ops feeding them are already gone.
  qdqOps.push_back(dq);
  qdqOps.push_back(q);
  return q.getX();
}

// Forward counterpart of skipRequant: if `v`'s only use is a QuantizeLinear
// whose result's only use is a DequantizeLinear, returns that
// DequantizeLinear's result. If `quantInfoOut` is non-null and the pair is
// found, it is populated with the QuantizeLinear's scale/zero
// point/representable-max -- the quantization saturation that the bare-Relu
// HardSigmoid pattern leans on to prove safety in lieu of an explicit upper
// clamp.
static Value skipRequantForward(Value v, SmallVectorImpl<Operation *> &qdqOps,
    std::optional<QuantInfo> *quantInfoOut = nullptr) {
  if (!v.hasOneUse())
    return v;
  auto q = dyn_cast<ONNXQuantizeLinearOp>(*v.getUsers().begin());
  if (!q || !q.getY().hasOneUse())
    return v;
  auto dq = dyn_cast<ONNXDequantizeLinearOp>(*q.getY().getUsers().begin());
  if (!dq)
    return v;
  if (quantInfoOut)
    *quantInfoOut = extractQuantInfo(q);
  qdqOps.push_back(dq);
  qdqOps.push_back(q);
  return dq.getY();
}

// Erases every op in `ops` that has become dead, repeating until a full pass
// makes no further progress -- a single ordered pass isn't enough since,
// e.g., an Add is only dead once the forward Q->DQ pair feeding the Relu is
// erased, while that pair is only dead once the Relu itself is erased.
static void eraseDeadOps(
    PatternRewriter &rewriter, SmallVectorImpl<Operation *> &ops) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation *&op : ops) {
      if (op && op->use_empty()) {
        rewriter.eraseOp(op);
        op = nullptr;
        changed = true;
      }
    }
  }
}

struct RecomposeHardSigmoidFromMulClipPattern
    : public OpRewritePattern<ONNXClipOp> {
  using OpRewritePattern<ONNXClipOp>::OpRewritePattern;

  static LogicalResult replaceWithHardSigmoid(PatternRewriter &rewriter,
      ONNXClipOp clipOp, ArrayRef<Location> fusedLocs, Value x, double alpha,
      double beta) {
    auto alphaAttr = rewriter.getF32FloatAttr(alpha);
    auto betaAttr = rewriter.getF32FloatAttr(beta);
    auto loc = mlir::FusedLoc::get(rewriter.getContext(), fusedLocs);
    Value hardSigmoidOp = ONNXHardSigmoidOp::create(
        rewriter, loc, clipOp.getType(), x, alphaAttr, betaAttr);
    rewriter.replaceOp(clipOp, hardSigmoidOp);
    return success();
  }

  LogicalResult matchAndRewrite(
      ONNXClipOp clipOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;

    auto elementType = getElementTypeOrSelf(clipOp.getType());
    if (!isa<Float32Type, BFloat16Type, Float16Type>(elementType))
      return failure();

    // clip(input, 0, 1)
    Value clipMin = clipOp.getMin();
    Value clipMax = clipOp.getMax();
    if (isNoneValue(clipMin) || isNoneValue(clipMax) ||
        !isConstOf(clipMin, 0.0) || !isConstOf(clipMax, 1.0))
      return failure();

    Value input = clipOp.getInput();

    // Mul form: clip(add(mul(x, a), b), 0, 1) -> HardSigmoid(x, a, b).
    if (auto addOp = input.getDefiningOp<ONNXAddOp>()) {
      auto mulOp = addOp.getOperand(0).getDefiningOp<ONNXMulOp>();
      if (!mulOp)
        return failure();

      Value x = mulOp.getOperand(0);
      double alpha;
      if (!matchScalarConstant(mulOp.getOperand(1), alpha) || alpha <= 0.0)
        return failure();

      double beta;
      if (!matchScalarConstant(addOp.getOperand(1), beta))
        return failure();

      return replaceWithHardSigmoid(rewriter, clipOp,
          {clipOp.getLoc(), addOp.getLoc(), mulOp.getLoc()}, x, alpha, beta);
    }

    // Div form: clip(div(add(x, b), c), 0, 1) -> HardSigmoid(x, 1/c, b/c).
    if (auto divOp = input.getDefiningOp<ONNXDivOp>()) {
      double c;
      if (!matchScalarConstant(divOp.getB(), c) || c <= 0.0)
        return failure();

      auto addOp = divOp.getA().getDefiningOp<ONNXAddOp>();
      if (!addOp)
        return failure();

      Value x = addOp.getOperand(0);
      double b;
      if (!matchScalarConstant(addOp.getOperand(1), b))
        return failure();

      return replaceWithHardSigmoid(rewriter, clipOp,
          {clipOp.getLoc(), divOp.getLoc(), addOp.getLoc()}, x, 1.0 / c, b / c);
    }

    return failure();
  }
};

// If `v` (optionally reached backward through one QuantizeLinear-
// >DequantizeLinear requantization pair) is the result of an Add against a
// scalar constant, returns the Add's other operand and that constant as
// `betaOut`, recording the Add (and any skipped QDQ pair) in `deadOps` so
// the caller can erase them once the rewrite commits. Otherwise returns `v`
// unchanged with `betaOut` set to 0.
//
// The zero-beta fallback matters because in a fully-quantized graph the
// "+beta'" term of a TF-style HardSigmoid decomposition is frequently not
// its own Add node at all: constant-folding routinely absorbs an Add-by-
// constant into the bias of whatever Conv/Gemm produced its input, leaving
// nothing for a pattern anchored on ONNXAddOp to ever match. From the
// recomposed HardSigmoid's point of view this is indistinguishable from
// beta'=0 -- the "+beta'" already happened upstream, outside what this
// pattern can (or needs to) see.
static Value matchOptionalPrecedingAdd(
    Value v, double &betaOut, SmallVectorImpl<Operation *> &deadOps) {
  SmallVector<Operation *> qdqOps;
  Value afterSkip = skipRequant(v, qdqOps);
  if (auto addOp = afterSkip.getDefiningOp<ONNXAddOp>()) {
    if (addOp->hasOneUse()) {
      double beta;
      if (matchQuantAwareScalarConstant(addOp.getOperand(1), beta)) {
        deadOps.push_back(addOp);
        deadOps.append(qdqOps.begin(), qdqOps.end());
        betaOut = beta;
        return addOp.getOperand(0);
      }
      if (matchQuantAwareScalarConstant(addOp.getOperand(0), beta)) {
        deadOps.push_back(addOp);
        deadOps.append(qdqOps.begin(), qdqOps.end());
        betaOut = beta;
        return addOp.getOperand(1);
      }
    }
  }
  betaOut = 0.0;
  return v;
}

// TF/Keras Relu6-style chain where the outer clamp is a bare Relu instead of
// an explicit Clip: [optional Add(x, ~b')] -> Relu -> [optional Min(.,
// ~c)] -> Mul(., ~a'). Tolerates a QuantizeLinear->DequantizeLinear
// requantization pair sandwiched between any two of these ops, which is the
// shape a QAT-quantized graph gives every op its own scale/zero-point in.
// The leading Add is optional (see matchOptionalPrecedingAdd) since it is
// often folded into a preceding op's bias rather than present as its own
// node.
//
// A bare Relu only enforces `max(x, 0)`, i.e. a one-sided clamp -- it is
// *not* algebraically equivalent to HardSigmoid's two-sided clip in general.
// This pattern therefore requires one of two independently checkable
// constraints before accepting a bare-Relu match:
//
//   (A) Explicit two-sided clamp: Relu is immediately followed (modulo one
//       requantization pair) by Min(., ~c). Relu+Min together are exactly
//       Clip(0, c), so this is unconditionally safe.
//
//   (B) Quantization-proven-safe bare Relu: no Min is present, but Relu's
//       result is immediately quantized (QuantizeLinear -> DequantizeLinear)
//       with a known scale/zero-point/type. The quantizer's own saturation
//       already enforces an upper bound of `representable_max = (typeMax -
//       zeroPoint) * scale`. If that bound is already <= 1/alpha', the
//       missing explicit clamp is dead code -- Relu and Clip(0, 1/alpha')
//       are bit-identical in the deployed int8 graph even though they differ
//       in raw float. This is exactly the shape TensorFlow/Keras lowers
//       Relu6 to under int8 quantization when the calibrated scale happens
//       to leave no headroom above the bound.
//
// If neither (A) nor (B) holds -- e.g. a bare Relu in a pure-float graph
// with no quantization info at all -- the match is rejected, since safety
// cannot be proven either algebraically or via quantization saturation.
//
// Path A (explicit Min, unconditionally safe):
//
//   x --> [Add b'] --> Relu --> Min(c) --> Mul(a') --> y
//          (optional)
//
//                       rewrites to
//
//   x --> HardSigmoid(alpha = a', beta = b' * a') --> y
//
//   provided c ~= 1/a' (Min's bound must be consistent with Mul's scale).
//
// Path B (bare Relu, safe only via quantization-saturation proof):
//
//   x --> [Add b'] --> Relu --> QuantizeLinear --> DequantizeLinear --> Mul(a')
//   --> y
//          (optional)
//
//                       rewrites to
//
//   x --> HardSigmoid(alpha = a', beta = b' * a') --> y
//
//   provided representable_max = (typeMax - zeroPoint) * scale <= 1/a'.
struct RecomposeHardSigmoidFromReluPattern
    : public OpRewritePattern<ONNXReluOp> {
  RecomposeHardSigmoidFromReluPattern(
      MLIRContext *context, bool enableReluHardSigmoidRecomposition)
      : OpRewritePattern(context),
        enableReluHardSigmoidRecomposition(enableReluHardSigmoidRecomposition) {
  }

  static LogicalResult finish(PatternRewriter &rewriter, ONNXReluOp reluOp,
      Operation *explicitMinOp /* or nullptr */, ONNXMulOp mulOp, Value xVal,
      double betaPrime, double alphaPrime,
      ArrayRef<Operation *> deadCandidatesIn) {
    double alpha = alphaPrime;
    double beta = betaPrime * alphaPrime;

    Location loc = mlir::FusedLoc::get(
        rewriter.getContext(), {mulOp.getLoc(), reluOp.getLoc()});
    auto hsigOp = ONNXHardSigmoidOp::create(rewriter, loc,
        mulOp.getResult().getType(), xVal, rewriter.getF32FloatAttr(alpha),
        rewriter.getF32FloatAttr(beta));

    rewriter.replaceOp(mulOp, hsigOp.getResult());
    SmallVector<Operation *> deadCandidates(
        deadCandidatesIn.begin(), deadCandidatesIn.end());
    deadCandidates.push_back(reluOp);
    if (explicitMinOp)
      deadCandidates.push_back(explicitMinOp);
    eraseDeadOps(rewriter, deadCandidates);
    return success();
  }

  LogicalResult matchAndRewrite(
      ONNXReluOp reluOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;

    auto elementType = getElementTypeOrSelf(reluOp.getType());
    if (!isa<Float32Type, BFloat16Type, Float16Type>(elementType))
      return failure();
    if (!reluOp->hasOneUse())
      return rewriter.notifyMatchFailure(reluOp, "Relu has more than one use");

    SmallVector<Operation *> deadCandidates;
    double betaPrime;
    Value xVal = matchOptionalPrecedingAdd(
        reluOp.getOperand(), betaPrime, deadCandidates);

    SmallVector<Operation *> qdqOpsFwd;
    std::optional<QuantInfo> reluQuantInfo;
    Value afterRelu =
        skipRequantForward(reluOp.getResult(), qdqOpsFwd, &reluQuantInfo);
    if (!afterRelu.hasOneUse())
      return rewriter.notifyMatchFailure(
          reluOp, "Relu result has more than one use");
    Operation *afterReluUser = *afterRelu.getUsers().begin();
    deadCandidates.append(qdqOpsFwd.begin(), qdqOpsFwd.end());

    // Path A: Relu -> Min(., ~c) -> Mul(., ~a'), an explicit two-sided
    // clamp -- unconditionally safe, no quantization proof needed.
    if (auto minOp = dyn_cast<ONNXMinOp>(afterReluUser)) {
      if (!minOp->hasOneUse())
        return rewriter.notifyMatchFailure(minOp, "Min has more than one use");
      auto minOperands = minOp.getData_0();
      if (minOperands.size() != 2)
        return rewriter.notifyMatchFailure(
            minOp, "Min does not have exactly two operands");
      Value minOther = minOperands[0];
      double cVal;
      bool haveC = matchQuantAwareScalarConstant(minOperands[1], cVal);
      if (minOperands[0] != afterRelu) {
        minOther = minOperands[1];
        haveC = matchQuantAwareScalarConstant(minOperands[0], cVal);
      }
      if (minOther != afterRelu || !haveC)
        return rewriter.notifyMatchFailure(minOp,
            "Min does not clamp Relu's output against a scalar constant");

      SmallVector<Operation *> qdqOpsAfterMin;
      Value afterMin = skipRequantForward(minOp.getResult(), qdqOpsAfterMin);
      if (!afterMin.hasOneUse())
        return rewriter.notifyMatchFailure(
            minOp, "Min result has more than one use");
      auto mulOp = dyn_cast<ONNXMulOp>(*afterMin.getUsers().begin());
      if (!mulOp)
        return rewriter.notifyMatchFailure(
            minOp, "Min output is not consumed by an ONNXMulOp");
      if (!mulOp->hasOneUse())
        return rewriter.notifyMatchFailure(mulOp, "Mul has more than one use");

      double alphaPrime;
      if (afterMin == mulOp.getOperand(0)) {
        if (!matchQuantAwareScalarConstant(mulOp.getOperand(1), alphaPrime))
          return rewriter.notifyMatchFailure(
              mulOp, "Mul's alpha' operand is not a scalar constant");
      } else if (afterMin == mulOp.getOperand(1)) {
        if (!matchQuantAwareScalarConstant(mulOp.getOperand(0), alphaPrime))
          return rewriter.notifyMatchFailure(
              mulOp, "Mul's alpha' operand is not a scalar constant");
      } else {
        return rewriter.notifyMatchFailure(
            mulOp, "Mul does not consume Min's result on either operand");
      }

      // Relu(x) already covers the lower side (max(x,0)); Min(., c) must
      // supply the upper side at exactly c == 1/alpha' for the pair to be
      // equal to Clip(0, 1/alpha').
      if (alphaPrime <= 0.0 || std::fabs(cVal - 1.0 / alphaPrime) > 1e-2)
        return rewriter.notifyMatchFailure(
            minOp, "Min bound is not ~1/alpha' consistent with Mul");

      deadCandidates.append(qdqOpsAfterMin.begin(), qdqOpsAfterMin.end());
      return finish(rewriter, reluOp, minOp, mulOp, xVal, betaPrime, alphaPrime,
          deadCandidates);
    }

    // Path B: Relu -> Mul(., ~a') directly, no explicit upper clamp.
    if (!enableReluHardSigmoidRecomposition)
      return rewriter.notifyMatchFailure(
          reluOp, "bare-Relu HardSigmoid recomposition is disabled");

    auto mulOp = dyn_cast<ONNXMulOp>(afterReluUser);
    if (!mulOp)
      return rewriter.notifyMatchFailure(
          reluOp, "Relu output is not consumed by an ONNXMinOp or ONNXMulOp");
    if (!mulOp->hasOneUse())
      return rewriter.notifyMatchFailure(mulOp, "Mul has more than one use");

    double alphaPrime;
    if (afterRelu == mulOp.getOperand(0)) {
      if (!matchQuantAwareScalarConstant(mulOp.getOperand(1), alphaPrime))
        return rewriter.notifyMatchFailure(
            mulOp, "Mul's alpha' operand is not a scalar constant");
    } else if (afterRelu == mulOp.getOperand(1)) {
      if (!matchQuantAwareScalarConstant(mulOp.getOperand(0), alphaPrime))
        return rewriter.notifyMatchFailure(
            mulOp, "Mul's alpha' operand is not a scalar constant");
    } else {
      return rewriter.notifyMatchFailure(
          mulOp, "Mul does not consume Relu's result on either operand");
    }
    if (alphaPrime <= 0.0)
      return rewriter.notifyMatchFailure(
          mulOp, "Mul's alpha' operand is not a positive scalar constant");

    // Constraint B: prove the missing upper clamp is unobservable because
    // quantization saturation immediately after Relu already enforces it.
    if (!reluQuantInfo)
      return rewriter.notifyMatchFailure(reluOp,
          "bare Relu has no adjoining Quantize/Dequantize pair to prove "
          "saturation safety, and no explicit Min upper-bound");

    double representableMax =
        (reluQuantInfo->typeMax - reluQuantInfo->zeroPoint) *
        reluQuantInfo->scale;
    if (representableMax > 1.0 / alphaPrime + 1e-2)
      return rewriter.notifyMatchFailure(reluOp,
          "quantization scale after bare Relu does not guarantee saturation "
          "at ~1/alpha'; representable max exceeds the algebraic bound");

    return finish(rewriter, reluOp, /*explicitMinOp=*/nullptr, mulOp, xVal,
        betaPrime, alphaPrime, deadCandidates);
  }

private:
  bool enableReluHardSigmoidRecomposition;
};

// TF-style reordering of the canonical explicit-Clip HardSigmoid where the
// scale (Mul by alpha') is applied *after* the clip rather than before it:
// [optional Add(x, ~b')] -> Clip(0, ~c) -> Mul(., ~a'). Clip's own bounds
// already supply the two-sided clamp directly, so (unlike the bare-Relu
// pattern above) no quantization safety proof is required here. Tolerates a
// QuantizeLinear->DequantizeLinear requantization pair between any two ops,
// and the leading Add is optional for the same reason as in
// RecomposeHardSigmoidFromReluPattern (often folded into a preceding op's
// bias).
//
//   x --> [Add b'] --> Clip(0, c) --> Mul(a') --> y
//          (optional)
//
//                       rewrites to
//
//   x --> HardSigmoid(alpha = a', beta = b' * a') --> y
//
// provided c ~= 1/a' (Clip's upper bound must be consistent with Mul's
// scale for the two forms to be algebraically equal).
struct RecomposeHardSigmoidFromClipMulPattern
    : public OpRewritePattern<ONNXClipOp> {
  using OpRewritePattern<ONNXClipOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXClipOp clipOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;

    auto elementType = getElementTypeOrSelf(clipOp.getType());
    if (!isa<Float32Type, BFloat16Type, Float16Type>(elementType))
      return failure();
    if (!clipOp->hasOneUse())
      return rewriter.notifyMatchFailure(clipOp, "Clip has more than one use");

    double clipMin, clipMax;
    if (isNoneValue(clipOp.getMin()) || isNoneValue(clipOp.getMax()) ||
        !matchQuantAwareScalarConstant(clipOp.getMin(), clipMin) ||
        !matchQuantAwareScalarConstant(clipOp.getMax(), clipMax) ||
        std::fabs(clipMin) > 1e-2)
      return rewriter.notifyMatchFailure(
          clipOp, "Clip lower bound is not ~0, or bounds are non-constant");

    SmallVector<Operation *> qdqOpsFwd;
    Value afterClip = skipRequantForward(clipOp.getResult(), qdqOpsFwd);
    if (!afterClip.hasOneUse())
      return rewriter.notifyMatchFailure(
          clipOp, "Clip result has more than one use");
    auto mulOp = dyn_cast<ONNXMulOp>(*afterClip.getUsers().begin());
    if (!mulOp)
      return rewriter.notifyMatchFailure(
          clipOp, "Clip output is not consumed by an ONNXMulOp");
    if (!mulOp->hasOneUse())
      return rewriter.notifyMatchFailure(mulOp, "Mul has more than one use");

    double alphaPrime;
    if (afterClip == mulOp.getOperand(0)) {
      if (!matchQuantAwareScalarConstant(mulOp.getOperand(1), alphaPrime))
        return rewriter.notifyMatchFailure(
            mulOp, "Mul's alpha' operand is not a scalar constant");
    } else if (afterClip == mulOp.getOperand(1)) {
      if (!matchQuantAwareScalarConstant(mulOp.getOperand(0), alphaPrime))
        return rewriter.notifyMatchFailure(
            mulOp, "Mul's alpha' operand is not a scalar constant");
    } else {
      return rewriter.notifyMatchFailure(
          mulOp, "Mul does not consume Clip's result on either operand");
    }
    if (alphaPrime <= 0.0 || std::fabs(clipMax - 1.0 / alphaPrime) > 1e-2)
      return rewriter.notifyMatchFailure(
          clipOp, "Clip upper bound is not ~1/alpha' consistent with Mul");

    SmallVector<Operation *> deadCandidates;
    double betaPrime;
    Value xVal =
        matchOptionalPrecedingAdd(clipOp.getInput(), betaPrime, deadCandidates);

    double alpha = alphaPrime;
    double beta = betaPrime * alphaPrime;
    Location loc = mlir::FusedLoc::get(
        rewriter.getContext(), {mulOp.getLoc(), clipOp.getLoc()});
    auto hsigOp = ONNXHardSigmoidOp::create(rewriter, loc,
        mulOp.getResult().getType(), xVal, rewriter.getF32FloatAttr(alpha),
        rewriter.getF32FloatAttr(beta));

    rewriter.replaceOp(mulOp, hsigOp.getResult());
    deadCandidates.push_back(clipOp);
    deadCandidates.append(qdqOpsFwd.begin(), qdqOpsFwd.end());
    eraseDeadOps(rewriter, deadCandidates);
    return success();
  }
};

/// Recomposes either HardSigmoid or its shifted Clip and Div expansion.
struct RecomposeHardSwishFromMulPattern : public OpRewritePattern<ONNXMulOp> {
  RecomposeHardSwishFromMulPattern(
      MLIRContext *context, bool enableInitializerBackedHardSwish)
      : OpRewritePattern(context),
        enableInitializerBackedHardSwish(enableInitializerBackedHardSwish) {}

private:
  bool enableInitializerBackedHardSwish;

  using Coefficients = llvm::SmallMapVector<Operation *, ElementsAttr, 4>;

  static bool matchCoefficient(Value value, Value x, double expected,
      onnx_mlir::InitializerSourceCache &cache, Coefficients &loaded) {
    using namespace onnx_mlir;
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || !type.hasStaticShape() || type.getNumElements() != 1 ||
        !isa<FloatType>(type.getElementType()) ||
        !isShapePreservingBroadcast(value, x))
      return false;
    double constant;
    if (matchScalarConstant(value, constant))
      return constant == expected;
    auto source = value.getDefiningOp<ONNXInitializerSourceOp>();
    if (!source || source.getIsInput())
      return false;
    auto contents = loadInitializerSource(source, cache);
    if (failed(contents) ||
        getScalarValue<double>(*contents, type.getElementType()) != expected)
      return false;
    loaded.try_emplace(source.getOperation(), *contents);
    return true;
  }

  // Match x * (Clip(x + 3, 0, 6) / 6) when the coefficients are deferred.
  static LogicalResult matchAndRecomposeScaledClip(
      ONNXMulOp mul, unsigned inputIndex, PatternRewriter &rewriter) {
    Value x = mul.getOperand(inputIndex);
    auto div = mul.getOperand(1 - inputIndex).getDefiningOp<ONNXDivOp>();
    if (!div || !div->hasOneUse())
      return failure();
    auto clip = div.getA().getDefiningOp<ONNXClipOp>();
    if (!clip || !clip->hasOneUse())
      return failure();
    auto add = clip.getInput().getDefiningOp<ONNXAddOp>();
    if (!add || !add->hasOneUse())
      return failure();
    Value offset;
    if (add.getA() == x)
      offset = add.getB();
    else if (add.getB() == x)
      offset = add.getA();
    else
      return failure();

    auto cache = onnx_mlir::createInitializerSourceCache();
    Coefficients loaded;
    if (!matchCoefficient(offset, x, 3.0, *cache, loaded) ||
        !matchCoefficient(clip.getMin(), x, 0.0, *cache, loaded) ||
        !matchCoefficient(clip.getMax(), x, 6.0, *cache, loaded) ||
        !matchCoefficient(div.getB(), x, 6.0, *cache, loaded) || loaded.empty())
      return failure();

    // Freeze the coefficients only after proving the complete match.
    for (auto [source, contents] : loaded) {
      auto initializer = cast<ONNXInitializerSourceOp>(source);
      initializer.emitRemark() << "Initializer '" << initializer.getName()
                               << "' was compiled as a constant by HardSwish "
                                  "recomposition. Updating its value requires "
                                  "a full recompilation.";
      onnx_mlir::materializeLoadedInitializerSource(
          initializer, rewriter, contents);
    }
    auto loc = mlir::FusedLoc::get(rewriter.getContext(),
        {mul.getLoc(), div.getLoc(), clip.getLoc(), add.getLoc()});
    // Freezing a shared coefficient may have replaced this operand.
    auto hardSwish = ONNXHardSwishOp::create(
        rewriter, loc, mul.getType(), mul.getOperand(inputIndex));
    rewriter.replaceOp(mul, hardSwish.getResult());
    return success();
  }

  LogicalResult matchAndRewrite(
      ONNXMulOp mulOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;

    if (hasQuantizedElementType(mulOp.getResult()))
      return rewriter.notifyMatchFailure(
          mulOp, "HardSwish recompose is not valid on quantized types");

    // Match Mul(x, HardSigmoid(x)) in either operand order.
    Value lhs = mulOp.getOperand(0);
    Value rhs = mulOp.getOperand(1);
    Value x;
    ONNXHardSigmoidOp hardSigmoidOp;
    if (auto hs = rhs.getDefiningOp<ONNXHardSigmoidOp>();
        hs && hs.getX() == lhs) {
      x = lhs;
      hardSigmoidOp = hs;
    } else if (auto hs = lhs.getDefiningOp<ONNXHardSigmoidOp>();
        hs && hs.getX() == rhs) {
      x = rhs;
      hardSigmoidOp = hs;
    } else {
      // Moving the division across the clip changes floating-point rounding.
      if (!enableInitializerBackedHardSwish || !isUnsafeFPMathEnabled() ||
          !hasFloatElementType(mulOp.getResult()))
        return failure();
      if (succeeded(matchAndRecomposeScaledClip(mulOp, 0, rewriter)))
        return success();
      return matchAndRecomposeScaledClip(mulOp, 1, rewriter);
    }
    FloatAttr alphaAttr = hardSigmoidOp.getAlphaAttr();
    FloatAttr betaAttr = hardSigmoidOp.getBetaAttr();
    constexpr double eps = 1e-5;
    if (!isFloatAttrApprox(alphaAttr, 1.0 / 6.0, eps) ||
        !isFloatAttrApprox(betaAttr, 0.5, eps))
      return rewriter.notifyMatchFailure(
          hardSigmoidOp, "alpha or beta is not 1/6 or 0.5");

    auto loc = mlir::FusedLoc::get(
        rewriter.getContext(), {mulOp.getLoc(), hardSigmoidOp.getLoc()});
    Value hardSwishOp =
        ONNXHardSwishOp::create(rewriter, loc, mulOp.getType(), x);
    rewriter.replaceOp(mulOp, hardSwishOp);
    return success();
  }
};

/// Recomposes Mul(x, Tanh(Softplus(x))) back into Mish.
struct RecomposeMishFromMulPattern : public OpRewritePattern<ONNXMulOp> {
  using OpRewritePattern<ONNXMulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXMulOp mulOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;
    if (!hasFloatElementType(mulOp.getResult()))
      return rewriter.notifyMatchFailure(
          mulOp, "Mish recompose requires floating point data");

    // Match either operand order, requiring the same input SSA value.
    Value x = mulOp.getOperand(0);
    auto tanhOp = mulOp.getOperand(1).getDefiningOp<ONNXTanhOp>();
    if (!tanhOp) {
      x = mulOp.getOperand(1);
      tanhOp = mulOp.getOperand(0).getDefiningOp<ONNXTanhOp>();
    }
    if (!tanhOp)
      return rewriter.notifyMatchFailure(mulOp, "expected a Tanh operand");

    auto softplusOp = tanhOp.getInput().getDefiningOp<ONNXSoftplusOp>();
    if (!softplusOp || softplusOp.getX() != x)
      return rewriter.notifyMatchFailure(
          mulOp, "expected x * tanh(softplus(x))");

    if (!tanhOp.getResult().hasOneUse() || !softplusOp.getResult().hasOneUse())
      return rewriter.notifyMatchFailure(
          mulOp, "Tanh and Softplus must have no other users");

    if (!hasFloatElementType(x) ||
        !hasFloatElementType(softplusOp.getResult()) ||
        !hasFloatElementType(tanhOp.getResult()))
      return rewriter.notifyMatchFailure(
          mulOp, "Mish recompose requires floating point data");

    rewriter.replaceOpWithNewOp<ONNXMishOp>(mulOp,
        ArrayRef<Location>{
            mulOp.getLoc(), tanhOp.getLoc(), softplusOp.getLoc()},
        mulOp.getType(), x);
    return success();
  }
};

// Recompose E / ReduceSum(E), with E = Exp(X) or Exp(X - ReduceMax(X)).
struct RecomposeSoftmaxFromDivPattern : public OpRewritePattern<ONNXDivOp> {
  using OpRewritePattern<ONNXDivOp>::OpRewritePattern;

  // Read a single nonnegative constant axis after axis canonicalization.
  static FailureOr<int64_t> getCanonicalAxis(Value axes, int64_t rank) {
    int64_t axis;
    if (!onnx_mlir::extractI64Scalar(axes, axis) || axis < 0 || axis >= rank)
      return failure();
    return axis;
  }

  // Return the input before stabilization, or fail if it cannot be absorbed.
  static FailureOr<Value> getUnshiftedInput(Value input, int64_t axis,
      int64_t rank, SmallVectorImpl<Location> &locs) {
    auto sub = input.getDefiningOp<ONNXSubOp>();
    if (!sub)
      return input;
    auto max = sub.getOperand(1).getDefiningOp<ONNXReduceMaxOp>();
    if (!max || max.getData() != sub.getOperand(0) || !max.getKeepdims() ||
        sub.getOperand(0).getType() != input.getType() ||
        !sub.getResult().hasOneUse() || !max.getResult().hasOneUse())
      return failure();
    auto maxAxis = getCanonicalAxis(max.getAxes(), rank);
    if (failed(maxAxis) || *maxAxis != axis)
      return failure();
    locs.append({sub.getLoc(), max.getLoc()});
    return sub.getOperand(0);
  }

  LogicalResult matchAndRewrite(
      ONNXDivOp op, PatternRewriter &rewriter) const override {
    auto exp = op.getOperand(0).getDefiningOp<ONNXExpOp>();
    auto sum = op.getOperand(1).getDefiningOp<ONNXReduceSumOp>();
    if (!exp || !sum || sum.getData() != exp.getResult() || !sum.getKeepdims())
      return rewriter.notifyMatchFailure(
          op, "expected Exp divided by its keepdims ReduceSum");
    if (!exp.getResult().hasNUses(2) || !sum.getResult().hasOneUse())
      return rewriter.notifyMatchFailure(
          op, "Softmax intermediates have external consumers");
    Value input = exp.getOperand();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType || !isa<FloatType>(inputType.getElementType()) ||
        input.getType() != op.getResult().getType())
      return rewriter.notifyMatchFailure(
          op, "expected ranked floating-point input and matching output type");
    auto sumAxis = getCanonicalAxis(sum.getAxes(), inputType.getRank());
    if (failed(sumAxis))
      return rewriter.notifyMatchFailure(
          op, "expected one canonical nonnegative constant sum axis");
    SmallVector<Location> locs{op.getLoc(), exp.getLoc(), sum.getLoc()};
    auto unshiftedInput =
        getUnshiftedInput(input, *sumAxis, inputType.getRank(), locs);
    if (failed(unshiftedInput))
      return rewriter.notifyMatchFailure(
          op, "cannot absorb the complete Softmax stabilization branch");
    onnx_mlir::OnnxBuilder create(rewriter, rewriter.getFusedLoc(locs));
    Value result =
        create.softmax(op.getResult().getType(), *unshiftedInput, *sumAxis);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct RecomposeGeluFromMulPattern : public OpRewritePattern<ONNXMulOp> {
  using OpRewritePattern<ONNXMulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXMulOp mulOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;
    Value x;
    bool isExactGelu = false;
    if (!matchGeluPattern(mulOp, x, isExactGelu))
      return failure();

    OnnxBuilder create(rewriter, mulOp.getLoc());
    StringAttr approximateAttr =
        rewriter.getStringAttr(isExactGelu ? "none" : "tanh");
    Value res = create.gelu(x, approximateAttr);
    copySingleResultType(mulOp, res);
    rewriter.replaceOp(mulOp, res);
    return success();
  }

  template <typename Op>
  static bool matchShapePreservingConstAndOp(
      Value lhs, Value rhs, double constant, Value x, Op &matched) {
    if (!onnx_mlir::matchConstAndOp<Op>(lhs, rhs, constant, matched))
      return false;
    Value bound = lhs == matched.getResult() ? rhs : lhs;
    return onnx_mlir::isShapePreservingBroadcast(bound, x);
  }

  // Recognize x cubed as either Pow(x, 3) or Mul(Mul(x, x), x).
  static bool matchCubic(Value value, Value x) {
    using namespace onnx_mlir;
    if (auto pow = value.getDefiningOp<ONNXPowOp>())
      return pow->hasOneUse() && pow.getOperand(0) == x &&
             isConstOf(pow.getOperand(1), 3.0) &&
             isShapePreservingBroadcast(pow.getOperand(1), x);
    auto mul = value.getDefiningOp<ONNXMulOp>();
    ONNXMulOp square;
    return mul && mul->hasOneUse() &&
           matchValueAndOp<ONNXMulOp>(
               mul.getOperand(0), mul.getOperand(1), x, square) &&
           square->hasOneUse() && square.getOperand(0) == x &&
           square.getOperand(1) == x;
  }

  // Match the tanh argument sqrt(2/pi) * (x + 0.044715 * x cubed).
  static bool matchTanhArgument(ONNXTanhOp tanh, Value x) {
    using namespace onnx_mlir;
    auto argument = tanh.getOperand().getDefiningOp<ONNXMulOp>();
    ONNXAddOp sum;
    if (!tanh->hasOneUse() || !argument || !argument->hasOneUse() ||
        !matchShapePreservingConstAndOp<ONNXAddOp>(argument.getOperand(0),
            argument.getOperand(1), 0.797884583, x, sum))
      return false;
    if (!sum->hasOneUse())
      return false;
    ONNXMulOp scaledCubic;
    if (!matchValueAndOp<ONNXMulOp>(
            sum.getOperand(0), sum.getOperand(1), x, scaledCubic))
      return false;
    if (!scaledCubic->hasOneUse())
      return false;
    auto matchScaledCubic = [x](Value coefficient, Value cubic) {
      return isConstOf(coefficient, 0.044715) &&
             isShapePreservingBroadcast(coefficient, x) && matchCubic(cubic, x);
    };
    Value lhs = scaledCubic.getOperand(0);
    Value rhs = scaledCubic.getOperand(1);
    return matchScaledCubic(lhs, rhs) || matchScaledCubic(rhs, lhs);
  }

  // Match activation = 0.5 * tanh(GELU argument for input) + 0.5.
  static bool matchDistributedTanhGeluOperands(Value input, Value activation) {
    using namespace onnx_mlir;
    auto sum = activation.getDefiningOp<ONNXAddOp>();
    ONNXMulOp scaledTanh;
    if (!sum || !sum->hasOneUse() ||
        !matchShapePreservingConstAndOp<ONNXMulOp>(
            sum.getOperand(0), sum.getOperand(1), 0.5, input, scaledTanh))
      return false;
    if (!scaledTanh->hasOneUse())
      return false;
    ONNXTanhOp tanh;
    return matchShapePreservingConstAndOp<ONNXTanhOp>(scaledTanh.getOperand(0),
               scaledTanh.getOperand(1), 0.5, input, tanh) &&
           matchTanhArgument(tanh, input);
  }

  // Match the distributed form x * (0.5 * tanh(argument) + 0.5).
  static FailureOr<Value> matchDistributedTanhGelu(ONNXMulOp root) {
    Value lhs = root.getOperand(0);
    Value rhs = root.getOperand(1);
    if (matchDistributedTanhGeluOperands(lhs, rhs))
      return lhs;
    if (matchDistributedTanhGeluOperands(rhs, lhs))
      return rhs;
    return failure();
  }

  static bool matchGeluPattern(ONNXMulOp mulOp, Value &x, bool &isExactGelu) {
    using namespace onnx_mlir;
    if (auto input = matchDistributedTanhGelu(mulOp); succeeded(input)) {
      x = *input;
      isExactGelu = false;
      return true;
    }
    // Subgraph to match:
    // - for exact gelu
    // gelu(x) = 0.5 * x * (1 + erf(x/1.41421354))
    // where 1.41421354 is sqrt(2).
    //
    // or
    //
    // - for approximate gelu
    // gelu(x) = 0.5 * x * (1 + tanh[0.797884583 * (x + 0.044715 * x^3)])
    // where 0.797884583 is sqrt(2/pi).
    //
    // Associcative and communitative properties are handled.

    // Helper function.
    auto constOf = [](Value v, double n) {
      return isDenseONNXConstant(v) && isConstOf(v, n);
    };

    // Match 0.5 * a * b
    // Two associative cases depending on which Mul 0.5 belongs to:
    // - 0.5 * (a * b)
    // - (0.5 * a) * b
    // For each case, we have four communitive cases: 2 for the outer Mul and
    // 2 for the inner Mul. In total, we handle 8 cases.
    Value lhs = mulOp.getOperand(0);
    Value rhs = mulOp.getOperand(1);

    Value fstMulVal, sndMulVal;
    bool foundHalf = false;

    ONNXMulOp innerMulOp;
    if (matchConstAndOp<ONNXMulOp>(lhs, rhs, 0.5, innerMulOp)) {
      if (!innerMulOp->hasOneUse())
        return reportFailure("shared inner multiplication");
      // - 0.5 * (a * b) or (a * b) * 0.5
      fstMulVal = innerMulOp.getOperand(0);
      sndMulVal = innerMulOp.getOperand(1);
      foundHalf = true;
    }
    if (!foundHalf && !constOf(lhs, 0.5) && !constOf(rhs, 0.5)) {
      if (auto lhsMulOp = lhs.getDefiningOp<ONNXMulOp>()) {
        // - (0.5 * a) * b
        Value l = lhsMulOp.getOperand(0);
        Value r = lhsMulOp.getOperand(1);
        if (constOf(l, 0.5)) {
          if (!lhsMulOp->hasOneUse())
            return reportFailure("shared half multiplication");
          fstMulVal = r;
          sndMulVal = rhs;
          foundHalf = true;
        } else if (constOf(r, 0.5)) {
          if (!lhsMulOp->hasOneUse())
            return reportFailure("shared half multiplication");
          fstMulVal = l;
          sndMulVal = rhs;
          foundHalf = true;
        }
      }
      if (!foundHalf) {
        if (auto rhsMulOp = rhs.getDefiningOp<ONNXMulOp>()) {
          // - b * (0.5 * a)
          Value l = rhsMulOp.getOperand(0);
          Value r = rhsMulOp.getOperand(1);
          if (constOf(l, 0.5)) {
            if (!rhsMulOp->hasOneUse())
              return reportFailure("shared half multiplication");
            fstMulVal = lhs;
            sndMulVal = r;
            foundHalf = true;
          } else if (constOf(r, 0.5)) {
            if (!rhsMulOp->hasOneUse())
              return reportFailure("shared half multiplication");
            fstMulVal = lhs;
            sndMulVal = l;
            foundHalf = true;
          }
        }
      }
    }
    if (!foundHalf)
      return reportFailure("missing 0.5 * a * b");

    // Exact gelu.
    // Match 1 + erf()
    bool foundErf = false;
    ONNXErfOp erfOp;
    // Try the first operand.
    if (auto add1Op = fstMulVal.getDefiningOp<ONNXAddOp>()) {
      foundErf = matchConstAndOp<ONNXErfOp>(
          add1Op.getOperand(0), add1Op.getOperand(1), 1.0, erfOp);
      if (foundErf && !add1Op->hasOneUse())
        return reportFailure("[Exact] shared (1 + erf)");
      if (foundErf)
        x = sndMulVal;
    }
    if (!foundErf) {
      // Try the second operand.
      if (auto add1Op = sndMulVal.getDefiningOp<ONNXAddOp>()) {
        foundErf = matchConstAndOp<ONNXErfOp>(
            add1Op.getOperand(0), add1Op.getOperand(1), 1.0, erfOp);
        if (foundErf && !add1Op->hasOneUse())
          return reportFailure("[Exact] shared (1 + erf)");
        if (foundErf)
          x = fstMulVal;
      }
    }
    if (foundErf) {
      // gelu(x) = 0.5 * x * (1 + erf(x/1.41421354))
      Value erfInput = erfOp.getOperand();
      auto divOp = erfInput.getDefiningOp<ONNXDivOp>();
      if (!divOp)
        return reportFailure("[Exact] missing div op");
      if (!erfOp->hasOneUse() || !divOp->hasOneUse())
        return reportFailure("[Exact] shared erf or division");
      if (divOp.getOperand(0) != x)
        return reportFailure("[Exact] missing x in x/1.41421354");
      if (!constOf(divOp.getOperand(1), 1.41421354))
        return reportFailure("[Exact] missing 1.41421354");
      isExactGelu = true;
      return true;
    } else {
      // Do not return here, we still check the approximate case.
      reportFailure("[Exact] missing (1 + erf)");
    }

    // Approximate gelu.
    // gelu(x) = 0.5 * x * (1 + tanh[0.797884583 * (x + 0.044715 * x^3)])
    // Match 1 + tanh()
    bool foundTanh = false;
    ONNXTanhOp tanhOp;
    // Try the first operand.
    if (auto add1Op = fstMulVal.getDefiningOp<ONNXAddOp>()) {
      foundTanh = matchConstAndOp<ONNXTanhOp>(
          add1Op.getOperand(0), add1Op.getOperand(1), 1.0, tanhOp);
      if (foundTanh && !add1Op->hasOneUse())
        return reportFailure("[Approximate] shared (1 + tanh)");
      if (foundTanh)
        x = sndMulVal;
    }
    if (!foundTanh) {
      // Try the second operand.
      if (auto add1Op = sndMulVal.getDefiningOp<ONNXAddOp>()) {
        foundTanh = matchConstAndOp<ONNXTanhOp>(
            add1Op.getOperand(0), add1Op.getOperand(1), 1.0, tanhOp);
        if (foundTanh && !add1Op->hasOneUse())
          return reportFailure("[Approximate] shared (1 + tanh)");
        if (foundTanh)
          x = fstMulVal;
      }
    }
    if (!foundTanh)
      return reportFailure("[Approximate] missing (1 + tanh)");

    return matchTanhArgument(tanhOp, x) ||
           reportFailure("[Approximate] tanh argument does not match GELU");
  }

  static bool reportFailure(std::string msg) {
    // Can disable line below if not needed.
    LLVM_DEBUG(llvm::dbgs() << "Gelu failure: " << msg << "\n");
    return false;
  }
};

// Result of attempting recomposing DepthToSpace. Contains useful information
// for the matching
struct DepthToSpaceRecompositionResult {
  Value input;
  int64_t blockSize;
  std::string mode;
  Location fusedLocation;
};

template <typename Derived>
struct RecomposeDepthToSpace : public OpRewritePattern<ONNXReshapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXReshapeOp reshapeOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;
    std::optional<DepthToSpaceRecompositionResult> result =
        Derived::matchDepthToSpacePattern(reshapeOp);
    if (!result) {
      return failure();
    }

    MultiDialectBuilder<OnnxBuilder> create(rewriter, result->fusedLocation);
    rewriter.replaceOp(
        reshapeOp, create.onnx.createOpAndInferShapes<ONNXDepthToSpaceOp>(
                       reshapeOp.getType(), result->input, result->blockSize,
                       result->mode));
    return success();
  }

  static std::optional<DepthToSpaceRecompositionResult>
  matchDepthToSpacePattern(ONNXReshapeOp reshapeOp,
      function_ref<bool(ArrayRef<int64_t>, ArrayRef<int64_t>)> fstReshapePred,
      function_ref<bool(ArrayRef<int64_t>)> transposePred) {
    using namespace onnx_mlir;
    ONNXReshapeOp r0;
    ONNXTransposeOp t;
    ONNXReshapeOp r1 = reshapeOp;

    t = r1->getOperand(0).getDefiningOp<ONNXTransposeOp>();
    if (!t) {
      return reportFailure("missing transpose");
    }
    r0 = t->getOperand(0).getDefiningOp<ONNXReshapeOp>();
    if (!r0) {
      return reportFailure("missing first reshape");
    }

    auto hasShapedStaticType = [](Type ty) {
      auto shapedType = dyn_cast<ShapedType>(ty);
      return shapedType && shapedType.hasStaticShape();
    };

    const bool haveOperationsValidTy =
        llvm::all_of(TypeRange{r0.getOperand(0).getType(), r0.getType(),
                         t.getType(), r1.getType()},
            hasShapedStaticType);
    if (!haveOperationsValidTy) {
      return reportFailure(
          "pattern operations have no shaped static tensor types");
    }

    auto fstReshapeInTy = cast<ShapedType>(r0->getOperand(0).getType());
    ArrayRef<int64_t> fstReshapeInShape = fstReshapeInTy.getShape();
    const size_t fstReshapeInRank = fstReshapeInTy.getRank();
    if (fstReshapeInRank != 4) {
      return reportFailure("input rank is not 4D ");
    }

    auto fstReshapeOutTy = cast<ShapedType>(r0.getType());
    ArrayRef<int64_t> fstReshapeOutShape = fstReshapeOutTy.getShape();
    const size_t fstReshapeOutRank = fstReshapeOutTy.getRank();
    if (fstReshapeOutRank != 6) {
      return reportFailure("output rank of first reshape is not 6D");
    }

    // Blocksize can be found in both working modes in dimension 2
    // CRD:
    //   reshape %x NxCxHxW -> NxC//(B*B)xBxBxHxW
    //                         0 1        2 3 4 5
    // DCR:
    //   reshape %x NxCxHxW -> NxBxBxC//(B*B)xHxW
    //                         0 1 2 3        4 5
    const int64_t blocksize = fstReshapeOutShape[2];

    if (!fstReshapePred(fstReshapeInShape, fstReshapeOutShape))
      return std::nullopt;

    // Check for concrete permutation pattern:
    //   transpose %r0 perm=[0, 1, 4, 2, 5, 3]
    std::optional<ArrayAttr> permOpt = t.getPerm();
    if (!permOpt) {
      return reportFailure("missing permutation on transpose");
    }

    // Get transpose permutation
    SmallVector<int64_t, 6> perms;
    ArrayAttrIntVals(*permOpt, perms);

    // Check for transpose permutation
    if (!transposePred(perms))
      return std::nullopt;

    // Check for concrete reshape pattern. This pattern applies to both DCR
    // and CRD modes:
    //   reshape NxC//(B*B)xHxBxWxB -> NxC//(B*B)x(HxB)x(WxB)
    auto sndReshapeInTy = cast<ShapedType>(t.getType());
    ArrayRef<int64_t> sndReshapeInShape = sndReshapeInTy.getShape();

    auto sndReshapeOutTy = cast<ShapedType>(r1.getType());
    ArrayRef<int64_t> sndReshapeOutShape = sndReshapeOutTy.getShape();
    const size_t sndReshapeOutRank = sndReshapeOutTy.getRank();
    if (sndReshapeOutRank != 4) {
      return reportFailure("out rank of second reshape is not 4D");
    }

    if (sndReshapeInShape[0] != sndReshapeOutShape[0] ||
        sndReshapeInShape[1] != sndReshapeOutShape[1] ||
        sndReshapeInShape[2] * sndReshapeInShape[3] != sndReshapeOutShape[2] ||
        sndReshapeInShape[4] * sndReshapeInShape[5] != sndReshapeOutShape[3]) {
      return reportFailure("unexpected second reshape result shape");
    }

    Location fusedLocation = FusedLoc::get(
        reshapeOp->getContext(), {r0->getLoc(), t->getLoc(), r1->getLoc()});

    return DepthToSpaceRecompositionResult{/*input=*/r0.getOperand(0),
        blocksize, /*mode=*/Derived::mode.str(), fusedLocation};
  }

  static std::nullopt_t reportFailure(
      StringRef msg, StringRef depthToSpaceMode = "") {
    // Can disable line below if not needed.
    LLVM_DEBUG(llvm::dbgs()
               << "DepthToSpace "
               << (depthToSpaceMode.empty()
                          ? std::string("")
                          : llvm::formatv("[{0}]", depthToSpaceMode))
               << " failure: " << msg << "\n");
    return std::nullopt;
  }
};

struct RecomposeDepthToSpaceDCR
    : public RecomposeDepthToSpace<RecomposeDepthToSpaceDCR> {
  using RecomposeDepthToSpace::RecomposeDepthToSpace;

  static std::optional<DepthToSpaceRecompositionResult>
  matchDepthToSpacePattern(ONNXReshapeOp reshapeOp) {
    auto fstReshapePredForDCR = [](ArrayRef<int64_t> fstReshapeInShape,
                                    ArrayRef<int64_t> fstReshapeOutShape) {
      // Check for concrete reshape pattern:
      //   reshape %x NxCxHxW -> NxBxBxC//(B*B)xHxW
      const int64_t blocksize = fstReshapeOutShape[2];
      if (blocksize != fstReshapeOutShape[1]) {
        reportFailureForDCRMode("blocksize do not match in dim 1 and 2");
        return false;
      }

      if (fstReshapeInShape[0] != fstReshapeOutShape[0] ||
          fstReshapeInShape[1] !=
              fstReshapeOutShape[3] * blocksize * blocksize ||
          fstReshapeInShape[2] != fstReshapeOutShape[4] ||
          fstReshapeInShape[3] != fstReshapeOutShape[5]) {
        reportFailureForDCRMode("unexpected first reshape result shape");
        return false;
      }

      return true;
    };

    auto transposePredForDCR = [&](ArrayRef<int64_t> transposePerms) {
      constexpr std::array<int64_t, 6> expectedPerms = {0, 3, 4, 1, 5, 2};
      if (transposePerms != ArrayRef(expectedPerms)) {
        reportFailureForDCRMode("unexpected permutations");
        return false;
      }
      return true;
    };

    return RecomposeDepthToSpace::matchDepthToSpacePattern(
        reshapeOp, fstReshapePredForDCR, transposePredForDCR);
  }

  static constexpr StringLiteral mode = "DCR";

  static std::nullopt_t reportFailureForDCRMode(StringRef msg) {
    return reportFailure(msg, mode);
  }
};

struct RecomposeDepthToSpaceCRD
    : public RecomposeDepthToSpace<RecomposeDepthToSpaceCRD> {
  using RecomposeDepthToSpace::RecomposeDepthToSpace;

  static std::optional<DepthToSpaceRecompositionResult>
  matchDepthToSpacePattern(ONNXReshapeOp reshapeOp) {
    auto fstReshapePredForCRD = [](ArrayRef<int64_t> fstReshapeInShape,
                                    ArrayRef<int64_t> fstReshapeOutShape) {
      // Check for concrete reshape pattern:
      //   reshape %x NxCxHxW -> NxC//(B*B)xBxBxHxW
      const int64_t blocksize = fstReshapeOutShape[2];
      if (blocksize != fstReshapeOutShape[3]) {
        reportFailureForCRDMode("blocksize do not match in dim 2 and 3");
        return false;
      }

      if (fstReshapeInShape[0] != fstReshapeOutShape[0] ||
          fstReshapeInShape[1] !=
              fstReshapeOutShape[1] * blocksize * blocksize ||
          fstReshapeInShape[2] != fstReshapeOutShape[4] ||
          fstReshapeInShape[3] != fstReshapeOutShape[5]) {
        reportFailureForCRDMode("unexpected first reshape result shape");
        return false;
      }

      return true;
    };

    auto transposePredForCRD = [&](ArrayRef<int64_t> transposePerms) {
      constexpr std::array<int64_t, 6> expectedPerms = {0, 1, 4, 2, 5, 3};
      if (transposePerms != ArrayRef(expectedPerms)) {
        reportFailureForCRDMode("unexpected permutations");
        return false;
      }
      return true;
    };

    return RecomposeDepthToSpace::matchDepthToSpacePattern(
        reshapeOp, fstReshapePredForCRD, transposePredForCRD);
  }

  static constexpr StringLiteral mode = "CRD";

  static std::nullopt_t reportFailureForCRDMode(StringRef msg) {
    return reportFailure(msg, mode);
  }
};

struct SquaredInputMatch {
  Value input;
  Location producerLoc;
};

// Match an explicitly squared value without introducing ReduceSumSquare.
// Requiring one use avoids duplicating the square when the full L2 chain is
// replaced.
std::optional<SquaredInputMatch> matchSquaredInput(Value value) {
  // Mul needs no broadcast check: both operands are the same value, so the
  // result always has the shape of the value being squared.
  if (auto mulOp = value.getDefiningOp<ONNXMulOp>()) {
    if (!mulOp->hasOneUse() || mulOp.getA() != mulOp.getB())
      return std::nullopt;
    return SquaredInputMatch{mulOp.getA(), mulOp.getLoc()};
  }

  // A Pow exponent that broadcasts would expand the squared value, so dropping
  // it in favor of ReduceL2 would change the reduced shape.
  if (auto powOp = value.getDefiningOp<ONNXPowOp>()) {
    if (!powOp->hasOneUse() || !onnx_mlir::isDenseONNXConstant(powOp.getY()) ||
        !onnx_mlir::isConstOf(powOp.getY(), 2.0) ||
        !onnx_mlir::isShapePreservingBroadcast(powOp.getY(), powOp.getX()))
      return std::nullopt;
    return SquaredInputMatch{powOp.getX(), powOp.getLoc()};
  }

  return std::nullopt;
}

struct ReduceL2ReductionMatch {
  Value input;
  Value axes;
  IntegerAttr keepdims;
  IntegerAttr noopWithEmptyAxes;
  SmallVector<Location, 2> innerLocs;
};

// Match either an imported ReduceSumSquare or its supported decomposed forms.
// The reduction must have one use so replacing the outer root does not
// duplicate a potentially expensive reduction.
std::optional<ReduceL2ReductionMatch> matchReduceL2Reduction(Value value) {
  if (auto reduceSumSquareOp = value.getDefiningOp<ONNXReduceSumSquareOp>()) {
    if (!reduceSumSquareOp->hasOneUse() ||
        onnx_mlir::hasQuantizedElementType(reduceSumSquareOp.getData()) ||
        onnx_mlir::hasQuantizedElementType(reduceSumSquareOp.getReduced()))
      return std::nullopt;

    return ReduceL2ReductionMatch{reduceSumSquareOp.getData(),
        reduceSumSquareOp.getAxes(), reduceSumSquareOp.getKeepdimsAttr(),
        reduceSumSquareOp.getNoopWithEmptyAxesAttr(),
        {reduceSumSquareOp.getLoc()}};
  }

  auto reduceSumOp = value.getDefiningOp<ONNXReduceSumOp>();
  if (!reduceSumOp || !reduceSumOp->hasOneUse())
    return std::nullopt;

  const std::optional<SquaredInputMatch> square =
      matchSquaredInput(reduceSumOp.getData());
  if (!square || onnx_mlir::hasQuantizedElementType(square->input) ||
      onnx_mlir::hasQuantizedElementType(reduceSumOp.getData()) ||
      onnx_mlir::hasQuantizedElementType(reduceSumOp.getReduced()))
    return std::nullopt;

  return ReduceL2ReductionMatch{square->input, reduceSumOp.getAxes(),
      reduceSumOp.getKeepdimsAttr(), reduceSumOp.getNoopWithEmptyAxesAttr(),
      {reduceSumOp.getLoc(), square->producerLoc}};
}

LogicalResult replaceWithReduceL2(
    Operation *rootOp, Value reduction, PatternRewriter &rewriter) {
  const std::optional<ReduceL2ReductionMatch> match =
      matchReduceL2Reduction(reduction);
  if (!match || onnx_mlir::hasQuantizedElementType(rootOp->getResult(0)))
    return failure();

  SmallVector<Location, 3> locations{rootOp->getLoc()};
  locations.append(match->innerLocs);
  const auto loc = mlir::FusedLoc::get(rewriter.getContext(), locations);
  const Value reduceL2 =
      ONNXReduceL2Op::create(rewriter, loc, rootOp->getResult(0).getType(),
          match->input, match->axes, match->keepdims, match->noopWithEmptyAxes);
  rewriter.replaceOp(rootOp, reduceL2);
  return success();
}

// Recompose Sqrt(ReduceSum(square(x))) or Sqrt(ReduceSumSquare(x)) directly
// into ReduceL2 without exposing a ReduceSumSquare intermediate.
struct RecomposeReduceL2FromSqrtPattern : public OpRewritePattern<ONNXSqrtOp> {
  using OpRewritePattern<ONNXSqrtOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXSqrtOp sqrtOp, PatternRewriter &rewriter) const final {
    return replaceWithReduceL2(sqrtOp.getOperation(), sqrtOp.getX(), rewriter);
  }
};

// Recompose Pow(ReduceSum(square(x)), 0.5) or
// Pow(ReduceSumSquare(x), 0.5) directly into ReduceL2.
struct RecomposeReduceL2FromPowPattern : public OpRewritePattern<ONNXPowOp> {
  using OpRewritePattern<ONNXPowOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXPowOp powOp, PatternRewriter &rewriter) const final {
    if (!onnx_mlir::isDenseONNXConstant(powOp.getY()) ||
        !onnx_mlir::isConstOf(powOp.getY(), 0.5) ||
        !onnx_mlir::isShapePreservingBroadcast(powOp.getY(), powOp.getX()))
      return failure();
    return replaceWithReduceL2(powOp.getOperation(), powOp.getX(), rewriter);
  }
};

struct RecomposeQLinearMatMulFromQuantizeLinearPattern
    : public OpRewritePattern<ONNXQuantizeLinearOp> {
  using OpRewritePattern<ONNXQuantizeLinearOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(
      ONNXQuantizeLinearOp qlOp, PatternRewriter &rewriter) const final {
    using namespace onnx_mlir;
    Location loc = qlOp.getLoc();
    // Match
    Value a, aScale, aZeroPoint, b, bScale, bZeroPoint, outScale, outZeroPoint;
    if (!matchQLinearMatMulPattern(qlOp, a, aScale, aZeroPoint, b, bScale,
            bZeroPoint, outScale, outZeroPoint))
      return failure();

    // Replace
    MultiDialectBuilder<OnnxBuilder> create(rewriter, loc);
    Value res = create.onnx.qlinearMatMul(qlOp.getY().getType(), a, aScale,
        aZeroPoint, b, bScale, bZeroPoint, outScale, outZeroPoint);

    rewriter.replaceOp(qlOp, res);
    copySingleResultType(qlOp, res);
    return success();
  }

  // Recompose QLinearMatMul, starting from QuantizeLinear.
  // Pattern: DequanizeLinear + MatMul + QuantizeLinear.
  static bool matchQLinearMatMulPattern(ONNXQuantizeLinearOp op, Value &a,
      Value &aScale, Value &aZeroPoint, Value &b, Value &bScale,
      Value &bZeroPoint, Value &outScale, Value &outZeroPoint) {
    Operation *quantizeOp = op.getOperation();
    outScale = op.getYScale();
    outZeroPoint = op.getYZeroPoint();
    // Matching MatMul.
    Value qlX, matA, matB;
    Operation *matmulOp;
    bool matchMatMul = onnx_mlir::operandOfOpDefinedBy<ONNXMatMulOp>(
        matmulOp, quantizeOp, qlX, 0);
    if (!matchMatMul)
      return false;
    matA = mlir::cast<ONNXMatMulOp>(matmulOp).getA();
    matB = mlir::cast<ONNXMatMulOp>(matmulOp).getB();
    // Matching input A of MatMul.
    auto dlOpA = matA.getDefiningOp<ONNXDequantizeLinearOp>();
    if (!dlOpA)
      return false;
    a = dlOpA.getX();
    aScale = dlOpA.getXScale();
    aZeroPoint = dlOpA.getXZeroPoint();
    // Matching input B of MatMul.
    auto dlOpB = matB.getDefiningOp<ONNXDequantizeLinearOp>();
    if (!dlOpB)
      return false;
    b = dlOpB.getX();
    bScale = dlOpB.getXScale();
    bZeroPoint = dlOpB.getXZeroPoint();
    // Matched the pattern.
    return true;
  }
};

struct CombineParallelConv2DPattern : public OpRewritePattern<ONNXConvOp> {
  using OpRewritePattern<ONNXConvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXConvOp convOp1, PatternRewriter &rewriter) const final {
    Value input = convOp1.getX();
    if (!onnx_mlir::isRankedShapedType(input.getType()) ||
        !mlir::cast<ShapedType>(input.getType()).hasStaticShape())
      return rewriter.notifyMatchFailure(
          convOp1, "input must be a ranked tensor with static shape");

    if (!cast<ShapedType>(convOp1.getType()).hasStaticShape())
      return rewriter.notifyMatchFailure(
          convOp1, "output type must be a ranked tensor with static shape");

    // Collect all ONNXConvOps using this input.
    SmallVector<ONNXConvOp> candidateConvs;
    for (auto user : input.getUsers()) {
      if (auto conv = dyn_cast<ONNXConvOp>(user))
        candidateConvs.push_back(conv);
    }

    // Must have at least two convs to combine.
    if (candidateConvs.size() < 2)
      return rewriter.notifyMatchFailure(
          convOp1, "not enough conv ops to combine");

    // Ensure all candidate convs are compatible (including bias check).
    for (size_t i = 1; i < candidateConvs.size(); ++i) {
      if (!areCompatible(candidateConvs[0], candidateConvs[i]))
        return rewriter.notifyMatchFailure(
            convOp1, "conv ops are not compatible for combining");
    }

    auto totalUses = static_cast<size_t>(
        std::distance(input.getUsers().begin(), input.getUsers().end()));
    if (candidateConvs.size() != totalUses)
      return rewriter.notifyMatchFailure(
          convOp1, "number of candidate convs does not match input uses");

    SmallVector<ONNXConvOp> parallelConvs = candidateConvs;

    SmallVector<Value> weightValues;
    int64_t totalOutputChannels = 0;
    for (auto conv : parallelConvs) {
      auto weightType = mlir::cast<ShapedType>(conv.getW().getType());
      if (!weightType.hasStaticShape())
        return rewriter.notifyMatchFailure(
            conv, "weight must be a ranked tensor with static shape");
      if (!cast<ShapedType>(conv.getType()).hasStaticShape())
        return rewriter.notifyMatchFailure(
            conv, "output type must be a ranked tensor with static shape");
      weightValues.push_back(conv.getW());
      totalOutputChannels += weightType.getShape()[0];
    }

    auto *latestConv =
        llvm::max_element(parallelConvs, [](ONNXConvOp a, ONNXConvOp b) {
          return a->isBeforeInBlock(b.getOperation());
        });

    const auto checkIfOtherConvsReachable = [&](ONNXConvOp conv) {
      SmallVector<Operation *> worklist;
      DenseSet<Operation *> visited;
      worklist.push_back(conv.getOperation());
      while (!worklist.empty()) {
        Operation *current = worklist.back();
        worklist.pop_back();

        for (auto *user : current->getUsers()) {
          if (auto otherConv = dyn_cast<ONNXConvOp>(user)) {
            if (llvm::is_contained(parallelConvs, otherConv)) {
              // Found another conv that is part of the parallel convs.
              return true;
            }
          }
          if (visited.insert(user).second &&
              user->isBeforeInBlock(*latestConv)) {
            worklist.push_back(user);
          }
        };
      }
      return false;
    };
    // Ensure all convolutions are really parallel, none of then can be part
    // of the input of another convolution
    if (llvm::any_of(parallelConvs, checkIfOtherConvsReachable)) {
      return rewriter.notifyMatchFailure(
          convOp1, "conv ops are not parallel (reachable from each other)");
    }

    bool allHaveBias = !mlir::isa<NoneType>(parallelConvs[0].getB().getType());

    Location loc = convOp1.getLoc();
    for (auto conv : parallelConvs) {
      loc = rewriter.getFusedLoc({loc, conv.getLoc()});
    }
    auto inputType = mlir::cast<ShapedType>(input.getType());
    Type elementType = inputType.getElementType();
    onnx_mlir::MultiDialectBuilder<onnx_mlir::OnnxBuilder> create(
        rewriter, loc);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(*latestConv);

    int64_t concatAxis = 1;

    auto firstWeightType =
        mlir::cast<ShapedType>(parallelConvs[0].getW().getType());
    SmallVector<int64_t> newWeightShape(
        firstWeightType.getShape().begin(), firstWeightType.getShape().end());
    newWeightShape[0] = totalOutputChannels;
    Type newWeightType =
        RankedTensorType::get(newWeightShape, firstWeightType.getElementType());
    Value newWeight = create.onnx.concat(newWeightType, weightValues, 0);

    Value newBias;
    if (allHaveBias) {
      SmallVector<Value> biasValues;
      for (auto conv : parallelConvs) {
        biasValues.push_back(conv.getB());
      }
      SmallVector<int64_t> newBiasShape = {totalOutputChannels};
      Type newBiasType = RankedTensorType::get(newBiasShape, elementType);
      newBias = create.onnx.concat(newBiasType, biasValues, 0);
    } else {
      newBias = parallelConvs[0].getB();
    }

    SmallVector<int64_t> newOutputShape(
        mlir::cast<ShapedType>(convOp1.getResult().getType())
            .getShape()
            .begin(),
        mlir::cast<ShapedType>(convOp1.getResult().getType()).getShape().end());
    newOutputShape[concatAxis] = totalOutputChannels;
    auto newOutputType = RankedTensorType::get(newOutputShape, elementType);

    auto newConv =
        ONNXConvOp::create(rewriter, loc, newOutputType, input, newWeight,
            newBias, convOp1.getAutoPadAttr(), convOp1.getDilationsAttr(),
            convOp1.getGroupAttr(), convOp1.getKernelShapeAttr(),
            convOp1.getPadsAttr(), convOp1.getStridesAttr());

    ONNXConcatOp commonConcatOp = nullptr;
    bool allOutputsUsedInCommonConcat = true;

    for (auto conv : parallelConvs) {
      bool usedInCommonConcat = false;
      for (auto user : conv.getResult().getUsers()) {
        if (auto concatOp = dyn_cast<ONNXConcatOp>(user)) {
          if (!commonConcatOp) {
            commonConcatOp = concatOp;
          }
          if (concatOp != commonConcatOp) {
            allOutputsUsedInCommonConcat = false;
            break;
          }
          usedInCommonConcat = true;
        } else {
          allOutputsUsedInCommonConcat = false;
          break;
        }
      }
      if (!usedInCommonConcat || !allOutputsUsedInCommonConcat) {
        allOutputsUsedInCommonConcat = false;
        break;
      }
    }

    if (allOutputsUsedInCommonConcat && commonConcatOp &&
        commonConcatOp.getAxis() == 1) {
      rewriter.replaceOp(commonConcatOp, newConv);
    } else {
      SmallVector<int64_t> splitSizesVec;
      for (auto conv : parallelConvs) {
        int64_t channels = mlir::cast<ShapedType>(conv.getResult().getType())
                               .getShape()[concatAxis];
        splitSizesVec.push_back(channels);
      }

      ValueRange splitResults = onnx_mlir::emitSplitByChannels(
          rewriter, loc, newConv.getResult(), splitSizesVec, concatAxis);
      for (size_t i = 0; i < parallelConvs.size(); ++i) {
        rewriter.replaceAllOpUsesWith(parallelConvs[i], splitResults[i]);
      }
      // Sort the block topological, as the operations after the split may be
      // in the wrong place otherwise
      mlir::sortTopologically(newConv->getBlock());
    }
    for (auto conv : parallelConvs) {
      rewriter.eraseOp(conv);
    }

    return success();
  }

  static bool areCompatible(ONNXConvOp a, ONNXConvOp b) {
    if (a.getAutoPad() != b.getAutoPad() ||
        a.getDilations() != b.getDilations() || a.getGroup() != b.getGroup() ||
        a.getKernelShape() != b.getKernelShape() ||
        a.getPads() != b.getPads() || a.getStrides() != b.getStrides())
      return false;

    auto shapeA = mlir::cast<ShapedType>(a.getW().getType()).getShape();
    auto shapeB = mlir::cast<ShapedType>(b.getW().getType()).getShape();
    if (shapeA != shapeB)
      return false;

    bool hasBiasA = !mlir::isa<NoneType>(a.getB().getType());
    bool hasBiasB = !mlir::isa<NoneType>(b.getB().getType());
    if (hasBiasA != hasBiasB)
      return false;

    if (hasBiasA) {
      auto biasShapeA = mlir::cast<ShapedType>(a.getB().getType()).getShape();
      auto biasShapeB = mlir::cast<ShapedType>(b.getB().getType()).getShape();
      if (biasShapeA != biasShapeB)
        return false;
    }
    return true;
  }
};

//===----------------------------------------------------------------------===//
// RecomposeRotaryEmbeddingPattern
//
// Match the LlamaRotaryEmbedding RoPE pattern rooted at the
// final `onnx.Add`:
//
//   half_lo = onnx.Slice(patches, axes=[-1], starts=[0],   ends=[d/2])
//   half_hi = onnx.Slice(patches, axes=[-1], starts=[d/2], ends=[d])
//   neg     = onnx.Neg(half_hi)
//   rot     = onnx.Concat(neg, half_lo, axis=-1)
//   cos_full = onnx.Constant(...)
//   sin_full = onnx.Constant(...)
//   m_rot   = onnx.Mul(rot,    sin_full)
//   m_data  = onnx.Mul(patches, cos_full)
//   add     = onnx.Add(m_data, m_rot)
//
// and rewrite it to a single onnx.RotaryEmbedding(interleaved=0). Cos/sin
// constants must satisfy the duplicate-half property along the last axis
// (cos[..,:d/2] == cos[..,d/2:]); they are halved and squeezed to the rank-3
// shape the op expects. For 4D inputs whose layout is [B,S,N,D] the pattern
// emits a transpose pair around the op so the op sees its required [B,N,S,D].
//
//===----------------------------------------------------------------------===//

[[nodiscard]] bool hasRopeFloatElementType(mlir::Type type) {
  return mlir::isa<mlir::Float32Type, mlir::Float16Type, mlir::BFloat16Type>(
      getElementTypeOrSelf(type));
}

// Verify the duplicate-half-along-last-axis invariant
// (`src[..,:d/2] == src[..,d/2:]`) and produce the halved+reshaped constant
// `[batch, seq, lastDim/2]` in a single pass over the source. Returns
// `failure()` if the two halves disagree at any element.
//
// Caller guarantees that `srcShape.back()` is the (even) `lastDim`, that
// `batch * seq * (lastDim/2)` equals the source's halved element count, and
// that squeezing-out broadcast-1 dims preserves the seq order. The element
// type must be one of f32/f16/bf16 (matcher precondition).
mlir::FailureOr<mlir::DenseElementsAttr> checkAndHalveLastAxis(
    mlir::ElementsAttr src, llvm::ArrayRef<int64_t> srcShape, int64_t batch,
    int64_t seq, mlir::Type elementType) {
  assert(!srcShape.empty() && "expected a shaped RoPE constant");
  const int64_t lastDim = srcShape.back();
  assert(lastDim % 2 == 0 && "expected an even RoPE last dimension");
  const int64_t halfDim = lastDim / 2;
  const int64_t total = src.getNumElements();
  assert(batch * seq * halfDim == total / 2 &&
         "halved RoPE constant shape must match target shape");
  assert(hasRopeFloatElementType(elementType) &&
         "expected a supported RoPE float element type");
  auto outType =
      mlir::RankedTensorType::get({batch, seq, halfDim}, elementType);

  if (src.isSplat())
    return mlir::DenseElementsAttr::get(
        outType, src.getSplatValue<llvm::APFloat>());

  if (total % lastDim != 0)
    return mlir::failure();
  const int64_t numStripes = total / lastDim;

  auto values = src.getValues<llvm::APFloat>();
  auto stripeBegin = values.begin();
  llvm::SmallVector<llvm::APFloat> outValues;
  outValues.reserve(numStripes * halfDim);
  for (int64_t s = 0; s < numStripes; ++s) {
    auto loIt = stripeBegin;
    auto hiIt = std::next(stripeBegin, halfDim);
    for (int64_t i = 0; i < halfDim; ++i, ++loIt, ++hiIt) {
      llvm::APFloat lo = *loIt;
      if (!lo.bitwiseIsEqual(*hiIt))
        return mlir::failure();
      outValues.push_back(lo);
    }
    std::advance(stripeBegin, lastDim);
  }
  return mlir::DenseElementsAttr::get(
      outType, llvm::ArrayRef<llvm::APFloat>(outValues));
}

// Returns the index of the unique non-broadcast-1 axis among the leading
// axes (i.e. excluding the last). Fails if there is no such axis or more
// than one.
mlir::FailureOr<int64_t> uniqueNonBroadcastLeadingAxis(
    llvm::ArrayRef<int64_t> shape) {
  std::optional<int64_t> found;
  for (const auto [i, dim] : llvm::enumerate(shape.drop_back())) {
    if (dim == 1)
      continue;
    if (found)
      return mlir::failure();
    found = i;
  }
  if (!found)
    return mlir::failure();
  return *found;
}

// Find the unique non-broadcast-1 axis (other than the last) common to both
// cos and sin shapes. This is the seq axis in HF-style RoPE, where cos/sin
// are broadcast over batch and num_heads but vary along seq. Returns the
// axis index, or failure if cos and sin disagree on its position/size, if
// either has more than one such axis, or if neither has any.
mlir::FailureOr<int64_t> findSeqAxis(
    llvm::ArrayRef<int64_t> cosShape, llvm::ArrayRef<int64_t> sinShape) {
  if (cosShape.size() != sinShape.size() || cosShape.size() < 2)
    return mlir::failure();
  const auto cosSeqAxis = uniqueNonBroadcastLeadingAxis(cosShape);
  const auto sinSeqAxis = uniqueNonBroadcastLeadingAxis(sinShape);
  if (mlir::failed(cosSeqAxis) || mlir::failed(sinSeqAxis))
    return mlir::failure();
  if (*cosSeqAxis != *sinSeqAxis ||
      cosShape[*cosSeqAxis] != sinShape[*sinSeqAxis])
    return mlir::failure();
  return *cosSeqAxis;
}

struct RecomposeRotaryEmbeddingPattern
    : public mlir::OpRewritePattern<mlir::ONNXAddOp> {
  using mlir::OpRewritePattern<mlir::ONNXAddOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::ONNXAddOp addOp, mlir::PatternRewriter &rewriter) const final {
    using namespace mlir;

    if (!hasRopeFloatElementType(addOp.getResult().getType()))
      return rewriter.notifyMatchFailure(
          addOp, "unsupported element type for RoPE recompose");
    const Type elemType = getElementTypeOrSelf(addOp.getType());

    // Both Add operands must be Mul ops, both single-use.
    auto mul0 = addOp.getA().getDefiningOp<ONNXMulOp>();
    auto mul1 = addOp.getB().getDefiningOp<ONNXMulOp>();
    if (!mul0 || !mul1)
      return rewriter.notifyMatchFailure(addOp, "Add operands are not Muls");
    if (!mul0->hasOneUse() || !mul1->hasOneUse())
      return rewriter.notifyMatchFailure(addOp, "Mul operands have other uses");

    // Assume canonicalization has been run, so the constant operand is on
    // the RHS.
    const auto pickMulOperands = [](ONNXMulOp mul, Value &nonConst,
                                     Value &constVal) -> LogicalResult {
      Value a = mul.getA();
      Value b = mul.getB();
      if (!onnx_mlir::isDenseONNXConstant(b) ||
          onnx_mlir::isDenseONNXConstant(a))
        return failure();
      nonConst = a;
      constVal = b;
      return success();
    };

    Value nc0, c0, nc1, c1;
    if (failed(pickMulOperands(mul0, nc0, c0)) ||
        failed(pickMulOperands(mul1, nc1, c1)))
      return rewriter.notifyMatchFailure(
          addOp, "Mul is not in canonical (data, const) form");

    // Identify which non-constant operand is the rotate_half concat output.
    // The other must be `patches`.
    const auto isConcat = [](Value v) -> bool {
      return v.getDefiningOp<ONNXConcatOp>();
    };
    Value patches, rotConcatVal, cosFull, sinFull;
    ONNXMulOp mDataOp, mRotOp;
    if (isConcat(nc0) && !isConcat(nc1)) {
      rotConcatVal = nc0;
      sinFull = c0;
      mRotOp = mul0;
      patches = nc1;
      cosFull = c1;
      mDataOp = mul1;
    } else if (!isConcat(nc0) && isConcat(nc1)) {
      rotConcatVal = nc1;
      sinFull = c1;
      mRotOp = mul1;
      patches = nc0;
      cosFull = c0;
      mDataOp = mul0;
    } else {
      return rewriter.notifyMatchFailure(
          addOp, "exactly one Mul must consume a Concat (rotate_half)");
    }

    // Verify the rotate_half pattern.
    auto rotConcat = rotConcatVal.getDefiningOp<ONNXConcatOp>();
    if (!rotConcat || !rotConcat->hasOneUse())
      return rewriter.notifyMatchFailure(addOp, "rot concat invalid");
    if (rotConcat.getInputs().size() != 2)
      return rewriter.notifyMatchFailure(addOp, "rot concat is not 2-arm");
    auto patchesType = dyn_cast<RankedTensorType>(patches.getType());
    if (!patchesType || !patchesType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          addOp, "patches must have static ranked shape");
    const int64_t rank = patchesType.getRank();
    if (rank != 4)
      return rewriter.notifyMatchFailure(
          addOp, "only rank-4 patches supported for now");
    const int64_t lastAxis = rank - 1;
    int64_t concatAxis = rotConcat.getAxis();
    if (concatAxis < 0)
      concatAxis += rank;
    if (concatAxis != lastAxis)
      return rewriter.notifyMatchFailure(
          addOp, "rot concat axis must be the last axis");

    // The first operand must be Neg(half_hi); the second must be half_lo.
    auto negOp = rotConcat.getInputs()[0].getDefiningOp<ONNXNegOp>();
    if (!negOp || !negOp->hasOneUse())
      return rewriter.notifyMatchFailure(
          addOp, "first concat arm must be Neg(half_hi)");
    auto halfHi = negOp.getX().getDefiningOp<ONNXSliceOp>();
    auto halfLo = rotConcat.getInputs()[1].getDefiningOp<ONNXSliceOp>();
    if (!halfHi || !halfLo || !halfHi->hasOneUse() || !halfLo->hasOneUse())
      return rewriter.notifyMatchFailure(
          addOp, "rotate_half slices must exist and be single-use");
    if (halfHi.getData() != patches || halfLo.getData() != patches)
      return rewriter.notifyMatchFailure(
          addOp, "rotate_half slices must read from patches");

    for (Value v : {patches, cosFull, sinFull, halfHi.getResult(),
             halfLo.getResult(), negOp.getResult(), rotConcatVal,
             mDataOp.getResult(), mRotOp.getResult()})
      if (!hasRopeFloatElementType(v.getType()))
        return rewriter.notifyMatchFailure(addOp,
            "value in matched subgraph has non-whitelisted element type "
            "(e.g. quantized or integer)");

    // Verify slice axes/starts/ends/steps partition the last axis in half,
    // with the negated slice covering the high half (HF order).
    int64_t hiAxis, hiStart, hiEnd, hiStep;
    int64_t loAxis, loStart, loEnd, loStep;
    if (!onnx_mlir::extractSlice1DConst(
            halfHi, hiAxis, hiStart, hiEnd, hiStep) ||
        !onnx_mlir::extractSlice1DConst(halfLo, loAxis, loStart, loEnd, loStep))
      return rewriter.notifyMatchFailure(
          addOp, "slice operands are not single-axis i64 constants");
    if (hiAxis != lastAxis || loAxis != lastAxis)
      return rewriter.notifyMatchFailure(
          addOp, "rotate_half slices must operate on the last axis");
    if (hiStep != 1 || loStep != 1)
      return rewriter.notifyMatchFailure(addOp, "slice steps must be 1");
    const int64_t d = patchesType.getShape()[lastAxis];
    if (d % 2 != 0)
      return rewriter.notifyMatchFailure(addOp, "head_size must be even");
    const int64_t halfD = d / 2;

    if (loStart != 0 || loEnd != halfD)
      return rewriter.notifyMatchFailure(
          addOp, "low-half slice must be [0, d/2)");
    if (hiStart != halfD || hiEnd != d)
      return rewriter.notifyMatchFailure(
          addOp, "high-half slice must be [d/2, d)");

    // cos/sin constants: last axis equals d, broadcast-1
    // pattern compatible with patches.
    auto cosConst = cosFull.getDefiningOp<ONNXConstantOp>();
    auto sinConst = sinFull.getDefiningOp<ONNXConstantOp>();
    if (!cosConst || !sinConst)
      return rewriter.notifyMatchFailure(addOp, "cos/sin must be constants");
    auto cosType = dyn_cast<RankedTensorType>(cosFull.getType());
    auto sinType = dyn_cast<RankedTensorType>(sinFull.getType());
    if (!cosType || !sinType || !cosType.hasStaticShape() ||
        !sinType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          addOp, "cos/sin must have static ranked shape");
    auto cosShape = cosType.getShape();
    auto sinShape = sinType.getShape();
    if (static_cast<int64_t>(cosShape.size()) != rank ||
        static_cast<int64_t>(sinShape.size()) != rank)
      return rewriter.notifyMatchFailure(
          addOp, "cos/sin rank must match patches rank");
    if (cosShape.back() != d || sinShape.back() != d)
      return rewriter.notifyMatchFailure(
          addOp, "cos/sin last axis must equal d");

    auto cosAttr = dyn_cast<ElementsAttr>(cosConst.getValueAttr());
    auto sinAttr = dyn_cast<ElementsAttr>(sinConst.getValueAttr());
    if (!cosAttr || !sinAttr)
      return rewriter.notifyMatchFailure(
          addOp, "cos/sin must carry an ElementsAttr");

    // Layout classification: find the seq axis from cos/sin and determine
    // whether patches is [B, N, S, D] (Q-side, no transpose) or [B, S, N,
    // D] (K-side, transpose pair).
    const auto seqAxisOr = findSeqAxis(cosShape, sinShape);
    if (failed(seqAxisOr))
      return rewriter.notifyMatchFailure(
          addOp, "cannot identify seq axis from cos/sin shape");
    const int64_t seqLen = cosShape[*seqAxisOr];
    if (patchesType.getShape()[*seqAxisOr] != seqLen)
      return rewriter.notifyMatchFailure(
          addOp, "patches seq dim does not match cos/sin");
    bool kSide;
    if (*seqAxisOr == 2) {
      kSide = false; // Q-side: [B, N, S, D]
    } else if (*seqAxisOr == 1) {
      kSide = true; // K-side: [B, S, N, D]
    } else {
      return rewriter.notifyMatchFailure(
          addOp, "patches seq dim does not match cos/sin");
    }

    // Materialize the halved+squeezed cos/sin constants as rank-3
    // [1, seqLen, d/2] in a single pass. The helper also enforces the
    // duplicate-half-along-last-axis invariant
    if (cosShape[0] != 1 || sinShape[0] != 1)
      return rewriter.notifyMatchFailure(
          addOp, "cos/sin must broadcast on the batch axis");
    const auto cosHalfOr =
        checkAndHalveLastAxis(cosAttr, cosShape, 1, seqLen, elemType);
    const auto sinHalfOr =
        checkAndHalveLastAxis(sinAttr, sinShape, 1, seqLen, elemType);
    if (failed(cosHalfOr) || failed(sinHalfOr))
      return rewriter.notifyMatchFailure(
          addOp, "cos/sin tables are not duplicate-half (non-HF RoPE variant)");
    DenseElementsAttr cosHalf = *cosHalfOr;
    DenseElementsAttr sinHalf = *sinHalfOr;

    // Build the new IR.
    Location loc = FusedLoc::get(rewriter.getContext(),
        {addOp.getLoc(), mDataOp.getLoc(), mRotOp.getLoc(), rotConcat.getLoc(),
            negOp.getLoc(), halfHi.getLoc(), halfLo.getLoc()});
    onnx_mlir::MultiDialectBuilder<onnx_mlir::OnnxBuilder> create(
        rewriter, loc);

    Value ropeInput = patches;
    int64_t numHeads = patchesType.getShape()[1];
    Type ropeResultType = addOp.getType();
    if (kSide) {
      // K-side: insert Transpose(perm=[0,2,1,3]) to bring [B,S,N,D] ->
      // [B,N,S,D].
      llvm::SmallVector<int64_t, 4> permVec{0, 2, 1, 3};
      auto pShape = patchesType.getShape();
      auto preTransposeType = RankedTensorType::get(
          {pShape[0], pShape[2], pShape[1], pShape[3]}, elemType);
      ropeInput = create.onnx.transpose(
          preTransposeType, patches, rewriter.getI64ArrayAttr(permVec));
      numHeads = patchesType.getShape()[2];
      ropeResultType = preTransposeType;
    }

    Value cosVal = create.onnx.constant(cosHalf);
    Value sinVal = create.onnx.constant(sinHalf);
    Value none = create.onnx.none();

    auto ropeOp = ONNXRotaryEmbeddingOp::create(rewriter, loc,
        TypeRange{ropeResultType}, ValueRange{ropeInput, cosVal, sinVal, none});
    auto si64 = rewriter.getIntegerType(64, /*isSigned=*/true);
    ropeOp.setInterleavedAttr(IntegerAttr::get(si64, 0));
    ropeOp.setNumHeadsAttr(IntegerAttr::get(si64, numHeads));
    ropeOp.setRotaryEmbeddingDimAttr(IntegerAttr::get(si64, 0));

    Value finalVal = ropeOp.getResult();
    if (kSide) {
      llvm::SmallVector<int64_t, 4> permVec{0, 2, 1, 3};
      finalVal = create.onnx.transpose(
          addOp.getType(), finalVal, rewriter.getI64ArrayAttr(permVec));
    }

    rewriter.replaceOp(addOp, finalVal);
    return success();
  }
};

// Map the legacy ONNX Resize coordinate_transformation_mode
// "tf_half_pixel_for_nn" to "asymmetric" when the resampling is
// nearest-neighbour with floor rounding and an integer upsampling scale on
// every axis.
//
// Exactness: tf_half_pixel_for_nn maps x_orig = (x_out + 0.5) / s, whereas
// asymmetric maps x_orig = x_out / s. With mode=nearest and nearest_mode=floor
// the sampled index is floor(x_orig). For an integer scale s >= 1,
// floor((x_out + 0.5)/s) == floor(x_out/s): the fractional part of x_out/s is
// (x_out mod s)/s <= (s-1)/s, and adding 0.5/s keeps it strictly below 1, so
// the floor never changes. The equivalence does NOT hold for linear/cubic
// modes, non-integer scales, or any *rounding* nearest_mode -- including
// round_prefer_floor, which breaks on ties (at s=2, x_out=1 rounds
// tf 0.75 -> 1 but asym 0.5 -> 0). Only nearest_mode == "floor" is exact, so
// the guard is kept strict.
//
// Important: `s` is the scale used by the coordinate transform. When an
// explicit `scales` input is present that value is authoritative and may
// disagree with the shape ratio (e.g. in=4, scale=2.1, out=8: shapes look
// like 2x but floor((2+0.5)/2.1)=1 != floor(2/2.1)=0). Only fall back to the
// static shape ratio on the `sizes` path where scales is absent.
struct RecomposeTfHalfPixelForNnResize : public OpRewritePattern<ONNXResizeOp> {
  using OpRewritePattern<ONNXResizeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXResizeOp op, PatternRewriter &rewriter) const final {

    if (op.getCoordinateTransformationMode() != "tf_half_pixel_for_nn")
      return rewriter.notifyMatchFailure(op, "not tf_half_pixel_for_nn");

    op->emitWarning("'tf_half_pixel_for_nn' is only supported in opset 11.");

    if (op.getMode() != "nearest")
      return rewriter.notifyMatchFailure(
          op, "tf_half_pixel_for_nn->asymmetric is only exact for nearest");

    if (op.getNearestMode() != "floor")
      return rewriter.notifyMatchFailure(op,
          "tf_half_pixel_for_nn->asymmetric is only exact for "
          "nearest_mode=floor (rounding modes break on ties)");

    // Prefer an explicit `scales` input when present -- that is what the
    // coordinate transform divides by. Fall back to the static shape ratio
    // only when scales is absent (the `sizes` path).
    Value scalesVal = op.getScales();
    const bool hasScales = !onnx_mlir::isNoneValue(scalesVal);

    if (hasScales) {
      if (!onnx_mlir::isDenseONNXConstant(scalesVal))
        return rewriter.notifyMatchFailure(
            op, "non-constant scales; cannot verify integer scale");
      ElementsAttr scalesAttr =
          onnx_mlir::getElementAttributeFromONNXValue(scalesVal);
      if (!scalesAttr)
        return rewriter.notifyMatchFailure(op, "cannot read scales constant");
      for (APFloat sAP : scalesAttr.getValues<APFloat>()) {
        double s = sAP.convertToDouble();
        if (!(s >= 1.0) || std::floor(s) != s)
          return rewriter.notifyMatchFailure(
              op, "resize scale must be an integer >= 1 on every axis");
      }
    } else {
      auto inTy = dyn_cast<RankedTensorType>(op.getX().getType());
      auto outTy = dyn_cast<RankedTensorType>(op.getResult().getType());
      if (!inTy || !outTy || !inTy.hasStaticShape() ||
          !outTy.hasStaticShape() || inTy.getRank() != outTy.getRank())
        return rewriter.notifyMatchFailure(
            op, "static, equal-rank input/output shapes required");

      for (auto [inDim, outDim] :
          llvm::zip_equal(inTy.getShape(), outTy.getShape())) {
        if (inDim <= 0 || outDim < inDim || (outDim % inDim) != 0)
          return rewriter.notifyMatchFailure(
              op, "resize scale must be an integer >= 1 on every axis");
      }
    }

    rewriter.modifyOpInPlace(
        op, [&] { op.setCoordinateTransformationMode("asymmetric"); });
    return success();
  }
};

struct RecomposeONNXToONNXPass
    : public onnx_mlir::impl::RecomposeONNXToONNXPassBase<
          RecomposeONNXToONNXPass> {
  using Base::Base;
  void runOnOperation() final;
};

void RecomposeONNXToONNXPass::runOnOperation() {
  func::FuncOp function = getOperation();
  MLIRContext *context = &getContext();

  RewritePatternSet patterns(context);
  onnx_mlir::getRecomposeONNXToONNXPatterns(patterns,
      enableRotaryEmbeddingRecompose, enableReduceL2Recompositions,
      enableDepthToSpaceDecompose, enableReluHardSigmoidRecomposition,
      enableInitializerBackedHardSwish);

  if (failed(onnx_mlir::applyPatternsOutsideDeferredFoldable(
          function, std::move(patterns), {})))
    signalPassFailure();
}

} // namespace

void onnx_mlir::getRecomposeONNXToONNXPatterns(
    mlir::RewritePatternSet &patterns, bool enableRotaryEmbeddingRecompose,
    bool enableReduceL2Recompositions, bool enableDepthToSpaceDecompose,
    bool enableReluHardSigmoidRecomposition,
    bool enableInitializerBackedHardSwish) {
  MLIRContext *context = patterns.getContext();
  patterns.insert<RecomposeTfHalfPixelForNnResize>(context);
  patterns.insert<RecomposeHardSwishFromMulPattern>(
      context, enableInitializerBackedHardSwish);
  patterns.insert<RecomposeMishFromMulPattern>(context);
  patterns.insert<RecomposeHardSigmoidFromMulClipPattern>(context);
  patterns.insert<RecomposeHardSigmoidFromReluPattern>(
      context, enableReluHardSigmoidRecomposition);
  patterns.insert<RecomposeHardSigmoidFromClipMulPattern>(context);
  patterns.insert<RecomposeGeluFromMulPattern>(context);
  patterns.insert<RecomposeSoftmaxFromDivPattern>(context);
  patterns.insert<RecomposeLayerNormFromDivPattern<ONNXDivOp, false>>(context);
  patterns.insert<RecomposeLayerNormFromDivPattern<ONNXMulOp, false>>(context);
  patterns.insert<RecomposeLayerNormFromDivPattern<ONNXPowOp, false>>(context);
  patterns.insert<RecomposeLayerNormFromDivPattern<ONNXDivOp, true>>(context);
  patterns.insert<RecomposeLayerNormFromDivPattern<ONNXMulOp, true>>(context);
  patterns.insert<RecomposeLayerNormFromDivPattern<ONNXPowOp, true>>(context);
  // Skip when DepthToSpace decomposition is active, otherwise the recompose
  // patterns would immediately undo the decompose.
  if (!enableDepthToSpaceDecompose) {
    patterns.insert<RecomposeDepthToSpaceCRD>(context);
    patterns.insert<RecomposeDepthToSpaceDCR>(context);
  }
  if (enableRotaryEmbeddingRecompose)
    patterns.insert<RecomposeRotaryEmbeddingPattern>(context);
  if (enableReduceL2Recompositions) {
    patterns.insert<RecomposeReduceL2FromSqrtPattern>(context);
    patterns.insert<RecomposeReduceL2FromPowPattern>(context);
  }
  // AMD Disabled as downstream has no special support for it
  // patterns.insert<RecomposeQLinearMatMulFromQuantizeLinearPattern>(context);
  // patterns.insert<CombineParallelConv2DPattern>(context);
}
