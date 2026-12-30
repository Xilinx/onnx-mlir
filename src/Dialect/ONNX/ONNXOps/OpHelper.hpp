/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------- OpHelper.hpp - Helper functions for ONNX dialects ---------===//
//
// Copyright 2019-2024 The IBM Research Authors.
//
// =============================================================================
//
// This file contains helper functions for lowering ONNX ops to Krnl Dialect.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_OPS_HELPER_H
#define ONNX_MLIR_OPS_HELPER_H

#include <optional>

#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"

#include "onnx/onnx_pb.h"
#include "src/Dialect/Mlir/DialectBuilder.hpp"
#include "src/Dialect/Mlir/IndexExpr.hpp"
#include "src/Dialect/ONNX/ONNXLayoutHelper.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"
#include "src/Dialect/ONNX/OnnxElementsAttrBuilder.hpp"
#include "src/Support/Diagnostic.hpp"
#include "src/Support/TypeUtilities.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace onnx_mlir {

/// This function returns a location with the corresponding ONNX operator name
/// inside. This is useful when tracing what expanded MLIR instructions
/// correspond to what ONNX operator.
///
template <typename OP_TYPE>
mlir::Location ONNXLoc(mlir::Operation *op);

//===----------------------------------------------------------------------===//
// ONNX Tensor support.

/// Get a ONNX Custom Tensor data layout by StringRef. If layout string is a
/// standard layout or any other unrecognized string, just return false.
bool convertStringToONNXCustomTensorDataLayout(mlir::StringAttr layoutAttr,
    mlir::ONNXTensorEncodingAttr::DataLayout &layout, int64_t &xFactor,
    int64_t &yFactor);

/// Convert a data layout to StringRef, assert on error. Default yFactor value
/// is undef, namely 0.
llvm::StringRef convertONNXTensorDataLayoutToString(
    mlir::ONNXTensorEncodingAttr::DataLayout layout, int64_t xFactor,
    int64_t yFactor = 0);

// Add ONNX tensor encoding to ranked & shaped types. Return type only has the
// encoding if the layout is custom, Currently assert for non ranked/shaped
// type.
mlir::Type convertTensorTypeToTensorTypeWithEncoding(
    const mlir::Type inputType, mlir::Attribute encodingAttr);

/// Return true if the tensor is a ONNX tensor (having ONNXTensorEncodingAttr).
bool isONNXTensor(const mlir::Type type);

/// Get a ONNX tensor encoding attribute from a type.Returns null-attribute for
/// any type without an encoding.
mlir::ONNXTensorEncodingAttr getONNXTensorEncoding(mlir::Type type);

/// Get the layout of a ONNX tensor.
mlir::ONNXTensorEncodingAttr::DataLayout getONNXTensorLayout(mlir::Type type);

// Return true if both types have the same ONNX Tensor Data Layout (does not
// check for dimensions, elementary types...).
bool identicalONNXTensorDataLayout(
    const mlir::Type type1, const mlir::Type type2);

// Return true if the type has a layout associated with convolution
// optimizations.
bool hasConvONNXTensorDataLayout(const mlir::Type type);

// Return true if the type has a layout, and that layout is not STANDARD.
bool hasCustomONNXTensorDataLayout(const mlir::Type type);

/// Return true if two tensors or memrefs have the same rank.
bool sameRank(mlir::Value tensorOrMemref1, mlir::Value tensorOrMemref2);

//===----------------------------------------------------------------------===//
// Identity map

// Identity affine map:
// #map = affine_map<(d0)[] -> d0>
mlir::AffineMap getIdentityDimMap(mlir::Builder &builder);

//===----------------------------------------------------------------------===//
// Support for pool/convolutions

// Pool/conv affine map:
// #map0 = affine_map<(d0)[s0, s1, s2, s3]
//                    -> (d0 + s1 - (s0 - 1) * s3 - 1) floorDiv s2 + 1>
// In the case of `ceilMode = true`:
// #map0 = affine_map<(d0)[s0, s1, s2, s3]
//                    -> (d0 + s1 - (s0 - 1) * s3 - 1) ceilDiv s2 + 1>
// where:
// - d0: input dim
// - s0: kernel
// - s1: pad
// - s2: stride
// - s3: dilation
mlir::AffineMap getConvDimMap(mlir::Builder &builder, bool ceilMode);

/// IndexExprs to compute the start and end indices of the convolution/pooling
/// window.
///
/// The conv/pooling window can be smaller than the kernel when slicing it
/// over the border edges. Thus, we will compute the start and end indices for
/// each window dimension as follows.
///   firstValidH = ceil(float(ptH / dH)) * dH - ptH
///   startH = max(firstValidH, ho * sH - ptH)
///   endH = min(H, ho * sH + (kH - 1) * dH  + 1 - pbH)
///
/// Full conv/pooling window can be reconstructed by:
///   hDim = round(float(endH - startH) / float(dH))
//
/// We also want to compute the relative position of the window w.r.t. the
/// kernel.
///   kernelOffset = min(0, ho * sH - ptH)
///
/// How to derive 'firstValidH':
///   When dilation is non-unit, the first valid pixel to apply conv/pooling
///   on will not be the 0-th pixel, but rather the smallest integer n to make
///   '-pH + n * dH' greater than or equal to 0, where pH and dH are pad
///   and dilation along axis H. We derive what is this smallest n:
///   -pH + n * dH >= 0
///         n * dH >= pH
///              n >= pH/dH
///   thus n = ceil(pH/dH)
///   thus the first valid pixel location is 'ceil(pH / dH) * dH- pH'.
///
/// This function returns {startH, endH, kernelOffset}.
std::vector<onnx_mlir::IndexExpr> getIndexExprsForConvWindow(
    llvm::SmallVectorImpl<onnx_mlir::IndexExpr> &inputExprs, bool ceilMode,
    bool isDilated);

/// The conv/pooling window can be smaller than the kernel when slicing it
/// over the border edges. This function returns an AffineMap to compute the
/// size of one edge of the window.
mlir::AffineMap getWindowAffineMap(
    mlir::Builder &builder, bool ceilMode, bool isDilated);

// Helper functions to get values from attribute arrays.
size_t ArrayAttrSize(mlir::ArrayAttr a);
size_t ArrayAttrSize(std::optional<mlir::ArrayAttr> a);
int64_t ArrayAttrIntVal(mlir::ArrayAttr a, int i);
int64_t ArrayAttrIntVal(std::optional<mlir::ArrayAttr> a, int i);
void ArrayAttrIntVals(mlir::ArrayAttr a, mlir::SmallVectorImpl<int64_t> &i);

/// Resolve channel-first pool padding into [begins..., ends...]. SAME padding
/// requires static spatial dimensions; absent NOTSET pads and VALID use zeros.
mlir::FailureOr<llvm::SmallVector<int64_t>> getPoolExplicitPads(mlir::Value X,
    llvm::StringRef autoPad, std::optional<mlir::ArrayAttr> kernelShape,
    std::optional<mlir::ArrayAttr> pads, std::optional<mlir::ArrayAttr> strides,
    std::optional<mlir::ArrayAttr> dilations);

template <typename PoolOp>
mlir::FailureOr<llvm::SmallVector<int64_t>> getPoolExplicitPads(PoolOp poolOp) {
  return getPoolExplicitPads(poolOp.getX(), poolOp.getAutoPad(),
      poolOp.getKernelShape(), poolOp.getPads(), poolOp.getStrides(),
      poolOp.getDilations());
}

/// Explicit convolution geometry. `strides` and `dilations` hold one entry per
/// spatial dim; `pads` holds two, laid out as
/// [x1_begin, ..., xN_begin, x1_end, ..., xN_end].
struct ConvGeometry {
  llvm::SmallVector<int64_t> strides;
  llvm::SmallVector<int64_t> dilations;
  llvm::SmallVector<int64_t> pads;
};

/// Get the geometry of `convOp`, substituting the ONNX defaults for
/// absent attributes and resolving auto_pad into explicit pads.
mlir::FailureOr<ConvGeometry> getConvGeometry(mlir::ONNXConvOp convOp);

/// Explicit transposed-convolution geometry, including the kernel dimensions
/// and the extra output padding on each spatial axis.
struct ConvTransposeGeometry : ConvGeometry {
  llvm::SmallVector<int64_t> kernelShape;
  llvm::SmallVector<int64_t> outputPadding;
};

/// Resolve ONNX transposed-convolution defaults, auto_pad, and output_shape.
/// Fails when kernel dimensions or padding cannot be represented as constants.
mlir::FailureOr<ConvTransposeGeometry> getConvTransposeGeometry(
    mlir::ONNXConvTransposeOp convOp);

mlir::ElementsAttr getElementAttributeFromONNXValue(mlir::Value value);

// Get a ElementsAttr from a value that is defined by a ConstantLike op that
// folds to an ElementsAttr
mlir::ElementsAttr getElementAttributeFromConstLikeValue(mlir::Value value);

// Returns Dense- or DisposableElementsAttr of any ConstantLike producer,
// or nullptr if the value is not a dense/disposable constant.
mlir::ElementsAttr getDenseOrDisposableConstLikeElements(mlir::Value value);

[[nodiscard]] bool isConstLikeValue(mlir::Value value);

[[nodiscard]] bool isConstLikeOperation(mlir::Operation *op);

// Return true when `value`'s direct producer has the ConstantLike trait or its
// DeferredConstantOpInterface reports this result as a deferred constant.
[[nodiscard]] bool isConstantOrDeferredValue(mlir::Value value);

// Also recognizes explicit dequantization when each operand is available.
[[nodiscard]] bool isConstantFoldable(mlir::Value value);

// Same as isConstantFoldable, except that it returns false when dequantization
// produces `value` directly or produces the value yielded for that result of
// a DeferredFoldable op.
//
// FIXME: Algebraic rewrites should treat DQ(constant) as foldable. This
// exception preserves their existing behavior for backward compatibility.
[[nodiscard]] bool isConstantFoldableExceptDequant(mlir::Value value);

// Inspect or peel the terminal operation for one selected deferred result.
// Peeling retains other results and exposes computed body-local operands as
// results of the remaining deferred expression. ConstantLike operands are
// cloned outside; captures are used directly.
// Place the peeled operation before its earliest user in the parent block.
[[nodiscard]] bool canPeelDeferredFoldableExpression(mlir::Value selected);
mlir::FailureOr<mlir::Operation *> peelDeferredFoldableExpression(
    mlir::Value selected, mlir::RewriterBase &rewriter);

// Overloads for a DeferredFoldable operation with exactly one result.
[[nodiscard]] bool canPeelDeferredFoldableExpression(
    mlir::ONNXDeferredFoldableOp deferred);
mlir::FailureOr<mlir::Operation *> peelDeferredFoldableExpression(
    mlir::ONNXDeferredFoldableOp deferred, mlir::RewriterBase &rewriter);

// Move a complete deferred expression back into its parent block, mapping its
// body arguments to its captures. Return the inlined operations in program
// order, or an empty list when the body only forwards captures.
mlir::FailureOr<llvm::SmallVector<mlir::Operation *>>
inlineDeferredFoldableExpression(
    mlir::ONNXDeferredFoldableOp deferred, mlir::RewriterBase &rewriter);

bool compareValueFromElementAttribute(
    mlir::ElementsAttr &attr1, mlir::ElementsAttr &attr2);

mlir::ONNXConstantOp getONNXConstantOp(mlir::Value value);

// Obtain an array of int64_t values stored in an ONNX Constant integer tensor
// and append it to the given SmallVector iRes. Accepts any integer element
// type. Return true if successfully obtaining the array. Otherwise, false.
bool getI64ValuesFromONNXConstantOp(
    mlir::Value val, mlir::SmallVectorImpl<int64_t> &iRes);

// Append integer values from any dense or disposable ConstantLike producer.
// Return false if the value is not a supported constant integer tensor.
bool getI64ValuesFromConstLike(
    mlir::Value val, mlir::SmallVectorImpl<int64_t> &iRes);

// Reads the integer values of any ConstantLike producer as int64_t, returning
// an empty vector when the value is not a constant integer tensor.
mlir::SmallVector<int64_t> valToVector(mlir::Value val);

// Classifies operands that carry scalar axis or axes values. UnsqueezeAxes is
// distinct because negative insertion axes are normalized against output rank.
enum class ONNXAxisOperandKind { None, Scalar, Axes, UnsqueezeAxes };
enum class ONNXAxisValueSource { Attribute, Operand };
enum class ONNXAxisRankKind {
  None,
  FirstOperand,
  FirstOperandMinusOne,
  FirstOperandPlusOne,
  ConcatFromSequence,
  UnsqueezeOutput
};

struct ONNXAxisValueSpec {
  ONNXAxisOperandKind kind;
  ONNXAxisValueSource source;
  llvm::StringRef attrName;
  unsigned index;
  bool canCanonicalize;
  ONNXAxisRankKind rankKind;
  bool includeRank;
};

// Returns the known axis/axes attribute or operand for an ONNX op.
std::optional<ONNXAxisValueSpec> getONNXAxisValueSpec(mlir::Operation *op);

// Reads axis values for a spec returned by getONNXAxisValueSpec().
[[nodiscard]] bool getONNXAxisValues(mlir::Operation *op,
    const ONNXAxisValueSpec &spec, mlir::SmallVectorImpl<int64_t> &values);

// Returns the rank used to validate and normalize the axis values for `spec`.
// `axesCount` is only used for Unsqueeze, where axes are normalized against the
// output rank.
[[nodiscard]] std::optional<int64_t> getONNXAxisNormalizationRank(
    mlir::Operation *op, const ONNXAxisValueSpec &spec, int64_t axesCount);

// Normalizes an axis to its non-negative equivalent. Returns std::nullopt when
// the axis is out of range.
[[nodiscard]] std::optional<int64_t> normalizeONNXAxisValue(
    int64_t axis, int64_t rank, bool includeRank = false);

// Normalizes a list of axes. The returned bool indicates whether any value
// changed; failure means one of the axes was out of range.
[[nodiscard]] mlir::FailureOr<bool> normalizeONNXAxisValues(
    llvm::ArrayRef<int64_t> axes, int64_t rank, bool includeRank,
    mlir::SmallVectorImpl<int64_t> &normalized);

// Returns the ranked broadcast operands of a multi-input elementwise op.
// An empty result indicates that the op has fewer than two such operands or
// that their ranks are unknown.
llvm::SmallVector<mlir::OpOperand *> getRankedElementwiseBroadcastOperands(
    mlir::Operation *op);

// Returns true if the op carries any known negative axis value.
[[nodiscard]] bool hasNegativeONNXAxisValue(mlir::Operation *op);

// Read a single-element i64 ONNX constant `v` into `out`. Returns false if
// the value is not a 1-element i64 constant.
[[nodiscard]] bool extractI64Scalar(mlir::Value v, int64_t &out);

// Destructure a single-axis onnx.Slice into (axis, start, end, step). Returns
// false if any of starts/ends/axes/steps is not a single-element i64 constant
// or if axes/steps were NoneType.
[[nodiscard]] bool extractSlice1DConst(mlir::ONNXSliceOp sliceOp, int64_t &axis,
    int64_t &start, int64_t &end, int64_t &step);

// Test if the value is none. Since none is a unit value it never makes a
// difference whether it's a constant (the result of ONNXNoneOp) or the
// optional result of some other op (e.g. ONNXDropoutOp mask result).
// Note: It's ok to inline the isa<NoneType> test and not call this function.
inline bool isNoneValue(mlir::Value value);

/// Flatten a multi-dimensional index into a linear (row-major) offset.
/// Given a tensor `shape` and a same-rank `index`, returns the position of that
/// element in row-major (C-contiguous) memory, i.e.
/// `((index[0] * shape[1] + index[1]) * shape[2] + ...)`.
/// This is the inverse of `offsetToIndex`.
/// Example: shape = [2, 3, 4], index = [1, 2, 3] -> ((1*3 + 2)*4 + 3) = 23.
int64_t indexToOffset(
    llvm::ArrayRef<int64_t> shape, llvm::ArrayRef<int64_t> index);

/// Expand a linear (row-major) offset into a multi-dimensional index.
/// Given a tensor `shape` and a flat `offset`, returns the coordinates of that
/// element under row-major (C-contiguous) layout. The result has the same rank
/// as `shape`. This is the inverse of `indexToOffset`.
/// Example: shape = [2, 3, 4], offset = 23 -> [1, 2, 3].
llvm::SmallVector<int64_t> offsetToIndex(
    llvm::ArrayRef<int64_t> shape, int64_t offset);

//===----------------------------------------------------------------------===//
// Support for BatchNorm

mlir::ONNXConstantOp createConstantOp(mlir::PatternRewriter &rewriter,
    mlir::Location loc, mlir::ArrayAttr values);

//===----------------------------------------------------------------------===//
// Support for transpose patterns.
//===----------------------------------------------------------------------===//

/// Compute the combined permute pattern from a pair of permute patterns.
mlir::ArrayAttr CombinedTransposePattern(mlir::PatternRewriter &rewriter,
    mlir::ArrayAttr firstPermAttr, mlir::ArrayAttr secondPermAttr);

/// Test if the permute pattern correspond to an identity pattern.
/// Identity patterns are {0, 1, 2, ... , rank -1}.
bool IsIdentityPermuteVector(mlir::ArrayAttr permAttr);

/// Test if the value has the specified constant shape
bool HasSpecifiedConstantShape(mlir::Value value, mlir::Value shape);

/// Test if a value is a scalar constant tensor or not, i.e. tensor<dtype> or
/// tensor<1xdtype>.
bool isScalarConstantTensor(mlir::Value v);

/// Test if 'val' has shape and rank or not.
bool hasShapeAndRank(mlir::Value val);
bool hasShapeAndRank(mlir::Operation *op);

/// Returns true if `op` is in a quantization domain — i.e. either `result`
/// already has a `!quant.uniform<...>` element type, or at least one of
/// `op`'s operands does. Shape inference uses this to decide whether to
/// preserve the result's element type verbatim (so an operand's quant type
/// cannot leak onto a non-quant result, and vice versa) instead of copying
/// the operand's element type onto the result.
bool isInQuantizedDomain(mlir::Operation *op, mlir::Value result);

/// Test if a value has only one use except ONNXDimOp.
bool hasOneUseExceptDimOp(mlir::Value val);

//===----------------------------------------------------------------------===//
// Support for Rewrite.
//===----------------------------------------------------------------------===//

// Create a (rank 1) DenseElementsAttr from a float attribute.
mlir::DenseElementsAttr createDenseElementsAttrFromFloatAttr(
    mlir::PatternRewriter &rewriter, mlir::Type elementType,
    mlir::FloatAttr attr);

mlir::ONNXCastOp castTo(mlir::PatternRewriter &rewriter, mlir::Value val,
    mlir::Type newElementTy, int64_t saturate);

mlir::Value normalizeConstantOp(
    mlir::PatternRewriter &rewriter, mlir::Value output, mlir::Attribute attr);

// Create a DenseElementsAttr based on the shape of type at the given index.
mlir::DenseElementsAttr createDenseElementsAttrFromShapeAtIndex(
    mlir::PatternRewriter &rewriter, mlir::Value value,
    mlir::IntegerAttr indexAttr);

// Create a DenseElementsAttr based on the size of type.
mlir::DenseElementsAttr createDenseElementsAttrFromSize(
    mlir::PatternRewriter &rewriter, mlir::Value value);

// Create a rank-1 DenseElementsAttr from an existing ArrayAttr.
mlir::DenseElementsAttr createDenseArrayAttr(
    mlir::PatternRewriter &rewriter, mlir::ArrayAttr origAttrs);

// Create an ArrayAttr from a dense ConstantOp
mlir::ArrayAttr createArrayAttrFromConstantOp(mlir::ONNXConstantOp constOp);

// Check whether a value is produced by a dense ONNXConstantOp.
bool isDenseONNXConstant(mlir::Value result);

// Get scalar value when it is a constant. If \p type is a shaped type whose
// element type is `!quant.uniform<...>`, reads storage from \p denseAttr and
// returns the expressed value `(storage - zp) * scale` (dense storage element
// type must match the quant type's storage type).
template <typename RESULT_TYPE>
RESULT_TYPE getScalarValue(mlir::ElementsAttr denseAttr, mlir::Type type);

template <typename RESULT_TYPE>
RESULT_TYPE getScalarValue(mlir::ONNXConstantOp constantOp);

// Read a scalar (single-element) constant Value into a double. getScalarValue
// handles float (incl. f16/bf16) and integer storage. Fails if \p v is
// absent/None or not a single-element constant.
mlir::FailureOr<double> readScalarConstant(mlir::Value v);

/// Return the wide type of a value.
WideNum asWideNum(double n, mlir::Type elemType);

/// Checks whether a constant tensor's elements are all equal to a given scalar.
bool isConstOf(mlir::Value constValue, double n);

/// Returns true when broadcasting `source` against `target` is guaranteed not
/// to change the target shape. This is stricter than being broadcast
/// compatible: a source dim may only be 1 or match the target dim exactly, so
/// e.g. 2x1 against 1x3 is compatible but not shape preserving.
bool isShapePreservingBroadcast(mlir::Value source, mlir::Value target);

/// True if \p attr is non-null and its numeric value differs from \p expected
/// by at most \p epsilon (using \p attr's value converted to double).
bool isFloatAttrApprox(mlir::FloatAttr attr, double expected, double epsilon);

mlir::Type convertONNXTypeToMLIRType(
    mlir::Builder &builder, onnx::TensorProto_DataType onnxType);

/// Whether a linear quantization op with these parameter types and block size
/// uses blocked quantization: nonzero blockSize or scale/zero-point rank > 1.
/// If neither the scale nor the optional zero point rules out a scalar, the op
/// is per-tensor regardless of blockSize.
bool isBlockedLinearQuantization(mlir::ShapedType scaleType, int64_t blockSize,
    mlir::ShapedType zeroPointType = {});

/// Verify scale and optional zero-point shapes for linear quantization ops.
/// Rank-0 and single-element tensors are equivalent scalars. Per-axis
/// parameter lengths must match the input axis. Blocked quantization (see
/// isBlockedLinearQuantization) requires blockSize > 0 and parameter dimensions
/// compatible with the input, with ceil(input / blockSize) along the axis.
mlir::LogicalResult verifyLinearQuantizationParameterShapes(mlir::Operation *op,
    mlir::Value input, mlir::Value scale, mlir::Value zeroPoint, int64_t axis,
    int64_t blockSize);

template <typename OP>
mlir::Type getResultElementTypeFromDtypeWithFallBackToInputType(OP op) {
  assert(op->getNumOperands() == 1 && "Expecting one input operand");
  const auto dtype = op.getDtype();
  if (dtype) {
    auto builder = mlir::OpBuilder(op->getContext());
    return convertONNXTypeToMLIRType(
        builder, static_cast<onnx::TensorProto_DataType>(*dtype));
  }
  return mlir::cast<mlir::ShapedType>(op->getOperand(0).getType())
      .getElementType();
}

template <typename OP>
mlir::LogicalResult verifyElementTypeFromDtypeWithFallBackToInputType(OP op) {
  const auto elementType =
      getResultElementTypeFromDtypeWithFallBackToInputType(op);
  const auto resultType = mlir::cast<mlir::ShapedType>(op.getType());
  auto resultElemType = resultType.getElementType();
  if (resultElemType != elementType) {
    if (auto qType =
            mlir::dyn_cast<mlir::quant::QuantizedType>(resultElemType)) {
      if (qType.getExpressedType() == elementType)
        return mlir::success();
    }
    return op->emitOpError(llvm::formatv(
        "result element type {0} does not match the expected type {1}",
        resultElemType, elementType));
  }
  return mlir::success();
}

template <typename OP>
mlir::Type getResultElementTypeFromDtype(OP op) {
  auto builder = mlir::OpBuilder(op->getContext());
  return convertONNXTypeToMLIRType(
      builder, static_cast<onnx::TensorProto_DataType>(op.getDtype()));
}

template <typename OP>
mlir::LogicalResult verifyElementTypeFromDtype(OP op) {
  const auto elementType = getResultElementTypeFromDtype(op);
  const auto resultType = mlir::cast<mlir::ShapedType>(op.getType());
  if (resultType.getElementType() != elementType) {
    return op->emitOpError(
        llvm::formatv("result element type {0} does not match the dtype {1}",
            resultType.getElementType(), elementType));
  }
  return mlir::success();
}

template <typename OP>
mlir::Type getResultElementTypeFromDtypeDefaultingToF32(OP op) {
  auto builder = mlir::OpBuilder(op->getContext());
  auto dtype = op.getDtype();
  if (!dtype)
    return builder.getF32Type();
  return convertONNXTypeToMLIRType(
      builder, static_cast<onnx::TensorProto_DataType>(*dtype));
}

/// Get the ONNX type corresponding to an MLIR type.
int64_t mlirTypeToOnnxType(mlir::Type elemType);

/// Check if a value is a scalar tensor.
bool isScalarTensor(mlir::Value v);

/// Returns true if QuantizeLinear uses per-tensor (scalar) scale and
/// zero-point.
bool isPerTensorQuant(mlir::ONNXQuantizeLinearOp q);

/// Returns true if DequantizeLinear uses per-tensor (scalar) scale and
/// zero-point.
bool isPerTensorDequant(mlir::ONNXDequantizeLinearOp dq);

class IgnoreDiagnostic {
public:
  IgnoreDiagnostic(mlir::DiagnosticEngine &diagEngine);

  ~IgnoreDiagnostic();

private:
  mlir::DiagnosticEngine &diagEngine;
  mlir::DiagnosticEngine::HandlerID id;
};

bool hasIntegerPowerExponent(mlir::ONNXPowOp *op, int64_t &exponentValue);

//===----------------------------------------------------------------------===//
// Support for dim operations.
//===----------------------------------------------------------------------===//

/// Check the defining operation of a value.
template <typename OP>
bool definedBy(mlir::Value v);

// This is to match if two values A and B are bijectively defined by OP1 and
// OP2. In other words,
// - if A is defined by OP1, then B would be defined by OP2.
// - if A is defined by OP2, then B would be defined by OP1.
//
// In both case, the output has two values,
// - the first one is the value defined by OP1,
// - the second one is the value defined by OP2.
//
// For example, to recognize BOTH A*B+C and C+A*B, where C is defined by
// ONNXConstant
// ```
// %C = onnx.Constant
// %AB = onnx.MatMul(A, B)
// onnx.Add(%AB, %C);
// ```
//
// We can use:
// Value lhs = addOp.getOperation(0);
// Value rhs = addOp.getOperation(1);
// ValueRange matchedValued;
//
// Value AB, C;
// areDefinedBy<ONNXMatMulOp, ONNXConstantOp>(lhs, rhs, AB, C);
//
// Note: The order of A and B are not important, they can be swapped.
template <typename OP1, typename OP2>
bool areDefinedBy(mlir::Value A, mlir::Value B, mlir::Value &matchedOP1,
    mlir::Value &matchedOP2);

// Check if the operation defining `op->operand[matchThisOperandIndex]` matches
// `OP`. If it does, set matchOperand to that operand, and matchOp to that
// defining op. Otherwise, don't change the match values.
// See operandOfOpDefinedBy comments in its implementation for suggested usages.
template <typename OP>
bool operandOfOpDefinedBy(mlir::Operation *&matchOp, mlir::Operation *op,
    mlir::Value &matchOperand, int64_t matchThisOperandIndex = 0);

// Same as above for binary operations, setting matchOperand0 and matchOperand1.
template <typename OP>
bool operandOfOpDefinedBy(mlir::Operation *&matchOp, mlir::Operation *op,
    mlir::Value &matchOperand0, mlir::Value &matchOperand1,
    int64_t matchThisOperandIndex);

// This is to recognize a binary op, e.g. A*B where one of A and B is a constant
// and the other one is defined by OP.
// Note: this function can handle the commutative property of the binary op.
//
// For example, to recognize this pattern:
// %x = "onnx.Tanh"()
// %y = 0.5 * %x    // or %x * 0.5
//
// we call
// ```
//   ONNXTanhOp tanhOp;
//   bool found = matchConstAndOp<ONNXTanhOp>(A, B, 0.5, tanhOp);
// ```
// where `A` and `B` are operands of ONNXMul that produces %y.
template <typename OP>
bool matchConstAndOp(mlir::Value A, mlir::Value B, double cst, OP &op);

// This is to recognize a binary op, e.g. A*B where one of A and B is the given
// value and the other one is defined by OP.
// Note: this function can handle the communitive property of the binary op.
//
// For example, to recognize this pattern where %z is one of the inputs of *,
// and the other input of * is defined by onnx.Tanh:
// %x = "onnx.Tanh"()
// %y = %z * %x    // or %x * %z
//
// we call
// ```
//   Value z;
//   ONNXTanhOp tanhOp;
//   bool found = matchConstAndOp<ONNXTanhOp>(A, B, z, tanhOp);
// ```
// where `A` and `B` are operands of ONNXMul that produces %y.
template <typename OP>
bool matchValueAndOp(
    mlir::Value A, mlir::Value B, mlir::Value matchValue, OP &matchOp);

/// Check if a value is to store dimensions, meaning it is a tensor of one
/// element or concatenation of one-element tensors.
bool areDims(mlir::Value val);

/// Check if a value is defined by Concat to store dimensions.
bool areDimsFromConcat(mlir::Value val);

/// Get all dimensions that are stored by the value.
void getDims(mlir::Value val, llvm::SmallVectorImpl<mlir::Value> &dims);

//===----------------------------------------------------------------------===//
// Support for ReshapeOp.
//===----------------------------------------------------------------------===//

// Return true if reshape does nothing, aka it returns the same as the input.
// Use dimAnalysis if provided.

bool isIdentityReshape(
    mlir::ONNXReshapeOp reshapeOp, const DimAnalysis *dimAnalysis = nullptr);

bool isIdentityReshape(mlir::Value input, mlir::Value output,
    const DimAnalysis *dimAnalysis = nullptr);

/// Returns true if the DequantizeLinear -> QuantizeLinear pair is redundant and
/// can be bypassed. Only per-tensor (scalar scale/zero-point) pairs with an
/// integer storage type are eligible; per-axis/blocked quantization and
/// non-integer storage are never bypassed.
///
/// Scale and zero-point are judged jointly: the pair is redundant when the
/// composite DQ->Q maps every storage integer back to within \p
/// maxRoundTripDiff codes over the full range, using the same
/// round-to-nearest-even semantics as the QuantizeLinear lowering.
/// maxRoundTripDiff = 0 (the default) requires an exact round-trip identity.
bool isDequantQuantSame(mlir::ONNXDequantizeLinearOp dqOp,
    mlir::ONNXQuantizeLinearOp qOp, int64_t maxRoundTripDiff = 0);

/// Element-type predicates accept scalar or shaped types and values. Shaped
/// types are unwrapped with getElementTypeOrSelf. Null inputs and unsupported
/// types return false. Integer and float predicates exclude quantized types.

/// Return true for signless i1.
bool hasBoolElementType(mlir::Type type);
bool hasBoolElementType(mlir::Value value);

/// Return true for any IntegerType, including i1 and unsigned integers.
bool hasIntegerElementType(mlir::Type type);
bool hasIntegerElementType(mlir::Value value);

/// Return true for an IntegerType wider than one bit.
bool hasNonBoolIntegerElementType(mlir::Type type);
bool hasNonBoolIntegerElementType(mlir::Value value);

/// Return true for a signed or signless IntegerType wider than one bit.
/// ONNX signed integers are commonly represented by signless MLIR types.
bool hasSignedOrSignlessIntegerElementType(mlir::Type type);
bool hasSignedOrSignlessIntegerElementType(mlir::Value value);

/// Return true for any FloatType.
bool hasFloatElementType(mlir::Type type);
bool hasFloatElementType(mlir::Value value);

/// Return true for any FloatType or IntegerType, including i1.
bool hasFloatOrIntegerElementType(mlir::Type type);
bool hasFloatOrIntegerElementType(mlir::Value value);

/// Return true for a FloatType or a signed or signless integer wider than one
/// bit.
bool hasFloatOrSignedOrSignlessIntegerElementType(mlir::Type type);
bool hasFloatOrSignedOrSignlessIntegerElementType(mlir::Value value);

/// Return true if the element type carries a quant::QuantizedType.
bool hasQuantizedElementType(mlir::Type type);
bool hasQuantizedElementType(mlir::Value value);

/// Return true if any operand or result has a quantized element type.
/// Checks only explicit types on this operation; a null operation returns
/// false.
bool hasQuantizedOperandsOrResults(mlir::Operation *op);

/// Whether an intermediate element-type cast is unobservable in
/// `src -> mid -> dst` and may therefore be removed.
bool canElideIntermediateCast(mlir::Type src, mlir::Type mid, mlir::Type dst);
//===----------------------------------------------------------------------===//
// Support for location.
//===----------------------------------------------------------------------===//

std::string getNodeNameInPresenceOfOpt(
    mlir::Operation *op, bool useFileLine = true);

//===----------------------------------------------------------------------===//
// Support for DenseElementsAttr.
//===----------------------------------------------------------------------===//

/// Returns true if elementsAttr is a DenseResourceAttr with a blob that can not
/// be received
bool isElementAttrUninitializedDenseResource(mlir::ElementsAttr elementsAttr);

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp.inc"

bool isUnidirectionallyBroadcastable(
    llvm::ArrayRef<int64_t> sourceShape, llvm::ArrayRef<int64_t> targetShape);

} // namespace onnx_mlir
#endif
