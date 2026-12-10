/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <optional>

//===------- ONNXOpsHelper.cpp - Helper functions for ONNX dialects -------===//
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

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Path.h"

#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "src/Dialect/Mlir/IndexExpr.hpp"
#include "src/Dialect/ONNX/DialectBuilder.hpp"
#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ONNXLayoutHelper.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Support/TypeUtilities.hpp"

// Identity affine
using namespace mlir;

namespace onnx_mlir {

namespace {

/// `src <= mid`: casting `src` to `mid` is lossless.
bool castPreservesAllValues(Type src, Type mid) {
  auto srcIntTy = dyn_cast<IntegerType>(src);
  auto midIntTy = dyn_cast<IntegerType>(mid);
  auto srcFloatTy = dyn_cast<FloatType>(src);
  auto midFloatTy = dyn_cast<FloatType>(mid);

  if (srcIntTy && midIntTy) {
    if (srcIntTy.isUnsigned() == midIntTy.isUnsigned())
      return srcIntTy.getWidth() <= midIntTy.getWidth();
    return srcIntTy.isUnsigned() && !midIntTy.isUnsigned() &&
           srcIntTy.getWidth() < midIntTy.getWidth();
  }

  // Signless counts as signed; the mantissa width includes the integer bit.
  if (srcIntTy && midFloatTy) {
    unsigned intBits = srcIntTy.getWidth();
    unsigned neededBits = srcIntTy.isUnsigned() ? intBits : intBits - 1;
    return neededBits <= midFloatTy.getFPMantissaWidth();
  }

  if (srcFloatTy && midFloatTy)
    return llvm::APFloatBase::isRepresentableBy(
        srcFloatTy.getFloatSemantics(), midFloatTy.getFloatSemantics());
  return false;
}

/// `mid >= dst`: casting to `dst` discards at least as much as casting to
/// `mid` did, hiding the intermediate loss.
bool finalCastSubsumesIntermediate(Type src, Type mid, Type dst) {
  auto srcIntTy = dyn_cast<IntegerType>(src);
  auto midIntTy = dyn_cast<IntegerType>(mid);
  auto dstIntTy = dyn_cast<IntegerType>(dst);
  if (!srcIntTy || !midIntTy || !dstIntTy)
    return false;

  return srcIntTy.getSignedness() == midIntTy.getSignedness() &&
         midIntTy.getSignedness() == dstIntTy.getSignedness() &&
         dstIntTy.getWidth() <= midIntTy.getWidth();
}

} // namespace

bool canElideIntermediateCast(Type src, Type mid, Type dst) {
  return castPreservesAllValues(src, mid) ||
         finalCastSubsumesIntermediate(src, mid, dst);
}

//===----------------------------------------------------------------------===//
// ONNX Tensor support.
//===----------------------------------------------------------------------===//

/// Get a ONNX Tensor data layout by StringRef. If layout string is a standard
/// layout, or any other unrecognized string, just return false.
bool convertStringToONNXCustomTensorDataLayout(StringAttr layoutAttr,
    ONNXTensorEncodingAttr::DataLayout &layout, int64_t &xFactor,
    int64_t &yFactor) {
  StringRef layoutStr(layoutAttr.getValue());
  if (layoutStr.equals_insensitive(LAYOUT_NCHW4C)) {
    xFactor = 4;
    yFactor = 0;
    layout = ONNXTensorEncodingAttr::DataLayout::NCHWxC;
    return true;
  } else if (layoutStr.equals_insensitive(LAYOUT_KCMN4C4K)) {
    xFactor = yFactor = 4;
    layout = ONNXTensorEncodingAttr::DataLayout::KCNMxCyK;
    return true;
  } else if (layoutStr.equals_insensitive(LAYOUT_STANDARD)) {
    // Represent standard layout by no layout, return false.
    // We really should not get there, but there is no harm in doing so.
    return false;
  }
  llvm_unreachable("unknown ONNX Tensor Data Layout");
}

/// Convert a data layout to StringRef.
StringRef convertONNXTensorDataLayoutToString(
    ONNXTensorEncodingAttr::DataLayout layout, int64_t xFactor,
    int64_t yFactor) {
  switch (layout) {
  case ONNXTensorEncodingAttr::DataLayout::NCHWxC:
    if (xFactor == 4 && yFactor == 0)
      return StringRef(LAYOUT_NCHW4C);
    llvm_unreachable("NCHWxC with unsupported x or y factors");
    break;
  case ONNXTensorEncodingAttr::DataLayout::KCNMxCyK:
    if (xFactor == 4 && yFactor == 4)
      return StringRef(LAYOUT_KCMN4C4K);
    llvm_unreachable("KCNMxCyK with unsupported x or y factors");
    break;
  case ONNXTensorEncodingAttr::DataLayout::STANDARD:
    if (xFactor == 0 && yFactor == 0)
      return StringRef(LAYOUT_STANDARD);
    llvm_unreachable("Standard with unsupported x or y factors");
  }
  llvm_unreachable("unsupported ONNX Layout");
}

bool isONNXTensor(const Type type) {
  if (auto ttp = mlir::dyn_cast<RankedTensorType>(type))
    if (mlir::dyn_cast_or_null<ONNXTensorEncodingAttr>(ttp.getEncoding()))
      return true;
  return false;
}

ONNXTensorEncodingAttr getONNXTensorEncoding(Type type) {
  if (auto ttp = mlir::dyn_cast<RankedTensorType>(type))
    return mlir::dyn_cast_or_null<ONNXTensorEncodingAttr>(ttp.getEncoding());
  return nullptr;
}

ONNXTensorEncodingAttr::DataLayout getONNXTensorLayout(Type type) {
  if (ONNXTensorEncodingAttr encoding = getONNXTensorEncoding(type))
    return encoding.getDataLayout();
  return ONNXTensorEncodingAttr::DataLayout::STANDARD;
}

// Return true if both types have the same ONNX Tensor Data Layout (does not
// check for dimensions, elementary types...).
bool identicalONNXTensorDataLayout(const Type type1, const Type type2) {

  ONNXTensorEncodingAttr encoding1 = getONNXTensorEncoding(type1);
  ONNXTensorEncodingAttr encoding2 = getONNXTensorEncoding(type2);
  // Test if neither have encodings, then it is considered identical.
  if (!encoding1 && !encoding2)
    return true;
  // Have encoding, test that they have the same parameters
  ONNXTensorEncodingAttr::DataLayout layout1 = encoding1.getDataLayout();
  ONNXTensorEncodingAttr::DataLayout layout2 = encoding2.getDataLayout();
  return layout1 == layout2 &&
         encoding1.getXFactor() == encoding2.getXFactor() &&
         encoding1.getYFactor() == encoding2.getYFactor();
}

bool hasConvONNXTensorDataLayout(const Type type) {
  ONNXTensorEncodingAttr::DataLayout layout = getONNXTensorLayout(type);
  return (layout == ONNXTensorEncodingAttr::DataLayout::NCHWxC ||
          layout == ONNXTensorEncodingAttr::DataLayout::KCNMxCyK);
}

bool hasCustomONNXTensorDataLayout(const Type type) {
  return getONNXTensorLayout(type) !=
         ONNXTensorEncodingAttr::DataLayout::STANDARD;
}

bool sameRank(Value tensorOrMemref1, Value tensorOrMemref2) {
  auto type1 = mlir::dyn_cast_or_null<ShapedType>(tensorOrMemref1.getType());
  auto type2 = mlir::dyn_cast_or_null<ShapedType>(tensorOrMemref2.getType());
  if (!type1 || !type2)
    return false;
  if (!type1.hasRank() || !type2.hasRank())
    return false;
  return (type1.getRank() == type2.getRank());
}

// Add a tensor encoding to a rank & shaped type. Otherwise, return an unranked
// type as it is.
Type convertTensorTypeToTensorTypeWithEncoding(
    const Type inputType, Attribute encodingAttr) {
  Type resType = inputType;
  if (auto rankedType = llvm::dyn_cast_or_null<RankedTensorType>(inputType)) {
    // Compute shape: this op does not change the shape, just the layout.
    ArrayRef<int64_t> inputShape = rankedType.getShape();
    SmallVector<int64_t, 4> resShape(inputShape.begin(), inputShape.end());
    resType = RankedTensorType::get(
        resShape, rankedType.getElementType(), encodingAttr);
  }
  return resType;
}

AffineMap getIdentityDimMap(Builder &builder) {
  return AffineMap::get(1, 0, {builder.getAffineDimExpr(0)});
}

//===----------------------------------------------------------------------===//
// ONNX Pool Conv Support.
//===----------------------------------------------------------------------===//

// Pool/conv affine
// dim =
//   let numerator = (input + pad - (kernel - 1) * dilation - 1)
//   in let denominator = stride
//      in
//        if (ceilMode)
//          ceil(numerator / denominator) + 1
//        else
//          floor(numerator / denominator) + 1
AffineMap getConvDimMap(Builder &builder, bool ceilMode) {
  AffineExpr input = builder.getAffineDimExpr(0);
  AffineExpr kernel = builder.getAffineSymbolExpr(0);
  AffineExpr pad = builder.getAffineSymbolExpr(1);
  AffineExpr stride = builder.getAffineSymbolExpr(2);
  AffineExpr dilation = builder.getAffineSymbolExpr(3);

  AffineExpr dimExp;
  if (ceilMode)
    dimExp = (input + pad - (kernel - 1) * dilation - 1).ceilDiv(stride) + 1;
  else
    dimExp = (input + pad - (kernel - 1) * dilation - 1).floorDiv(stride) + 1;

  return AffineMap::get(1, 4, {dimExp});
}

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
/// We also want to compute how the window is smaller than the kernel.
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

std::vector<IndexExpr> getIndexExprsForConvWindow(
    SmallVectorImpl<IndexExpr> &inputExprs, bool ceilMode, bool isDilated) {
  assert(inputExprs.size() == 6 && "Not enough inputs");
  IndexExpr windowStartExpr, windowEndExpr, kernelOffsetExpr;
  IndexExpr outputIndex = inputExprs[0];
  IndexExpr inputDim = inputExprs[1];
  IndexExpr kernelDim = inputExprs[2];
  IndexExpr padTopDim = inputExprs[3];
  IndexExpr strideDim = inputExprs[4];
  IndexExpr dilationDim = inputExprs[5];

  IndexExpr start1 = (padTopDim).ceilDiv(dilationDim) * dilationDim - padTopDim;
  IndexExpr start2 = outputIndex * strideDim - padTopDim;
  IndexExpr end1 = inputDim;
  IndexExpr end2 =
      outputIndex * strideDim + (kernelDim - 1) * dilationDim + 1 - padTopDim;

  // windowStartExpr
  SmallVector<IndexExpr, 2> startExprs = {start1, start2};
  windowStartExpr = IndexExpr::max(startExprs);
  // windowEndExpr
  SmallVector<IndexExpr, 2> endExprs = {end1, end2};
  windowEndExpr = IndexExpr::min(endExprs);
  // kernelOffsetExpr
  SmallVector<IndexExpr, 2> kernelExprs = {LitIE(0), start2};
  kernelOffsetExpr = IndexExpr::min(kernelExprs);

  return std::vector<IndexExpr>{
      windowStartExpr, windowEndExpr, kernelOffsetExpr};
}

/// The conv/pooling window can be smaller than the kernel when slicing it
/// over the border edges. This function returns an AffineMap to compute the
/// size of one edge of the window.
AffineMap getWindowAffineMap(Builder &builder, bool ceilMode, bool isDilated) {
  AffineMap windowDimMap;
  // Compute start and end indices.
  AffineExpr outputIndex = builder.getAffineDimExpr(0);
  AffineExpr inputDim = builder.getAffineSymbolExpr(0);
  AffineExpr kernelDim = builder.getAffineSymbolExpr(1);
  AffineExpr padTopDim = builder.getAffineSymbolExpr(2);
  AffineExpr strideDim = builder.getAffineSymbolExpr(3);
  AffineExpr dilationDim = builder.getAffineSymbolExpr(4);
  AffineExpr start1 =
      (padTopDim).ceilDiv(dilationDim) * dilationDim - padTopDim;
  AffineExpr start2 = outputIndex * strideDim - padTopDim;
  AffineExpr end1 = inputDim;
  AffineExpr end2 =
      outputIndex * strideDim + (kernelDim - 1) * dilationDim + 1 - padTopDim;

  // Compute the window's size.
  SmallVector<AffineExpr, 4> dimExpr;
  // Upper bound for an affine.for is `min AffineMap`, where `min` is
  // automatically inserted when an affine.for is constructed from
  // an AffineMap, thus we rewrite `endH - startH` as follows:
  //   endH - startH
  //     = min(end1, end2) - max(start1, start2)
  //     = min(end1 - start1, end1 - start2, end2 - start1, end2 - start2)
  AffineExpr dimExpr1 = end1 - start1;
  AffineExpr dimExpr2 = end1 - start2;
  AffineExpr dimExpr3 = end2 - start1;
  AffineExpr dimExpr4 = end2 - start2;
  for (AffineExpr de : {dimExpr1, dimExpr2, dimExpr3, dimExpr4}) {
    if (isDilated) {
      de = de + 1;
      de = (ceilMode) ? de.ceilDiv(dilationDim) : de.floorDiv(dilationDim);
    }
    dimExpr.emplace_back(de);
  }
  windowDimMap = AffineMap::get(1, 5, dimExpr, builder.getContext());

  return windowDimMap;
}

//===----------------------------------------------------------------------===//
// ONNX Helper functions
//===----------------------------------------------------------------------===//

size_t ArrayAttrSize(ArrayAttr a) { return a.size(); }

size_t ArrayAttrSize(std::optional<ArrayAttr> a) { return a.value().size(); }

int64_t ArrayAttrIntVal(ArrayAttr a, int i) {
  return mlir::cast<IntegerAttr>(a.getValue()[i]).getInt();
}

int64_t ArrayAttrIntVal(std::optional<ArrayAttr> a, int i) {
  return mlir::cast<IntegerAttr>(a.value().getValue()[i]).getInt();
}

void ArrayAttrIntVals(ArrayAttr a, mlir::SmallVectorImpl<int64_t> &i) {
  for (size_t k = 0; k < a.size(); ++k)
    i.emplace_back(mlir::cast<IntegerAttr>(a.getValue()[k]).getInt());
}

FailureOr<ConvGeometry> getConvGeometry(ONNXConvOp convOp) {
  Value W = convOp.getW();
  if (!hasShapeAndRank(W))
    return failure();
  ArrayRef<int64_t> wShape = mlir::cast<ShapedType>(W.getType()).getShape();
  const int64_t firstSpatialAxis = 2;
  const int64_t spatialRank = wShape.size() - firstSpatialAxis;
  if (spatialRank < 1)
    return failure();

  // ONNXConvOp::verify() has already checked the attribute ranks.
  auto readOrFill = [spatialRank](std::optional<ArrayAttr> a, int64_t defVal) {
    SmallVector<int64_t> vals(spatialRank, defVal);
    if (a.has_value())
      for (int64_t i = 0; i < spatialRank; ++i)
        vals[i] = ArrayAttrIntVal(a, i);
    return vals;
  };

  ConvGeometry geometry;
  geometry.strides = readOrFill(convOp.getStrides(), 1);
  geometry.dilations = readOrFill(convOp.getDilations(), 1);
  geometry.pads.assign(2 * spatialRank, 0);

  StringRef autoPad = convOp.getAutoPad();
  if (autoPad == "NOTSET") {
    if (auto padsAttr = convOp.getPads())
      for (int64_t i = 0; i < 2 * spatialRank; ++i)
        geometry.pads[i] = ArrayAttrIntVal(padsAttr, i);
    return geometry;
  }
  // VALID leaves the pads at zero.
  if (autoPad == "VALID")
    return geometry;
  if (autoPad != "SAME_UPPER" && autoPad != "SAME_LOWER")
    return failure();

  Value X = convOp.getX();
  if (!hasShapeAndRank(X))
    return failure();
  ArrayRef<int64_t> xShape = mlir::cast<ShapedType>(X.getType()).getShape();
  const bool isSameUpper = autoPad == "SAME_UPPER";

  for (int64_t i = 0; i < spatialRank; ++i) {
    const int64_t inputSize = xShape[firstSpatialAxis + i];
    if (ShapedType::isDynamic(inputSize))
      return failure();

    // The last output window starts at (outputSize - 1) * stride and spans
    // effectiveKernel input positions. The padded input must be large
    // enough to cover that window:
    //
    //   inputSize + totalPad >=
    //     (outputSize - 1) * stride + effectiveKernel
    //
    // Therefore the minimum total pad is:
    //   totalPad = max(0,
    //       (outputSize - 1) * stride + effectiveKernel - inputSize)
    //
    // This is equivalent to inverting:
    //   outputSize = floor((inputSize + totalPad - effectiveKernel) /
    //   stride) + 1
    // The floor is accounted for by choosing the minimum totalPad that
    // reaches the next output window; no extra floor is applied to
    // totalPad itself.
    const int64_t stride = geometry.strides[i];
    const int64_t effectiveKernel =
        (wShape[firstSpatialAxis + i] - 1) * geometry.dilations[i] + 1;
    const int64_t outputSize = llvm::divideCeil(inputSize, stride);
    const int64_t sumOfPad = std::max<int64_t>(
        0, (outputSize - 1) * stride + effectiveKernel - inputSize);

    // An odd total pad puts the extra element at the end for SAME_UPPER and at
    // the beginning for SAME_LOWER.
    const int64_t padBegin =
        isSameUpper ? sumOfPad / 2 : sumOfPad - sumOfPad / 2;
    geometry.pads[i] = padBegin;
    geometry.pads[spatialRank + i] = sumOfPad - padBegin;
  }
  return geometry;
}

ElementsAttr getElementAttributeFromONNXValue(Value value) {
  ONNXConstantOp constantOp = getONNXConstantOp(value);
  // In case the ConstantOp has not been normalized yet
  if (constantOp && constantOp.getValueAttr())
    return mlir::dyn_cast<ElementsAttr>(constantOp.getValueAttr());
  return nullptr;
}

ElementsAttr getElementAttributeFromConstLikeValue(Value value) {
  auto *definingOp = value.getDefiningOp();
  if (!isConstLikeOperation(definingOp))
    return nullptr;
  SmallVector<OpFoldResult, 1> foldResults;
  [[maybe_unused]] const LogicalResult folded = definingOp->fold(foldResults);
  assert(succeeded(folded) && "ConstantLike op failed to fold");
  assert(foldResults.size() == 1 &&
         "ConstantLike op fold produced more results than expected");
  auto foldAttr = dyn_cast<Attribute>(foldResults[0]);
  assert(foldAttr && "ConstantLike op fold did not return an Attribute");
  return dyn_cast<ElementsAttr>(foldAttr);
}

/// Returns the dense (or disposable) elements of any ConstantLike producer,
/// or nullptr if the value is not a dense (or disposable) constant.
/// Fast path for ONNXConstantOp avoids calling fold().
ElementsAttr getDenseOrDisposableConstLikeElements(Value value) {
  ElementsAttr elements = getONNXConstantOp(value)
                              ? getElementAttributeFromONNXValue(value)
                              : getElementAttributeFromConstLikeValue(value);

  if (!elements || !isa<DenseElementsAttr, DisposableElementsAttr>(elements))
    return nullptr;

  return elements;
}

bool isConstLikeValue(Value value) {
  return isConstLikeOperation(value.getDefiningOp());
}

bool isConstLikeOperation(mlir::Operation *op) {
  return op && op->hasTrait<OpTrait::ConstantLike>();
}

bool isConstantOrDeferredValue(Value value) {
  return isConstLikeValue(value) || isDeferredConstant(value);
}

bool isConstantFoldable(Value value) {
  if (isConstantOrDeferredValue(value))
    return true;
  // As DQ is kept unfolded but is conceptually foldable, include it explicitly.
  Operation *op = value.getDefiningOp();
  return isa_and_nonnull<DequantizationOpInterface>(op) &&
         llvm::all_of(op->getOperands(), [](Value operand) {
           return isa<NoneType>(operand.getType()) ||
                  isConstantOrDeferredValue(operand);
         });
}

bool isConstantFoldableExceptDequant(Value value) {
  if (!isConstantOrDeferredValue(value))
    return false;
  auto deferred = value.getDefiningOp<ONNXDeferredFoldableOp>();
  return !deferred || !isa_and_nonnull<DequantizationOpInterface>(
                          deferred.getTerminalOperation(
                              cast<OpResult>(value).getResultNumber()));
}

namespace {

// Peeling exposes the selected result's terminal operation. Other results and
// each unique body-local terminal operand remain results of the deferred body.
struct DeferredPeelPlan {
  // DeferredFoldable operation being peeled.
  ONNXDeferredFoldableOp deferredOp;
  // Operation producing the selected yield operand; cloned outside deferredOp.
  Operation *terminalOp;
  // Index of the deferredOp result to replace, also its yield operand index.
  unsigned selectedResultIndex;
  // Original body values to yield from the remaining prefix: other original
  // results first (including alias slots), then unique body-local terminal
  // operands not already present. Captures are used directly; ConstantLike
  // operands are cloned outside instead of becoming prefix results.
  SmallVector<Value> prefixYieldValues;
  // Maps each original result index to its replacement prefix result index.
  // The selected result's entry is unused: the peeled operation replaces it.
  SmallVector<unsigned> originalResultToPrefixResultIndex;
};

} // namespace

static FailureOr<DeferredPeelPlan> getDeferredPeelPlan(Value selected) {
  auto result = dyn_cast<OpResult>(selected);
  auto deferred = selected.getDefiningOp<ONNXDeferredFoldableOp>();
  if (!result || !deferred)
    return failure();
  Operation *terminal = deferred.getTerminalOperation(result.getResultNumber());
  if (!terminal)
    return failure();
  DeferredPeelPlan plan{deferred, terminal, result.getResultNumber(), {},
      SmallVector<unsigned>(deferred.getNumResults())};
  Block &body = deferred.getBody().front();
  auto yield = cast<ONNXYieldOp>(body.getTerminator());
  // Preserve the other original result slots, including aliases, in the prefix.
  for (auto [index, value] : llvm::enumerate(yield.getOperands()))
    if (index != plan.selectedResultIndex) {
      plan.originalResultToPrefixResultIndex[index] =
          plan.prefixYieldValues.size();
      plan.prefixYieldValues.push_back(value);
    }
  // Add prefix results for distinct computed operands of the peeled operation.
  for (Value operand : terminal->getOperands()) {
    Operation *producer = operand.getDefiningOp();
    if (!producer || producer->getBlock() != &body)
      continue;
    if (isConstLikeOperation(producer))
      continue;
    if (!llvm::is_contained(plan.prefixYieldValues, operand))
      plan.prefixYieldValues.push_back(operand);
  }
  return plan;
}

static Operation *findEarliestUserInBlock(Value value) {
  Operation *firstUserInBlock = nullptr;
  Block *parentBlock = value.getDefiningOp()->getBlock();
  for (Operation *user : value.getUsers()) {
    Operation *ancestor = parentBlock->findAncestorOpInBlock(*user);
    if (!ancestor)
      continue;
    if (!firstUserInBlock || ancestor->isBeforeInBlock(firstUserInBlock))
      firstUserInBlock = ancestor;
  }
  return firstUserInBlock;
}

static llvm::SmallPtrSet<Operation *, 16> collectDeferredPrefixOperations(
    const DeferredPeelPlan &plan) {
  ONNXDeferredFoldableOp deferred = plan.deferredOp;
  Block &body = deferred.getBody().front();
  llvm::SmallPtrSet<Operation *, 16> needed;
  SmallVector<Value> worklist(
      plan.prefixYieldValues.begin(), plan.prefixYieldValues.end());
  while (!worklist.empty()) {
    Operation *producer = worklist.pop_back_val().getDefiningOp();
    if (producer && producer->getBlock() == &body &&
        needed.insert(producer).second)
      llvm::append_range(worklist, producer->getOperands());
  }
  return needed;
}

static ONNXDeferredFoldableOp createDeferredPrefixOp(
    const DeferredPeelPlan &plan, RewriterBase &rewriter) {
  ONNXDeferredFoldableOp deferred = plan.deferredOp;
  SmallVector<Type> types;
  for (Value value : plan.prefixYieldValues)
    types.push_back(value.getType());
  auto prefix = ONNXDeferredFoldableOp::create(
      rewriter, deferred.getLoc(), types, deferred.getCaptures());
  // Names refer to the original results and must be remapped separately.
  for (NamedAttribute attr : deferred->getAttrs())
    if (attr.getName() != "onnx_node_name" && attr.getName() != "ResultNames")
      prefix->setAttr(attr.getName(), attr.getValue());
  return prefix;
}

// Peeling changes which values the prefix returns. Preserve names for retained
// original results and use producer names for newly exposed terminal operands.
static void setDeferredPrefixNames(const DeferredPeelPlan &plan,
    ONNXDeferredFoldableOp prefix, RewriterBase &rewriter) {
  ONNXDeferredFoldableOp deferred = plan.deferredOp;
  if (plan.prefixYieldValues.size() == 1)
    if (Operation *producer = plan.prefixYieldValues.front().getDefiningOp())
      if (Attribute name = producer->getAttr("onnx_node_name"))
        prefix->setAttr("onnx_node_name", name);
  SmallVector<Attribute> names(
      plan.prefixYieldValues.size(), rewriter.getStringAttr(""));
  for (auto [index, value] : llvm::enumerate(plan.prefixYieldValues))
    if (auto result = dyn_cast<OpResult>(value))
      if (auto sourceNames =
              result.getOwner()->getAttrOfType<ArrayAttr>("ResultNames"))
        if (result.getResultNumber() < sourceNames.size())
          names[index] = sourceNames[result.getResultNumber()];
  // Original external result names take precedence over body-local names.
  if (auto oldNames = deferred->getAttrOfType<ArrayAttr>("ResultNames"))
    if (oldNames.size() == deferred.getNumResults())
      for (unsigned index = 0; index < deferred.getNumResults(); ++index)
        if (index != plan.selectedResultIndex)
          names[plan.originalResultToPrefixResultIndex[index]] =
              oldNames[index];
  if (llvm::any_of(names, [](Attribute name) {
        auto stringName = dyn_cast<StringAttr>(name);
        return !stringName || !stringName.getValue().empty();
      }))
    prefix->setAttr("ResultNames", rewriter.getArrayAttr(names));
}

// Clone dependencies in original order, preserving shared computation once.
static void cloneDeferredPrefixBody(const DeferredPeelPlan &plan,
    ONNXDeferredFoldableOp prefix,
    const llvm::SmallPtrSetImpl<Operation *> &needed, RewriterBase &rewriter) {
  ONNXDeferredFoldableOp deferred = plan.deferredOp;
  Block &body = deferred.getBody().front();
  Block *block = rewriter.createBlock(&prefix.getBody());
  IRMapping mapping;
  for (BlockArgument argument : body.getArguments())
    mapping.map(
        argument, block->addArgument(argument.getType(), argument.getLoc()));
  OpBuilder builder(rewriter.getContext());
  builder.setInsertionPointToStart(block);
  for (Operation &operation : body.without_terminator())
    if (needed.contains(&operation))
      builder.clone(operation, mapping);
  SmallVector<Value> results;
  for (Value value : plan.prefixYieldValues)
    results.push_back(mapping.lookup(value));
  ONNXYieldOp::create(builder, deferred.getLoc(), results);
}

static ONNXDeferredFoldableOp buildDeferredPrefix(
    const DeferredPeelPlan &plan, RewriterBase &rewriter) {
  auto needed = collectDeferredPrefixOperations(plan);
  auto prefix = createDeferredPrefixOp(plan, rewriter);
  setDeferredPrefixNames(plan, prefix, rewriter);
  cloneDeferredPrefixBody(plan, prefix, needed, rewriter);
  return prefix;
}

bool canPeelDeferredFoldableExpression(Value selected) {
  return succeeded(getDeferredPeelPlan(selected));
}

bool canPeelDeferredFoldableExpression(ONNXDeferredFoldableOp deferred) {
  return deferred.getNumResults() == 1 &&
         canPeelDeferredFoldableExpression(deferred->getResult(0));
}

FailureOr<Operation *> peelDeferredFoldableExpression(
    Value selected, RewriterBase &rewriter) {
  FailureOr<DeferredPeelPlan> plan = getDeferredPeelPlan(selected);
  if (failed(plan))
    return failure();
  ONNXDeferredFoldableOp deferred = plan->deferredOp;
  Operation *terminal = plan->terminalOp;
  auto yield = cast<ONNXYieldOp>(deferred.getBody().front().getTerminator());
  unsigned terminalResult =
      cast<OpResult>(yield.getOperand(plan->selectedResultIndex))
          .getResultNumber();
  Operation *firstUser = findEarliestUserInBlock(selected);
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(deferred);
  IRMapping mapping;
  for (auto [argument, capture] : llvm::zip_equal(
           deferred.getBody().getArguments(), deferred.getCaptures()))
    mapping.map(argument, capture);
  ONNXDeferredFoldableOp prefix;
  if (!plan->prefixYieldValues.empty()) {
    prefix = buildDeferredPrefix(*plan, rewriter);
    for (auto [index, value] : llvm::enumerate(plan->prefixYieldValues))
      mapping.map(value, prefix->getResult(index));
  }
  SmallVector<Value> replacements(deferred.getNumResults());
  for (unsigned index = 0; index < deferred.getNumResults(); ++index)
    if (index != plan->selectedResultIndex)
      replacements[index] =
          prefix.getResult(plan->originalResultToPrefixResultIndex[index]);

  if (firstUser)
    rewriter.setInsertionPoint(firstUser);
  else
    rewriter.setInsertionPoint(deferred);
  llvm::SmallPtrSet<Operation *, 4> clonedConstants;
  for (Value operand : terminal->getOperands()) {
    Operation *producer = operand.getDefiningOp();
    if (producer && producer->getBlock() == &deferred.getBody().front() &&
        isConstLikeOperation(producer)) {
      if (clonedConstants.insert(producer).second)
        rewriter.clone(*producer, mapping);
    } else {
      assert(
          mapping.contains(operand) && "expected a capture or prefix result");
    }
  }
  Operation *peeled = rewriter.clone(*terminal, mapping);
  if (deferred.getNumResults() == 1) {
    if (Attribute nodeName = deferred->getAttr("onnx_node_name"))
      peeled->setAttr("onnx_node_name", nodeName);
  }
  if (auto oldNames = deferred->getAttrOfType<ArrayAttr>("ResultNames")) {
    if (oldNames.size() == deferred.getNumResults()) {
      SmallVector<Attribute> names(
          peeled->getNumResults(), rewriter.getStringAttr(""));
      if (auto terminalNames = peeled->getAttrOfType<ArrayAttr>("ResultNames"))
        if (terminalNames.size() == names.size())
          llvm::copy(terminalNames, names.begin());
      names[terminalResult] = oldNames[plan->selectedResultIndex];
      peeled->setAttr("ResultNames", rewriter.getArrayAttr(names));
    }
  }
  replacements[plan->selectedResultIndex] = peeled->getResult(terminalResult);
  rewriter.replaceOp(deferred, replacements);
  return peeled;
}

FailureOr<Operation *> peelDeferredFoldableExpression(
    ONNXDeferredFoldableOp deferred, RewriterBase &rewriter) {
  if (deferred.getNumResults() != 1)
    return failure();
  return peelDeferredFoldableExpression(deferred->getResult(0), rewriter);
}

FailureOr<llvm::SmallVector<Operation *>> inlineDeferredFoldableExpression(
    ONNXDeferredFoldableOp deferred, RewriterBase &rewriter) {
  Block &body = deferred.getBody().front();
  auto yield = cast<ONNXYieldOp>(body.getTerminator());

  // Transfer result provenance to the exact yielded OpResult. Keep names for
  // the producer's other results and never rename a forwarded capture.
  for (auto [wrapperResult, yielded] : llvm::enumerate(yield.getOperands())) {
    auto opResult = dyn_cast<OpResult>(yielded);
    if (!opResult || opResult.getOwner()->getBlock() != &body)
      continue;
    Operation *producer = opResult.getOwner();
    TensorName tensorName(deferred.getResult(wrapperResult));
    Attribute nodeName = deferred.getNumResults() == 1
                             ? deferred->getAttr("onnx_node_name")
                             : Attribute();
    if (!tensorName && !nodeName)
      continue;
    rewriter.modifyOpInPlace(producer, [&] {
      if (tensorName)
        (void)tensorName.setTo(yielded);
      if (nodeName)
        producer->setAttr("onnx_node_name", nodeName);
    });
  }

  OpBuilder::InsertionGuard guard(rewriter);
  llvm::SmallVector<Operation *> inlined;
  for (Operation &operation : body.without_terminator())
    inlined.push_back(&operation);
  ValueRange results = yield.getOperands();
  rewriter.inlineBlockBefore(&body, deferred, deferred.getCaptures());
  rewriter.replaceOp(deferred, results);
  rewriter.eraseOp(yield);
  return inlined;
}

// compare two ElementsAttr, except for their internal buffer size
bool compareValueFromElementAttribute(
    ElementsAttr &attr1, ElementsAttr &attr2) {
  if (attr1.getType() != attr2.getType()) {
    return false;
  }
  if (attr1.getNumElements() != attr2.getNumElements()) {
    return false;
  }
  auto it1 = attr1.getValues<mlir::Attribute>().begin();
  auto it2 = attr2.getValues<mlir::Attribute>().begin();
  for (; it1 != attr1.getValues<mlir::Attribute>().end(); ++it1, ++it2) {
    if (*it1 != *it2) {
      return false;
    }
  }
  return true;
}

// Returns the ConstantOp which defines an MLIR Value or null.
ONNXConstantOp getONNXConstantOp(Value value) {
  return mlir::dyn_cast_or_null<ONNXConstantOp>(value.getDefiningOp());
}

static bool getI64ValuesFromElementsAttr(
    ElementsAttr elemsAttr, SmallVectorImpl<int64_t> &iRes) {
  if (!elemsAttr)
    return false;
  Type elemType = getElementType(elemsAttr.getType());
  auto intType = dyn_cast<IntegerType>(elemType);
  if (!intType)
    return false;
  // Directly copy i64
  if (intType.isSignlessInteger(64)) {
    SmallVector<int64_t, 4> iVals(elemsAttr.getValues<int64_t>());
    iRes.append(iVals);
    return true;
  }
  // Convert other integer types to i64 before copying
  for (APInt v : elemsAttr.getValues<APInt>()) {
    if (intType.isUnsigned())
      iRes.push_back(static_cast<int64_t>(v.getZExtValue()));
    else
      iRes.push_back(v.getSExtValue());
  }
  return true;
}

bool getI64ValuesFromONNXConstantOp(Value val, SmallVectorImpl<int64_t> &iRes) {
  return getI64ValuesFromElementsAttr(
      getElementAttributeFromONNXValue(val), iRes);
}

bool getI64ValuesFromConstLike(Value val, SmallVectorImpl<int64_t> &iRes) {
  return getI64ValuesFromElementsAttr(
      getDenseOrDisposableConstLikeElements(val), iRes);
}

SmallVector<int64_t> valToVector(Value val) {
  ElementsAttr elements = getDenseOrDisposableConstLikeElements(val);
  if (!elements || !getElementType(elements.getType()).isIntOrIndex())
    return {};

  SmallVector<int64_t> vector;
  for (APInt v : elements.getValues<APInt>())
    vector.push_back(v.getSExtValue());
  return vector;
}

static bool hasLegacyBroadcastAxis(Operation *op) {
  return op->hasAttr("broadcast") && op->hasAttr("axis");
}

struct ONNXAxisFieldConfig {
  ONNXAxisOperandKind kind;
  ONNXAxisRankKind rankKind;
  bool includeRank = false;
  bool canCanonicalize = true;
};

static std::optional<ONNXAxisFieldConfig> getAxisAttrConfig(Operation *op) {
  if (hasLegacyBroadcastAxis(op))
    return std::nullopt;

  const StringRef name = op->getName().getStringRef();
  if (name == "onnx.Flatten")
    return ONNXAxisFieldConfig{ONNXAxisOperandKind::Scalar,
        ONNXAxisRankKind::FirstOperand, /*includeRank=*/true};
  if (name == "onnx.ConcatFromSequence")
    return ONNXAxisFieldConfig{
        ONNXAxisOperandKind::Scalar, ONNXAxisRankKind::ConcatFromSequence};
  if (name == "onnx.OneHot")
    return ONNXAxisFieldConfig{
        ONNXAxisOperandKind::Scalar, ONNXAxisRankKind::FirstOperandPlusOne};
  if (name == "onnx.DFTV17")
    return ONNXAxisFieldConfig{
        ONNXAxisOperandKind::Scalar, ONNXAxisRankKind::FirstOperandMinusOne};

  if (name == "onnx.AMDQuarkBFPQuantizeDequantizeOp" ||
      name == "onnx.AMDQuarkExtendedDequantizeLinearOp" ||
      name == "onnx.AMDQuarkExtendedQuantizeLinearOp" ||
      name == "onnx.ArgMax" || name == "onnx.ArgMin" ||
      name == "onnx.Compress" || name == "onnx.Concat" ||
      name == "onnx.DequantizeLinear" || name == "onnx.Gather" ||
      name == "onnx.GatherElements" || name == "onnx.Hardmax" ||
      name == "onnx.LayerNormalization" || name == "onnx.LogSoftmax" ||
      name == "onnx.LpNormalization" || name == "onnx.RMSLayerNormalization" ||
      name == "onnx.QuantizeLinear" || name == "onnx.Scatter" ||
      name == "onnx.ScatterElements" || name == "onnx.Softmax" ||
      name == "onnx.Split" || name == "onnx.SplitV11" ||
      name == "onnx.SplitV13" || name == "onnx.SplitToSequence" ||
      name == "onnx.TopK" || name == "onnx.Unique")
    return ONNXAxisFieldConfig{
        ONNXAxisOperandKind::Scalar, ONNXAxisRankKind::FirstOperand};

  return std::nullopt;
}

static std::optional<ONNXAxisFieldConfig> getAxesAttrConfig(Operation *op) {
  const StringRef name = op->getName().getStringRef();
  if (name == "onnx.UnsqueezeV11")
    return ONNXAxisFieldConfig{
        ONNXAxisOperandKind::UnsqueezeAxes, ONNXAxisRankKind::UnsqueezeOutput};
  if (name == "onnx.SqueezeV11" || name.starts_with("onnx.Reduce"))
    return ONNXAxisFieldConfig{
        ONNXAxisOperandKind::Axes, ONNXAxisRankKind::FirstOperand};

  if (name == "onnx.Resize")
    return ONNXAxisFieldConfig{
        ONNXAxisOperandKind::Axes, ONNXAxisRankKind::FirstOperand};

  return std::nullopt;
}

struct ONNXAxisOperandSpec {
  ONNXAxisOperandKind kind;
  unsigned index;
  ONNXAxisRankKind rankKind;
};

static ONNXAxisOperandSpec getONNXAxisOperandSpec(Operation *op) {
  const StringRef name = op->getName().getStringRef();
  if (name == "onnx.CumSum")
    return {ONNXAxisOperandKind::Scalar, 1, ONNXAxisRankKind::FirstOperand};
  if (name == "onnx.DFT")
    return {
        ONNXAxisOperandKind::Scalar, 2, ONNXAxisRankKind::FirstOperandMinusOne};
  if (name == "onnx.Slice")
    return {ONNXAxisOperandKind::Axes, 3, ONNXAxisRankKind::FirstOperand};
  if (name == "onnx.Pad" || name == "onnx.PadV18")
    return {ONNXAxisOperandKind::Axes, 3, ONNXAxisRankKind::FirstOperand};
  if (name == "onnx.Squeeze")
    return {ONNXAxisOperandKind::Axes, 1, ONNXAxisRankKind::FirstOperand};
  if (name == "onnx.Unsqueeze")
    return {ONNXAxisOperandKind::UnsqueezeAxes, 1,
        ONNXAxisRankKind::UnsqueezeOutput};
  if (name.starts_with("onnx.Reduce") && op->getNumOperands() >= 2)
    return {ONNXAxisOperandKind::Axes, 1, ONNXAxisRankKind::FirstOperand};
  return {ONNXAxisOperandKind::None, 0, ONNXAxisRankKind::None};
}

std::optional<ONNXAxisValueSpec> getONNXAxisValueSpec(Operation *op) {
  if (op->getName().getDialectNamespace() != ONNXDialect::getDialectNamespace())
    return std::nullopt;

  std::optional<ONNXAxisValueSpec> spec;
  bool duplicateSpec = false;
  auto setSpec = [&](ONNXAxisValueSpec newSpec) {
    assert(!spec && "expected at most one known ONNX axis/axes source per op");
    if (spec) {
      duplicateSpec = true;
      return;
    }
    spec = newSpec;
  };

  if (op->getAttrOfType<IntegerAttr>("axis") && !hasLegacyBroadcastAxis(op)) {
    const std::optional<ONNXAxisFieldConfig> config = getAxisAttrConfig(op);
    setSpec({config ? config->kind : ONNXAxisOperandKind::Scalar,
        ONNXAxisValueSource::Attribute, "axis", 0,
        config ? config->canCanonicalize : false,
        config ? config->rankKind : ONNXAxisRankKind::None,
        config ? config->includeRank : false});
  }

  if (op->getAttrOfType<ArrayAttr>("axes")) {
    const std::optional<ONNXAxisFieldConfig> config = getAxesAttrConfig(op);
    setSpec({config ? config->kind : ONNXAxisOperandKind::Axes,
        ONNXAxisValueSource::Attribute, "axes", 0,
        config ? config->canCanonicalize : false,
        config ? config->rankKind : ONNXAxisRankKind::None,
        config ? config->includeRank : false});
  }

  const ONNXAxisOperandSpec operandSpec = getONNXAxisOperandSpec(op);
  if (operandSpec.kind != ONNXAxisOperandKind::None) {
    setSpec({operandSpec.kind, ONNXAxisValueSource::Operand, "",
        operandSpec.index, /*canCanonicalize=*/true, operandSpec.rankKind,
        /*includeRank=*/false});
  }
  if (duplicateSpec)
    return std::nullopt;
  return spec;
}

bool getONNXAxisValues(Operation *op, const ONNXAxisValueSpec &spec,
    SmallVectorImpl<int64_t> &values) {
  assert(values.empty() && "expected caller to provide empty output vector");
  if (spec.source == ONNXAxisValueSource::Attribute) {
    if (spec.kind == ONNXAxisOperandKind::Scalar) {
      const auto axisAttr = op->getAttrOfType<IntegerAttr>(spec.attrName);
      if (!axisAttr)
        return false;
      values.push_back(axisAttr.getValue().getSExtValue());
      return true;
    }

    const auto axesAttr = op->getAttrOfType<ArrayAttr>(spec.attrName);
    if (!axesAttr || axesAttr.empty())
      return false;
    for (const Attribute attr : axesAttr) {
      const auto axisAttr = mlir::dyn_cast<IntegerAttr>(attr);
      if (!axisAttr)
        return false;
      values.push_back(axisAttr.getValue().getSExtValue());
    }
    return true;
  }

  if (spec.index >= op->getNumOperands())
    return false;
  const Value axisOperand = op->getOperand(spec.index);
  if (mlir::isa<NoneType>(axisOperand.getType()))
    return false;
  if (!getI64ValuesFromONNXConstantOp(axisOperand, values) || values.empty())
    return false;
  return spec.kind != ONNXAxisOperandKind::Scalar || values.size() == 1;
}

static std::optional<int64_t> getTensorOrSequenceElementRank(Type type) {
  if (const auto rankedTensorType = mlir::dyn_cast<RankedTensorType>(type))
    return rankedTensorType.getRank();
  if (const auto seqType = mlir::dyn_cast<SeqType>(type))
    if (const auto elementType =
            mlir::dyn_cast<RankedTensorType>(seqType.getElementType()))
      return elementType.getRank();
  return std::nullopt;
}

static std::optional<int64_t> getFirstOperandTensorRank(Operation *op) {
  if (op->getNumOperands() == 0)
    return std::nullopt;
  return getTensorOrSequenceElementRank(op->getOperand(0).getType());
}

static std::optional<int64_t> getConcatFromSequenceAxisRank(Operation *op) {
  const std::optional<int64_t> elementRank = getFirstOperandTensorRank(op);
  if (!elementRank)
    return std::nullopt;
  const auto newAxisAttr = op->getAttrOfType<IntegerAttr>("new_axis");
  return *elementRank +
         ((newAxisAttr && newAxisAttr.getValue().getSExtValue() == 1) ? 1 : 0);
}

std::optional<int64_t> getONNXAxisNormalizationRank(
    Operation *op, const ONNXAxisValueSpec &spec, int64_t axesCount) {
  switch (spec.rankKind) {
  case ONNXAxisRankKind::None:
    return std::nullopt;
  case ONNXAxisRankKind::FirstOperand:
    return getFirstOperandTensorRank(op);
  case ONNXAxisRankKind::FirstOperandMinusOne: {
    const std::optional<int64_t> rank = getFirstOperandTensorRank(op);
    if (!rank || *rank <= 0)
      return std::nullopt;
    return *rank - 1;
  }
  case ONNXAxisRankKind::FirstOperandPlusOne:
    if (const std::optional<int64_t> rank = getFirstOperandTensorRank(op))
      return *rank + 1;
    return std::nullopt;
  case ONNXAxisRankKind::ConcatFromSequence:
    return getConcatFromSequenceAxisRank(op);
  case ONNXAxisRankKind::UnsqueezeOutput:
    if (const std::optional<int64_t> rank = getFirstOperandTensorRank(op))
      return *rank + axesCount;
    return std::nullopt;
  }
  llvm_unreachable("unknown ONNX axis rank kind");
}

std::optional<int64_t> normalizeONNXAxisValue(
    int64_t axis, int64_t rank, bool includeRank) {
  if (!isAxisInRange(axis, rank, includeRank))
    return std::nullopt;
  return axis;
}

FailureOr<bool> normalizeONNXAxisValues(ArrayRef<int64_t> axes, int64_t rank,
    bool includeRank, SmallVectorImpl<int64_t> &normalized) {
  bool changed = false;
  assert(
      normalized.empty() && "expected caller to provide empty output vector");

  normalized.reserve(axes.size());
  for (const int64_t axis : axes) {
    const std::optional<int64_t> normalizedAxis =
        normalizeONNXAxisValue(axis, rank, includeRank);
    if (!normalizedAxis)
      return failure();
    normalized.push_back(*normalizedAxis);
    changed |= *normalizedAxis != axis;
  }
  return changed;
}

SmallVector<OpOperand *> getRankedElementwiseBroadcastOperands(Operation *op) {
  if (op->getNumOperands() < 2 || !op->hasTrait<OpTrait::ONNXElementwise>() ||
      isa<ONNXCastLikeOp>(op))
    return {};

  SmallVector<OpOperand *> operands;
  for (OpOperand &operand : op->getOpOperands()) {
    const Type type = operand.get().getType();
    if (isa<NoneType>(type))
      continue;
    if (!isa<RankedTensorType>(type))
      return {};
    operands.push_back(&operand);
  }
  if (operands.size() < 2)
    return {};
  return operands;
}

bool hasNegativeONNXAxisValue(Operation *op) {
  const std::optional<ONNXAxisValueSpec> spec = getONNXAxisValueSpec(op);
  if (!spec)
    return false;

  SmallVector<int64_t> values;
  if (!getONNXAxisValues(op, *spec, values))
    return false;
  for (const int64_t value : values)
    if (value < 0)
      return true;
  return false;
}

bool extractI64Scalar(mlir::Value v, int64_t &out) {
  llvm::SmallVector<int64_t, 1> values;
  if (!getI64ValuesFromONNXConstantOp(v, values))
    return false;
  if (values.size() != 1)
    return false;
  out = values[0];
  return true;
}

bool extractSlice1DConst(mlir::ONNXSliceOp sliceOp, int64_t &axis,
    int64_t &start, int64_t &end, int64_t &step) {
  if (mlir::isa<NoneType>(sliceOp.getAxes().getType()) ||
      mlir::isa<NoneType>(sliceOp.getSteps().getType()))
    return false;
  return extractI64Scalar(sliceOp.getStarts(), start) &&
         extractI64Scalar(sliceOp.getEnds(), end) &&
         extractI64Scalar(sliceOp.getAxes(), axis) &&
         extractI64Scalar(sliceOp.getSteps(), step);
}

int64_t indexToOffset(
    llvm::ArrayRef<int64_t> shape, llvm::ArrayRef<int64_t> index) {
  int64_t offset = 0;
  for (size_t i = 0; i < shape.size(); i++) {
    offset = offset * shape[i] + index[i];
  }
  return offset;
}

SmallVector<int64_t> offsetToIndex(
    llvm::ArrayRef<int64_t> shape, int64_t offset) {
  auto rank = shape.size();
  // The rank of the index will be equal to the rank of the shape
  SmallVector<int64_t> resultIndex;
  for (int32_t i = rank - 1; i >= 0; i--) {
    resultIndex.push_back(offset % shape[i]);
    offset /= shape[i];
  }
  std::reverse(resultIndex.begin(), resultIndex.end());
  return resultIndex;
}

//===----------------------------------------------------------------------===//
// Support for BatchNorm
//===----------------------------------------------------------------------===//

ONNXConstantOp createConstantOp(
    PatternRewriter &rewriter, Location loc, ArrayAttr values) {
  return ONNXConstantOp::create(rewriter, loc, Attribute(),
      DenseElementsAttr::get(
          RankedTensorType::get(
              {static_cast<long>(values.size())}, rewriter.getI64Type()),
          llvm::ArrayRef(values.getValue())));
}

//===----------------------------------------------------------------------===//
// Support for transpose patterns.
//===----------------------------------------------------------------------===//

/// Compute the combined permute pattern from a pair of permute patterns.
ArrayAttr CombinedTransposePattern(PatternRewriter &rewriter,
    ArrayAttr firstPermAttr, ArrayAttr secondPermAttr) {
  // Read first permute vectors.
  SmallVector<int64_t, 4> initialPerm;
  for (auto firstPermVal : firstPermAttr.getValue())
    initialPerm.emplace_back(mlir::cast<IntegerAttr>(firstPermVal).getInt());
  // Read second permute vector. Use it as an index in the first permute
  // vector.
  SmallVector<int64_t, 4> resPerm;
  for (auto secondPermVal : secondPermAttr.getValue()) {
    auto index = mlir::cast<IntegerAttr>(secondPermVal).getInt();
    resPerm.emplace_back(initialPerm[index]);
  }
  // Convert to Array of Attributes.
  ArrayRef<int64_t> resPermRefs(resPerm);
  return rewriter.getI64ArrayAttr(resPermRefs);
}

/// Test if the permute pattern correspond to an identity pattern.
/// Identity patterns are {0, 1, 2, ... , rank -1}.
bool IsIdentityPermuteVector(ArrayAttr permAttr) {
  if (!permAttr)
    return false;
  int64_t currentIndex = 0;
  for (auto permVal : permAttr.getValue())
    if (mlir::cast<IntegerAttr>(permVal).getInt() != currentIndex++)
      return false;
  return true;
}

/// Test if the value has the specified constant shape
bool HasSpecifiedConstantShape(Value value, Value shape) {
  if (!hasShapeAndRank(value) || !hasShapeAndRank(shape))
    return false;

  ArrayRef<int64_t> valueShape =
      mlir::cast<ShapedType>(value.getType()).getShape();
  ElementsAttr shapeAttr = getElementAttributeFromONNXValue(shape);
  if (shapeAttr == nullptr)
    return false;

  int64_t dimensionsOfShape = shapeAttr.getShapedType().getShape()[0];
  if (static_cast<int64_t>(valueShape.size()) != dimensionsOfShape)
    return false;

  auto valueIt = shapeAttr.getValues<APInt>().begin();
  for (int64_t i = 0; i < dimensionsOfShape; i++) {
    int64_t value = (*valueIt++).getSExtValue();
    if (valueShape[i] != value)
      return false;
  }
  return true;
}

/// Test if a value is a scalar constant tensor or not, i.e. tensor<dtype> or
/// tensor<1xdtype>.
bool isScalarConstantTensor(Value v) {
  if (!hasShapeAndRank(v))
    return false;

  auto t = mlir::dyn_cast<ShapedType>(v.getType());
  int64_t r = t.getRank();
  return isDenseONNXConstant(v) &&
         ((r == 0) || ((r == 1) && (t.getShape()[0] == 1)));
}

/// Test if 'val' has shape and rank or not.
bool hasShapeAndRank(Value val) {
  Type valType = val.getType();
  ShapedType shapedType;
  if (SeqType seqType = mlir::dyn_cast<SeqType>(valType))
    shapedType = mlir::dyn_cast<ShapedType>(seqType.getElementType());
  else if (OptType optType = mlir::dyn_cast<OptType>(valType))
    shapedType = mlir::dyn_cast<ShapedType>(optType.getElementType());
  else
    shapedType = mlir::dyn_cast<ShapedType>(valType);
  return shapedType && shapedType.hasRank();
}

bool hasShapeAndRank(Operation *op) {
  int num = op->getNumOperands();
  for (int i = 0; i < num; ++i)
    if (!hasShapeAndRank(op->getOperand(i)))
      return false;
  return true;
}

bool isInQuantizedDomain(Operation *op, Value result) {
  if (result && hasQuantizedElementType(result))
    return true;
  // `op` may be null when `updateType` is invoked outside an op-typing
  // context (e.g. ONNXToTOSALegalizeUtils::CreateOpAndInfer passes
  // `nullptr` because it is updating a freshly produced TOSA value, not an
  // ONNX op result). In that case, fall back to the result-only check.
  if (!op)
    return false;
  for (Value operand : op->getOperands())
    if (operand && hasQuantizedElementType(operand))
      return true;
  return false;
}

/// Test if a value has only one use except ONNXDimOp.
bool hasOneUseExceptDimOp(Value val) {
  int64_t numOfUsersExceptDim = 0;
  for (auto user : val.getUsers()) {
    if (isa<ONNXDimOp>(user))
      continue;
    numOfUsersExceptDim++;
  }
  return (numOfUsersExceptDim == 1);
}

//===----------------------------------------------------------------------===//
// Support for rewrite patterns.
//===----------------------------------------------------------------------===//

// Create an ArrayAttr from a dense ConstantOp
ArrayAttr createArrayAttrFromConstantOp(ONNXConstantOp constOp) {
  auto elements = mlir::cast<ElementsAttr>(constOp.getValueAttr());
  SmallVector<Attribute> values(elements.getValues<Attribute>());
  return ArrayAttr::get(constOp.getContext(), values);
}

// Create a DenseElementsAttr from a float attribute.
DenseElementsAttr createDenseElementsAttrFromFloatAttr(
    PatternRewriter &rewriter, Type elementType, FloatAttr attr) {
  auto tensorType = RankedTensorType::get({1}, elementType);
  auto ftype = mlir::cast<FloatType>(elementType);
  APFloat f = attr.getValue();
  bool ignored;
  f.convert(ftype.getFloatSemantics(), APFloat::rmNearestTiesToEven, &ignored);
  return DenseElementsAttr::get(tensorType, {f});
}

// Create a rank-1 DenseElementsAttr from an existing ArrayAttr.
DenseElementsAttr createDenseArrayAttr(
    PatternRewriter &rewriter, ArrayAttr origAttrs) {
  assert(origAttrs && "handle EXISTING ArrayAttr only");

  if (mlir::dyn_cast<FloatAttr>(origAttrs.getValue()[0])) {
    Type elementType = rewriter.getF32Type();
    int nElements = origAttrs.getValue().size();
    SmallVector<float, 4> wrapper(nElements, 0);
    for (int i = 0; i < nElements; ++i)
      wrapper[i] =
          mlir::cast<FloatAttr>(origAttrs.getValue()[i]).getValueAsDouble();

    return DenseElementsAttr::get(
        RankedTensorType::get(wrapper.size(), elementType),
        llvm::ArrayRef(wrapper));
  }

  if (mlir::dyn_cast<IntegerAttr>(origAttrs.getValue()[0])) {
    Type elementType = rewriter.getIntegerType(64);
    int nElements = origAttrs.getValue().size();
    SmallVector<int64_t, 4> wrapper(nElements, 0);
    for (int i = 0; i < nElements; ++i)
      wrapper[i] = mlir::cast<IntegerAttr>(origAttrs.getValue()[i]).getInt();

    return DenseElementsAttr::get(
        RankedTensorType::get(wrapper.size(), elementType),
        llvm::ArrayRef(wrapper));
  }

  llvm_unreachable("unexpected attribute type");
}

ONNXCastOp castTo(
    PatternRewriter &rewriter, Value val, Type newElementTy, int64_t saturate) {
  return ONNXCastOp::create(rewriter, val.getLoc(),
      mlir::cast<RankedTensorType>(val.getType()).clone(newElementTy), val,
      rewriter.getIntegerAttr(rewriter.getIntegerType(64, true), saturate),
      TypeAttr::get(newElementTy));
}

//===----------------------------------------------------------------------===//
// Support for dim operations.
//===----------------------------------------------------------------------===//

/// Check if a value is to store dimensions, meaning it is a tensor of one
/// element or concatenation of one-element tensors.
bool areDims(Value val) {
  // Value must be a 1D tensor.
  Type vType = val.getType();
  if (!(isRankedShapedType(vType) && (getRank(vType) == 1)))
    return false;

  // Recursion case.
  if (definedBy<ONNXConcatOp>(val)) {
    // Recursively check.
    for (Value v : val.getDefiningOp()->getOperands())
      if (!areDims(v))
        return false;
    return true;
  }

  // Base case.
  // A dimension must be a 1D tensor of one i64 element.
  if ((getShape(vType)[0] == 1) && getElementType(vType).isSignlessInteger(64))
    return true;

  // Not Dim/Constant/Cast/Concat.
  return false;
}

/// Check if a value is defined by Concat to store dimensions.
bool areDimsFromConcat(Value val) {
  return (areDims(val) && definedBy<ONNXConcatOp>(val));
}

/// Get all dimensions that are stored by the value.
void getDims(Value val, SmallVectorImpl<Value> &dims) {
  assert(areDims(val) && "Value does not store dimensions");
  if (definedBy<ONNXConcatOp>(val)) {
    for (Value v : val.getDefiningOp()->getOperands()) {
      SmallVector<Value, 4> inputs;
      getDims(v, inputs);
      for (Value i : inputs)
        dims.emplace_back(i);
    }
  } else
    dims.emplace_back(val);
}

// Create a DenseElementsAttr based on the shape of type at the given index.
DenseElementsAttr createDenseElementsAttrFromShapeAtIndex(
    PatternRewriter &rewriter, Value value, IntegerAttr indexAttr) {
  auto inType = mlir::cast<ShapedType>(value.getType());
  ArrayRef<int64_t> shape = inType.getShape();
  int64_t index = indexAttr.getValue().getSExtValue();
  SmallVector<int64_t, 4> values(1, shape[index]);
  auto tensorType = RankedTensorType::get({1}, rewriter.getIntegerType(64));
  return DenseElementsAttr::get(tensorType, ArrayRef(values));
}

// Create a DenseElementsAttr based on the size of type.
DenseElementsAttr createDenseElementsAttrFromSize(
    PatternRewriter &rewriter, Value value) {
  auto inType = mlir::cast<ShapedType>(value.getType());
  // Output Type should be scalar: tensor<i64>
  SmallVector<int64_t, 1> dims;
  SmallVector<int64_t, 1> values = {inType.getNumElements()};
  auto tensorType = RankedTensorType::get(dims, rewriter.getIntegerType(64));
  return DenseElementsAttr::get(tensorType, ArrayRef(values));
}

/// Check whether a value is produced by a dense ONNXConstantOp.
bool isDenseONNXConstant(Value result) {
  ONNXConstantOp constOp =
      mlir::dyn_cast_or_null<ONNXConstantOp>(result.getDefiningOp());

  // Must be a constant.
  if (!constOp)
    return false;

  // Must have value attribute.
  Attribute value = constOp.getValueAttr();
  if (!value)
    return false;

  assert((isa<DenseElementsAttr, DisposableElementsAttr>(value)) &&
         "unsupported onnx constant value attribute");

  // No other attribute must be set.
  return !constOp.getValueFloatAttr() && !constOp.getValueFloatsAttr() &&
         !constOp.getValueIntAttr() && !constOp.getValueIntsAttr() &&
         !constOp.getValueStringAttr() && !constOp.getValueStringsAttr() &&
         !constOp.getSparseValueAttr();
}

/// Get scalar value when it is a constant.
template <typename RESULT_TYPE>
RESULT_TYPE getScalarValue(ElementsAttr denseAttr, Type type) {
  Type elementaryType = getElementTypeOrSelf(type);
  if (auto uq = dyn_cast<mlir::quant::UniformQuantizedType>(elementaryType)) {
    assert(denseAttr.getElementType() == uq.getStorageType() &&
           "dense elements storage type must match quantized type storage");
    double raw = getScalarValue<double>(denseAttr, uq.getStorageType());
    double expressed =
        (raw - static_cast<double>(uq.getZeroPoint())) * uq.getScale();
    return static_cast<RESULT_TYPE>(expressed);
  }
  if (elementaryType.isInteger(8) || elementaryType.isInteger(16) ||
      elementaryType.isInteger(32) || elementaryType.isInteger(64)) {
    auto valueIt = denseAttr.getValues<IntegerAttr>().begin();
    if (elementaryType.isSignedInteger()) {
      return static_cast<RESULT_TYPE>(
          mlir::cast<IntegerAttr>(*valueIt).getSInt());
    } else if (elementaryType.isUnsignedInteger()) {
      return static_cast<RESULT_TYPE>(
          mlir::cast<IntegerAttr>(*valueIt).getUInt());
    } else {
      return static_cast<RESULT_TYPE>(
          mlir::cast<IntegerAttr>(*valueIt).getInt());
    }
  } else if (mlir::isa<FloatType>(elementaryType)) {
    auto valueIt = denseAttr.getValues<APFloat>().begin();
    return static_cast<RESULT_TYPE>((*valueIt).convertToDouble());
  } else if (elementaryType.isBF16()) {
    auto valueIt = denseAttr.getValues<APFloat>().begin();
    return static_cast<RESULT_TYPE>((*valueIt).convertToFloat());
  }
  llvm_unreachable("Unexpected type.");
  return 0;
}

template <typename RESULT_TYPE>
RESULT_TYPE getScalarValue(ONNXConstantOp constantOp) {
  Type type = constantOp.getType();
  ElementsAttr attr = mlir::dyn_cast<ElementsAttr>(constantOp.getValueAttr());
  if (!attr)
    constantOp.emitError("ElementsAttr expected");
  return getScalarValue<RESULT_TYPE>(attr, type);
}

// Template instantiation for getScalarValue

template double getScalarValue<double>(ONNXConstantOp constantOp);
template int64_t getScalarValue<int64_t>(ONNXConstantOp constantOp);

// Read a scalar (single-element) constant Value into a double. getScalarValue
// handles float (incl. f16/bf16) and integer storage. Fails if `v` is
// absent/None or not a single-element constant.
FailureOr<double> readScalarConstant(Value v) {
  if (!v || mlir::isa<NoneType>(v.getType()))
    return failure();
  ElementsAttr attr = getElementAttributeFromONNXValue(v);
  if (!attr || attr.getNumElements() != 1)
    return failure();
  return getScalarValue<double>(attr, attr.getElementType());
}

/// Return the wide type of a value.
WideNum asWideNum(double n, Type elemType) {
  return wideZeroDispatch(elemType, [n](auto wideZero) {
    using cpptype = decltype(wideZero);
    constexpr BType TAG = toBType<cpptype>;
    return WideNum::widen<TAG>(static_cast<cpptype>(n));
  });
}

/// Checks whether a constant tensor's elements are all equal to a given scalar.
/// Returns false if constValue is not a dense constant.
bool isConstOf(Value constValue, double n) {
  ElementsAttr constElements =
      getDenseOrDisposableConstLikeElements(constValue);
  if (!constElements)
    return false;
  Type elemType = constElements.getElementType();
  assert(!elemType.isInteger(1) && "booleans are not supported");
  WideNum w = asWideNum(n, elemType);
  return ElementsAttrBuilder::allEqual(constElements, w);
}

bool isShapePreservingBroadcast(Value source, Value target) {
  auto sourceType = mlir::dyn_cast<RankedTensorType>(source.getType());
  if (!sourceType)
    return false;
  if (sourceType.getRank() == 0)
    return true;

  auto targetType = mlir::dyn_cast<RankedTensorType>(target.getType());
  if (!targetType || sourceType.getRank() > targetType.getRank())
    return false;

  const int64_t rankOffset = targetType.getRank() - sourceType.getRank();
  for (int64_t i = 0; i < sourceType.getRank(); ++i) {
    const int64_t sourceDim = sourceType.getDimSize(i);
    const int64_t targetDim = targetType.getDimSize(rankOffset + i);
    if (sourceDim != 1 &&
        (ShapedType::isDynamic(targetDim) || sourceDim != targetDim))
      return false;
  }
  return true;
}

bool isFloatAttrApprox(mlir::FloatAttr attr, double expected, double epsilon) {
  if (!attr)
    return false;
  return std::fabs(attr.getValueAsDouble() - expected) <= epsilon;
}

// Rank-0 and single-element tensors are equivalent scalar quantization
// parameters, so any tensor that may have exactly one element may be a scalar.
static bool mayBeScalarQuantizationParameter(ShapedType t) {
  return !t.hasRank() || llvm::all_of(t.getShape(), [](int64_t dim) {
    return dim == 1 || ShapedType::isDynamic(dim);
  });
}

bool isBlockedLinearQuantization(
    ShapedType scaleType, int64_t blockSize, ShapedType zeroPointType) {
  if (mayBeScalarQuantizationParameter(scaleType) &&
      (!zeroPointType || mayBeScalarQuantizationParameter(zeroPointType)))
    return false;
  auto hasRankAboveOne = [](ShapedType t) {
    return t && t.hasRank() && t.getRank() > 1;
  };
  return blockSize != 0 || hasRankAboveOne(scaleType) ||
         hasRankAboveOne(zeroPointType);
}

SmallVector<StringRef, 5> getIrrelevantLinearQuantizationAttrs(Operation *op) {
  auto q = dyn_cast<ONNXQuantizeLinearOp>(op);
  auto dq = dyn_cast<ONNXDequantizeLinearOp>(op);
  Value scale = q ? q.getYScale() : dq.getXScale();
  Value zeroPoint = q ? q.getYZeroPoint() : dq.getXZeroPoint();
  int64_t blockSize = q ? q.getBlockSize() : dq.getBlockSize();
  auto scaleType = cast<ShapedType>(scale.getType());
  ShapedType zeroType;
  if (!isNoneValue(zeroPoint))
    zeroType = cast<ShapedType>(zeroPoint.getType());

  auto isSingleton = [](ShapedType type) {
    return type.hasStaticShape() && type.getNumElements() == 1;
  };
  auto hasRankAtMostOne = [](ShapedType type) {
    return type.hasRank() && type.getRank() <= 1;
  };

  SmallVector<StringRef, 5> attrs;
  const bool perTensor =
      isSingleton(scaleType) && (!zeroType || isSingleton(zeroType));
  const bool scalarOrPerAxis = blockSize == 0 && hasRankAtMostOne(scaleType) &&
                               (!zeroType || hasRankAtMostOne(zeroType));
  if (perTensor)
    attrs.push_back("axis");
  if (perTensor || scalarOrPerAxis)
    attrs.push_back("block_size");

  Type resultType = getElementTypeOrSelf(op->getResult(0));
  Type scaleElementType = scaleType.getElementType();
  if (q) {
    auto floatResult = dyn_cast<FloatType>(resultType);
    if (!floatResult || floatResult.getWidth() != 8)
      attrs.push_back("saturate");
    if (q.getPrecision() == mlirTypeToOnnxType(scaleElementType))
      attrs.push_back("precision");
  }

  Type defaultResultType =
      q ? getDefaultQuantizeLinearElementType(zeroPoint) : scaleElementType;
  int64_t outputDtype = q ? q.getOutputDtype() : dq.getOutputDtype();
  if (resultType == defaultResultType &&
      outputDtype == mlirTypeToOnnxType(defaultResultType))
    attrs.push_back("output_dtype");
  return attrs;
}

Type getDefaultQuantizeLinearElementType(Value zeroPoint) {
  if (!isNoneValue(zeroPoint))
    return getElementTypeOrSelf(zeroPoint);
  return IntegerType::get(zeroPoint.getContext(), 8, IntegerType::Unsigned);
}

LogicalResult verifyLinearQuantizationResultElementType(Operation *op,
    Type expected, int64_t outputDtype, StringRef defaultTypeDiagnostic) {
  if (getElementTypeOrSelf(op->getResult(0)) == expected)
    return success();
  return op->emitOpError(outputDtype != onnx::TensorProto::UNDEFINED
                             ? "output_dtype must match the result element type"
                             : defaultTypeDiagnostic);
}

void printLinearQuantizationOp(Operation *op, OpAsmPrinter &printer) {
  auto elided = getIrrelevantLinearQuantizationAttrs(op);
  auto elideDefault = [&](StringRef name, int64_t value) {
    auto attr = op->getAttrOfType<IntegerAttr>(name);
    if (attr && attr.getValue().getSExtValue() == value &&
        !llvm::is_contained(elided, name))
      elided.push_back(name);
  };
  elideDefault("output_dtype", onnx::TensorProto::UNDEFINED);
  if (isa<ONNXQuantizeLinearOp>(op)) {
    elideDefault("precision", onnx::TensorProto::UNDEFINED);
    elideDefault("saturate", 1);
  }
  printer << "(";
  printer.printOperands(op->getOperands());
  printer << ")";
  printer.printOptionalAttrDict(op->getAttrs(), elided);
  printer << " : ";
  printer.printFunctionalType(op);
}

int64_t getPerAxisQuantizationParamLength(ShapedType type) {
  if (!type.hasRank() || type.getRank() != 1 || type.isDynamicDim(0) ||
      type.getDimSize(0) == 1)
    return ShapedType::kDynamic;
  return type.getDimSize(0);
}

LogicalResult verifyLinearQuantizationParameterShapes(Operation *op,
    Value input, Value scale, Value zeroPoint, int64_t axis,
    int64_t blockSize) {
  if (blockSize < 0)
    return op->emitOpError(
        "block_size must be positive for blocked quantization");
  // Use each op's operand names in diagnostics.
  bool isQuantize = isa<ONNXQuantizeLinearOp>(op);
  StringRef scaleName = isQuantize ? "y_scale" : "x_scale";
  StringRef zeroPointName = isQuantize ? "y_zero_point" : "x_zero_point";
  const auto inputTy = mlir::cast<ShapedType>(input.getType());
  const auto scaleTy = mlir::cast<ShapedType>(scale.getType());
  if (scaleTy.hasRank() && inputTy.hasRank() &&
      scaleTy.getRank() != inputTy.getRank() && scaleTy.getRank() > 1 &&
      !mayBeScalarQuantizationParameter(scaleTy))
    return op->emitOpError()
           << scaleName << " rank needs to be 0, 1 or match x rank";

  ShapedType zeroTy;
  int64_t len = getPerAxisQuantizationParamLength(scaleTy);
  if (!isNoneValue(zeroPoint)) {
    zeroTy = mlir::cast<ShapedType>(zeroPoint.getType());
    // ONNX requires matching shapes. For compatibility with exported models,
    // allow scalar-like pairs, such as a rank-0 scale and a length-one zero
    // point.
    if (zeroTy.hasRank() && scaleTy.hasRank() &&
        !(mayBeScalarQuantizationParameter(zeroTy) &&
            mayBeScalarQuantizationParameter(scaleTy)) &&
        failed(verifyCompatibleShape(zeroTy.getShape(), scaleTy.getShape())))
      return op->emitOpError()
             << zeroPointName << " must have the same shape as " << scaleName;
    if (len == ShapedType::kDynamic)
      len = getPerAxisQuantizationParamLength(zeroTy);
  }

  if (isBlockedLinearQuantization(scaleTy, blockSize, zeroTy)) {
    if (blockSize <= 0)
      return op->emitOpError(
          "block_size must be positive for blocked quantization");
    if (!inputTy.hasRank())
      return success();
    int64_t rank = inputTy.getRank();
    if (axis < -rank || axis >= rank)
      return Diagnostic::emitAttributeOutOfRangeError(
          *op, "axis", axis, Diagnostic::Range<int64_t>(-rank, rank - 1));
    if (axis < 0)
      axis += rank;
    auto verifyBlockedShape = [&](ShapedType parameterTy,
                                  StringRef parameterName) -> LogicalResult {
      if (!parameterTy || !parameterTy.hasRank())
        return success();
      if (parameterTy.getRank() != rank)
        return op->emitOpError()
               << parameterName
               << " rank must match x rank for blocked quantization";
      for (int64_t i = 0; i < rank; ++i) {
        if (inputTy.isDynamicDim(i) || parameterTy.isDynamicDim(i))
          continue;
        int64_t inputDim = inputTy.getDimSize(i);
        if (i == axis) {
          // Avoid overflow from adding blockSize - 1 before division.
          int64_t blockCount =
              inputDim / blockSize + (inputDim % blockSize != 0);
          if (parameterTy.getDimSize(i) != blockCount)
            return op->emitOpError()
                   << parameterName
                   << " axis dim size must equal ceil(input axis dim size / "
                      "block_size)";
        } else if (parameterTy.getDimSize(i) != inputDim) {
          return op->emitOpError()
                 << parameterName << " dim " << i
                 << " must match the input dim size outside the blocking axis";
        }
      }
      return success();
    };
    if (failed(verifyBlockedShape(scaleTy, scaleName)))
      return failure();
    return verifyBlockedShape(zeroTy, zeroPointName);
  }

  if (len != ShapedType::kDynamic && inputTy.hasRank()) {
    int64_t rank = inputTy.getRank();
    if (axis < -rank || axis >= rank)
      return Diagnostic::emitAttributeOutOfRangeError(
          *op, "axis", axis, Diagnostic::Range<int64_t>(-rank, rank - 1));
    if (axis < 0)
      axis += rank;
    if (!inputTy.isDynamicDim(axis) && inputTy.getDimSize(axis) != len)
      return op->emitOpError()
             << scaleName << " and " << zeroPointName
             << " 1-D tensor length must match the input axis dim size";
  }
  return success();
}

// Convert type to MLIR type.
// A complete list of types can be found in:
// <onnx-mlir-build-folder>/third_party/onnx/onnx/onnx.pb.h
// TODO: Update Int*/Uint* to emit signed/unsigned MLIR types
Type convertONNXTypeToMLIRType(
    Builder &builder, onnx::TensorProto_DataType onnxType) {
  if (onnxType == onnx::TensorProto::STRING)
    return ONNXStringType::get(builder.getContext());
  if (Type type =
          mlirTypeOfBType(btypeOfOnnxDataType(onnxType), builder.getContext()))
    return type;
  llvm_unreachable("Unsupported data type encountered.");
}

// Convert an MLIR type to the corresponding ONNX type.
int64_t mlirTypeToOnnxType(Type elemType) {
  onnx::TensorProto::DataType onnxType = onnx::TensorProto::UNDEFINED;
  if (!elemType)
    return onnxType;

  TypeSwitch<Type>(elemType)
      .Case<ONNXStringType>(
          [&](ONNXStringType) { onnxType = onnx::TensorProto::STRING; })
      .Case<Float4E2M1FNType>(
          [&](Float4E2M1FNType) { onnxType = onnx::TensorProto::FLOAT4E2M1; })
      .Case<Float6E2M3FNType>(
          [&](Float6E2M3FNType) { onnxType = onnx::TensorProto::FLOAT6E2M3; })
      .Case<Float6E3M2FNType>(
          [&](Float6E3M2FNType) { onnxType = onnx::TensorProto::FLOAT6E3M2; })
      .Case<Float8E8M0FNUType>(
          [&](Float8E8M0FNUType) { onnxType = onnx::TensorProto::FLOAT8E8M0; })
      .Case<Float8E4M3FNType>(
          [&](Float8E4M3FNType) { onnxType = onnx::TensorProto::FLOAT8E4M3FN; })
      .Case<Float8E4M3FNUZType>([&](Float8E4M3FNUZType) {
        onnxType = onnx::TensorProto::FLOAT8E4M3FNUZ;
      })
      .Case<Float8E5M2Type>(
          [&](Float8E5M2Type) { onnxType = onnx::TensorProto::FLOAT8E5M2; })
      .Case<Float8E5M2FNUZType>([&](Float8E5M2FNUZType) {
        onnxType = onnx::TensorProto::FLOAT8E5M2FNUZ;
      })
      .Case<BFloat16Type>(
          [&](BFloat16Type) { onnxType = onnx::TensorProto::BFLOAT16; })
      .Case<ComplexType>([&](ComplexType type) {
        if (mlir::isa<Float32Type>(type.getElementType()))
          onnxType = onnx::TensorProto::COMPLEX64;
        else if (mlir::isa<Float64Type>(type.getElementType()))
          onnxType = onnx::TensorProto::COMPLEX128;
      })
      .Case<Float16Type>(
          [&](Float16Type) { onnxType = onnx::TensorProto::FLOAT16; })
      .Case<Float32Type>(
          [&](Float32Type) { onnxType = onnx::TensorProto::FLOAT; })
      .Case<Float64Type>(
          [&](Float64Type) { onnxType = onnx::TensorProto::DOUBLE; })
      .Case<IntegerType>([&](IntegerType type) {
        switch (type.getWidth()) {
        case 1:
          // only a signless type can be a bool.
          onnxType = (type.isSigned() || type.isUnsigned())
                         ? onnx::TensorProto::UNDEFINED
                         : onnx::TensorProto::BOOL;
          break;
        case 2:
          onnxType = type.isUnsigned() ? onnx::TensorProto::UINT2
                                       : onnx::TensorProto::INT2;
          break;
        case 4:
          onnxType = type.isUnsigned() ? onnx::TensorProto::UINT4
                                       : onnx::TensorProto::INT4;
          break;
        case 8:
          onnxType = type.isUnsigned() ? onnx::TensorProto::UINT8
                                       : onnx::TensorProto::INT8;
          break;
        case 16:
          onnxType = type.isUnsigned() ? onnx::TensorProto::UINT16
                                       : onnx::TensorProto::INT16;
          break;
        case 32:
          onnxType = type.isUnsigned() ? onnx::TensorProto::UINT32
                                       : onnx::TensorProto::INT32;
          break;
        case 64:
          onnxType = type.isUnsigned() ? onnx::TensorProto::UINT64
                                       : onnx::TensorProto::INT64;
          break;
        }
      })
      .Case<LLVM::LLVMStructType>(
          [&](LLVM::LLVMStructType) { onnxType = onnx::TensorProto::STRING; });

  if (onnxType == onnx::TensorProto::UNDEFINED) {
    elemType.dump();
    llvm_unreachable("MLIR type cannot be converted to ONNX type");
  }

  return onnxType;
}

bool isScalarTensor(Value v) {
  return (hasShapeAndRank(v) &&
          ((getRank(v.getType()) == 0) ||
              (getRank(v.getType()) == 1 && getShape(v.getType())[0] == 1)));
}

bool isPerTensorQuant(ONNXQuantizeLinearOp q) {
  return isScalarTensor(q.getYScale()) &&
         (isNoneValue(q.getYZeroPoint()) || isScalarTensor(q.getYZeroPoint()));
}

bool isPerTensorDequant(ONNXDequantizeLinearOp dq) {
  return isScalarTensor(dq.getXScale()) &&
         (isNoneValue(dq.getXZeroPoint()) ||
             isScalarTensor(dq.getXZeroPoint()));
}

IgnoreDiagnostic::IgnoreDiagnostic(DiagnosticEngine &diagEngine)
    : diagEngine(diagEngine) {
  id = diagEngine.registerHandler(
      [](mlir::Diagnostic & /*diag*/) { return success(); });
}

IgnoreDiagnostic::~IgnoreDiagnostic() {
  // Reset to the previous state.
  diagEngine.eraseHandler(id);
}

bool hasIntegerPowerExponent(ONNXPowOp *op, int64_t &exponentValue) {
  // Near-integer classification for approximate dequant / float noise
  // (aligned with xcompiler and quantized Constant path below).
  constexpr double kPowExponentNearIntegerTol = 1e-6;
  Value exponent = op->getY();
  // In case of QDQ quantized models: If exponent is from a DequantizeLinear op,
  // we want to check the dequantized value of the exponent
  if (auto dequantizeOp = mlir::dyn_cast_or_null<ONNXDequantizeLinearOp>(
          exponent.getDefiningOp())) {
    FailureOr<double> x = readScalarConstant(dequantizeOp.getX());
    FailureOr<double> scale = readScalarConstant(dequantizeOp.getXScale());
    FailureOr<double> zeroPoint =
        readScalarConstant(dequantizeOp.getXZeroPoint());
    if (failed(x) || failed(scale) || failed(zeroPoint))
      return false;

    // Calculate dequantized value for exponent (This is an approximation and
    // isn't expected to match the actual calculation done by the
    // DequantizeLinear op. However, it should be good enough for checking that
    // the exponent is an integer)
    double dequantizedExponent = (*x - *zeroPoint) * (*scale);
    double nearest = std::round(dequantizedExponent);
    if (std::fabs(dequantizedExponent - nearest) > kPowExponentNearIntegerTol)
      return false;
    exponentValue = static_cast<int64_t>(nearest);
    return true;
  }

  if (!getONNXConstantOp(exponent))
    return false;
  ElementsAttr elementAttr = getElementAttributeFromONNXValue(exponent);
  if (!elementAttr || elementAttr.getNumElements() != 1)
    return false;

  Type elementType = elementAttr.getElementType();
  // Quantized onnx.Constant: storage does not match the real exponent; allow a
  // small tolerance when classifying as an integer (xcompiler uses 1e-6).
  if (hasQuantizedElementType(exponent)) {
    double realScalar = getScalarValue<double>(elementAttr, exponent.getType());
    double nearest = std::round(realScalar);
    if (std::fabs(realScalar - nearest) > kPowExponentNearIntegerTol)
      return false;
    exponentValue = static_cast<int64_t>(nearest);
    return true;
  } else if (mlir::isa<FloatType>(elementType)) {
    double floatVal = getScalarValue<double>(elementAttr, elementType);
    if (floatVal == ceil(floatVal)) {
      // We essentially have an integer value represented as a float.
      exponentValue = static_cast<int64_t>(floatVal);
      return true;
    }
  } else if (mlir::isa<IntegerType>(elementType)) {
    exponentValue = getScalarValue<int64_t>(elementAttr, elementType);
    return true;
  }
  // Other type, just fails.
  return false;
}

//===----------------------------------------------------------------------===//
// Support for ReshapeOp.
//===----------------------------------------------------------------------===//

// Return true if reshape does nothing, aka it returns the same as the input.
// Use dimAnalysis if provided.

bool isIdentityReshape(
    Value inputTensor, Value outputTensor, const DimAnalysis *dimAnalysis) {
  if (!hasShapeAndRank(inputTensor) || !hasShapeAndRank(outputTensor))
    return false;
  Type inputType = inputTensor.getType();
  Type outputType = outputTensor.getType();
  ArrayRef<int64_t> inputShape = getShape(inputType);
  ArrayRef<int64_t> outputShape = getShape(outputType);
  int64_t inputRank = inputShape.size();
  int64_t outputRank = outputShape.size();

  // Check if same rank.
  if (inputRank != outputRank)
    return false;

  // Check if same shape in the sense that both dimensions at the same index
  // must be both static or dynamic. Otherwise, written rules may fail with the
  // following error due to shape mismatched:
  // ```
  // error: failed to materialize conversion for result #0 of operation
  // 'onnx.Reshape' that remained live after conversion
  // ```
  if (inputShape != outputShape)
    return false;

  // Reshape is an identity if at least (N-1) out of N dimensions are equal. We
  // don't need to care about the different dimension, it is maybe because of
  // DimAnalysis failed to handle it.
  int nSameDims = 0;
  for (int64_t i = 0; i < inputRank; ++i) {
    if (inputShape[i] != ShapedType::kDynamic &&
        inputShape[i] == outputShape[i])
      nSameDims++;
    else if (dimAnalysis &&
             dimAnalysis->sameDim(inputTensor, i, outputTensor, i))
      nSameDims++;
  }
  // Its basically ok to miss one as it then must be equal.
  if (nSameDims >= inputRank - 1)
    return true;

  return false;
}

bool isIdentityReshape(
    ONNXReshapeOp reshapeOp, const DimAnalysis *dimAnalysis) {
  // Check if ranked and shaped.
  Value inputTensor = reshapeOp.getData();
  Value outputTensor = reshapeOp.getReshaped();
  return isIdentityReshape(inputTensor, outputTensor, dimAnalysis);
}

// True if the composite DQ->Q maps every representable storage integer back to
// within maxDiff codes, judging scale and zero-point jointly. Rounding matches
// the QuantizeLinear lowering: round-to-nearest-even of (x / scale), then add
// the zero-point. Only per-tensor (splat) qparams over 8/16-bit integer storage
// are supported; anything else returns false.
static bool isQDQWithinRoundTripTolerance(mlir::Type storageElemType,
    ElementsAttr dqScale, ElementsAttr dqZp, ElementsAttr qScale,
    ElementsAttr qZp, int64_t maxDiff) {
  assert(maxDiff >= 0 && "maxDiff must be non-negative");

  auto storageType = mlir::dyn_cast<IntegerType>(storageElemType);
  if (!storageType)
    return false;
  // 8/16-bit storage only; wider would scan billions of values.
  unsigned width = storageType.getWidth();
  if (width > 16)
    return false;
  // Per-tensor qparams only, so getSplatValue below is always valid.
  if (!dqScale.isSplat() || !dqZp.isSplat() || !qScale.isSplat() ||
      !qZp.isSplat())
    return false;

  bool isSigned = !storageType.isUnsignedInteger();
  int64_t storageMin =
      mlir::quant::QuantizedType::getDefaultMinimumForInteger(isSigned, width);
  int64_t storageMax =
      mlir::quant::QuantizedType::getDefaultMaximumForInteger(isSigned, width);
  auto readZp = [isSigned](ElementsAttr zp) {
    APInt v = zp.getSplatValue<APInt>();
    return isSigned ? v.getSExtValue() : static_cast<int64_t>(v.getZExtValue());
  };
  double inScale = dqScale.getSplatValue<APFloat>().convertToDouble();
  double outScale = qScale.getSplatValue<APFloat>().convertToDouble();
  int64_t inZp = readZp(dqZp), outZp = readZp(qZp);

  // A zero / subnormal / non-finite scale cannot describe an invertible DQ->Q.
  if (!std::isnormal(inScale) || !std::isnormal(outScale))
    return false;

  // Round-half-to-even, matching ONNX QuantizeLinear and independent of the
  // global FP rounding mode.
  auto roundToEven = [](double v) {
    double lower = std::floor(v);
    double frac = v - lower;
    if (frac < 0.5)
      return lower;
    if (frac > 0.5)
      return lower + 1.0;
    return (std::fmod(lower, 2.0) == 0.0) ? lower : lower + 1.0; // tie -> even
  };

  // All arithmetic is in double precision rather than the model's DQ output
  // type (f32, f16, or bf16). This avoids introducing extra rounding noise
  // into the check itself, so maxDiff reflects only the scale/zero-point
  // mismatch and not the precision of the intermediate float representation.
  const double minD = static_cast<double>(storageMin);
  const double maxD = static_cast<double>(storageMax);
  const double outZpD = static_cast<double>(outZp);
  for (int64_t x = storageMin; x <= storageMax; ++x) {
    double dequant = (static_cast<double>(x) - inZp) * inScale;
    // Clamp in the double domain: with an extreme scale ratio the rounded
    // quotient can exceed int64, and casting an out-of-range double is UB.
    double roundTrip =
        std::clamp(roundToEven(dequant / outScale) + outZpD, minD, maxD);
    int64_t diff = static_cast<int64_t>(roundTrip) - x; // within storage range
    if (diff > maxDiff || diff < -maxDiff)
      return false;
  }
  return true;
}

bool isDequantQuantSame(mlir::ONNXDequantizeLinearOp dqOp,
    mlir::ONNXQuantizeLinearOp qOp, int64_t maxRoundTripDiff) {
  if (qOp.getPrecision() != onnx::TensorProto::UNDEFINED ||
      dqOp.getOutputDtype() != onnx::TensorProto::UNDEFINED ||
      !getElementTypeOrSelf(qOp.getYScale()).isF32() ||
      !getElementTypeOrSelf(dqOp.getXScale()).isF32())
    return false;
  // Helper lambda to check if a value is a scalar (rank 0 or shape [1]).
  auto isScalar = [](Value v) -> bool {
    if (!v)
      return true; // Treat absent optional values as scalar
    auto tensorType = mlir::dyn_cast<ShapedType>(v.getType());
    if (!tensorType)
      return false;
    // Scalar if rank 0 or has exactly one element
    return tensorType.getRank() == 0 ||
           (tensorType.hasStaticShape() && tensorType.getNumElements() == 1);
  };

  // 1. Check if both DQ and Q have scalar scales and zero points.
  bool dqHasScalarParams =
      isScalar(dqOp.getXScale()) && isScalar(dqOp.getXZeroPoint());
  bool qHasScalarParams =
      isScalar(qOp.getYScale()) && isScalar(qOp.getYZeroPoint());
  bool bothHaveScalarParams = dqHasScalarParams && qHasScalarParams;

  if (!bothHaveScalarParams && (qOp.getAxis() != dqOp.getAxis() ||
                                   qOp.getBlockSize() != dqOp.getBlockSize()))
    return false;

  // 2. Fetch zero-point attrs (null-check only; value comparison is mode-
  //    dependent below).
  auto zpAttr1 = getElementAttributeFromONNXValue(dqOp.getXZeroPoint());
  auto zpAttr2 = getElementAttributeFromONNXValue(qOp.getYZeroPoint());
  if (!zpAttr1 || !zpAttr2)
    return false;

  // 3. Fetch scale attrs.
  auto scaleAttr1 = getElementAttributeFromONNXValue(dqOp.getXScale());
  auto scaleAttr2 = getElementAttributeFromONNXValue(qOp.getYScale());
  if (!scaleAttr1 || !scaleAttr2)
    return false;

  // Fast path: bit-identical scale and zero-point is unconditionally a no-op.
  // Only run the round-trip scan when params differ (tolerant mode) or reject
  // immediately (exact mode).
  bool paramsIdentical =
      (zpAttr1 == zpAttr2 ||
          compareValueFromElementAttribute(zpAttr1, zpAttr2)) &&
      (scaleAttr1 == scaleAttr2 ||
          compareValueFromElementAttribute(scaleAttr1, scaleAttr2));
  if (!paramsIdentical) {
    // exact mode or non-scalar: params must match exactly. If not return false.
    if (!(maxRoundTripDiff > 0 && bothHaveScalarParams))
      return false;
    // Tolerant: scale and zero-point judged jointly by the round-trip.
    if (!isQDQWithinRoundTripTolerance(
            getElementTypeOrSelf(dqOp.getX().getType()), scaleAttr1, zpAttr1,
            scaleAttr2, zpAttr2, maxRoundTripDiff))
      return false;
  }

  // 4. Check data type consistency of the entire DQ->Q chain.
  // The original quantized type before DQ must match the final quantized
  // type after Q.
  auto dqInTypeOp = dqOp.getX().getType();
  auto qOutTypeOp = qOp.getResult().getType();

  if (auto dqInTensorType = mlir::dyn_cast<TensorType>(dqInTypeOp)) {
    if (auto qOutTensorType = mlir::dyn_cast<TensorType>(qOutTypeOp)) {
      if (qOutTensorType.getElementType() != dqInTensorType.getElementType()) {
        return false;
      }
    } else {
      return false;
    }
  } else {
    return false;
  }
  return true;
}

bool hasBoolElementType(Type type) {
  return type && getElementTypeOrSelf(type).isSignlessInteger(1);
}

bool hasBoolElementType(Value value) {
  return value && hasBoolElementType(value.getType());
}

bool hasIntegerElementType(Type type) {
  return type && isa<IntegerType>(getElementTypeOrSelf(type));
}

bool hasIntegerElementType(Value value) {
  return value && hasIntegerElementType(value.getType());
}

bool hasNonBoolIntegerElementType(Type type) {
  if (!type)
    return false;
  auto integerType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
  return integerType && integerType.getWidth() > 1;
}

bool hasNonBoolIntegerElementType(Value value) {
  return value && hasNonBoolIntegerElementType(value.getType());
}

bool hasSignedOrSignlessIntegerElementType(Type type) {
  if (!type)
    return false;
  auto integerType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
  return integerType && !integerType.isUnsigned() && integerType.getWidth() > 1;
}

bool hasSignedOrSignlessIntegerElementType(Value value) {
  return value && hasSignedOrSignlessIntegerElementType(value.getType());
}

bool hasFloatElementType(Type type) {
  return type && isa<FloatType>(getElementTypeOrSelf(type));
}

bool hasFloatElementType(Value value) {
  return value && hasFloatElementType(value.getType());
}

bool hasFloatOrIntegerElementType(Type type) {
  return hasFloatElementType(type) || hasIntegerElementType(type);
}

bool hasFloatOrIntegerElementType(Value value) {
  return value && hasFloatOrIntegerElementType(value.getType());
}

bool hasFloatOrSignedOrSignlessIntegerElementType(Type type) {
  return hasFloatElementType(type) ||
         hasSignedOrSignlessIntegerElementType(type);
}

bool hasFloatOrSignedOrSignlessIntegerElementType(Value value) {
  return value && hasFloatOrSignedOrSignlessIntegerElementType(value.getType());
}

bool hasQuantizedElementType(Type type) {
  return type && isa<quant::QuantizedType>(getElementTypeOrSelf(type));
}

bool hasQuantizedElementType(Value value) {
  if (!value || isNoneValue(value))
    return false;
  return hasQuantizedElementType(value.getType());
}

bool hasQuantizedOperandsOrResults(Operation *op) {
  if (!op)
    return false;
  for (Value operand : op->getOperands())
    if (hasQuantizedElementType(operand))
      return true;
  for (Value result : op->getResults())
    if (hasQuantizedElementType(result))
      return true;
  return false;
}

//===----------------------------------------------------------------------===//
// Support for location.
//===----------------------------------------------------------------------===//

// We may try to relate the node names generated by the instrumentation
// with the node names printed by opt-report. Thus it is key to keep the
// code that generates these node name in sync.
//
// The code are found here:
// 1) `matchAndRewrite` from `src/Conversion/KrnlToLLVM/KrnlInstrument.cpp`
// 2) `getNodeNameInPresenceOfOpt` from
//    `src/Dialect/ONNX/ONNXOps/OpHelper.cpp`

std::string getNodeNameInPresenceOfOpt(Operation *op, bool useFileLine) {
  auto getNameFromFileLineLoc = [](FileLineColLoc loc, std::string &name,
                                    std::string postfix = "") {
    std::string filename =
        llvm::sys::path::filename(loc.getFilename().str()).str();
    name += filename + ":" + std::to_string(loc.getLine()) + postfix;
  };

  StringAttr nodeName;
  // Try with op onnx_node_name attribute.
  nodeName = op->getAttrOfType<StringAttr>("onnx_node_name");
  if (nodeName) {
    return nodeName.str();
  }
  // Try with op location.
  Location loc = op->getLoc();
  if (auto nameLoc = mlir::dyn_cast<NameLoc>(loc)) {
    return nameLoc.getName().str();
  }
  if (auto fusedLoc = mlir::dyn_cast<FusedLoc>(loc)) {
    // Combine each location name and set it as nodeName.
    std::string name;
    for (Location locIt : fusedLoc.getLocations()) {
      if (auto nameLocIt = mlir::dyn_cast<NameLoc>(locIt))
        name += nameLocIt.getName().str() + "-";
      else if (useFileLine) {
        if (auto fileLineColLoc = mlir::dyn_cast<FileLineColLoc>(locIt)) {
          getNameFromFileLineLoc(fileLineColLoc, name, "-");
        }
      }
    }
    if (name.empty())
      name = "NOTSET";
    else
      name.pop_back(); // remove last "-"
    return name;
  }
  if (useFileLine) {
    if (auto fileLineColLoc = mlir::dyn_cast<FileLineColLoc>(loc)) {
      std::string name = "";
      getNameFromFileLineLoc(fileLineColLoc, name);
      return name;
    }
  }
  return "NOTSET";
}

//===----------------------------------------------------------------------===//
// Support for DenseElementsAttr.
//===----------------------------------------------------------------------===//

bool isElementAttrUninitializedDenseResource(ElementsAttr elementsAttr) {
  const auto denseResourceElementsAttr =
      mlir::dyn_cast<DenseResourceElementsAttr>(elementsAttr);
  return denseResourceElementsAttr &&
         !denseResourceElementsAttr.getRawHandle().getBlob();
}
} // namespace onnx_mlir
