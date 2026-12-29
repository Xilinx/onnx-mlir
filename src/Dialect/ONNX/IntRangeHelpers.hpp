/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef ONNX_MLIR_INT_RANGE_HELPERS_H
#define ONNX_MLIR_INT_RANGE_HELPERS_H

#include "src/Dialect/ONNX/ElementsAttr/ElementsAttrHelper.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <optional>

namespace onnx_mlir::intrange_detail {

/// Intersect the signed and unsigned bit-pattern bounds. Returns std::nullopt
/// when no bit pattern satisfies both ranges.
inline std::optional<mlir::ConstantIntRanges> intersectIntRanges(
    const mlir::ConstantIntRanges &lhs, const mlir::ConstantIntRanges &rhs) {
  using llvm::APInt;
  using mlir::ConstantIntRanges;
  unsigned width = lhs.umin().getBitWidth();
  if (width == 0 || rhs.umin().getBitWidth() != width)
    return std::nullopt;

  APInt uLo = llvm::APIntOps::umax(lhs.umin(), rhs.umin());
  APInt uHi = llvm::APIntOps::umin(lhs.umax(), rhs.umax());
  APInt sLo = llvm::APIntOps::smax(lhs.smin(), rhs.smin());
  APInt sHi = llvm::APIntOps::smin(lhs.smax(), rhs.smax());

  if (uLo.ugt(uHi) || sLo.sgt(sHi))
    return std::nullopt;

  // Split the signed interval [sLo, sHi] at 0 into at most two contiguous
  // unsigned intervals and intersect each piece with [uLo, uHi].
  bool hasPos = false;
  APInt posLo(width, 0), posHi(width, 0);
  if (sHi.isNonNegative()) {
    APInt pLo = sLo.isNonNegative() ? sLo : APInt::getZero(width);
    posLo = llvm::APIntOps::umax(pLo, uLo);
    posHi = llvm::APIntOps::umin(sHi, uHi);
    hasPos = posLo.ule(posHi);
  }

  bool hasNeg = false;
  APInt negLo(width, 0), negHi(width, 0);
  if (sLo.isNegative()) {
    APInt nHi = sHi.isNegative() ? sHi : APInt::getAllOnes(width);
    negLo = llvm::APIntOps::umax(sLo, uLo);
    negHi = llvm::APIntOps::umin(nHi, uHi);
    hasNeg = negLo.ule(negHi);
  }

  if (!hasPos && !hasNeg)
    return std::nullopt;
  if (hasPos && !hasNeg)
    return ConstantIntRanges{posLo, posHi, posLo, posHi};
  if (!hasPos && hasNeg)
    return ConstantIntRanges{negLo, negHi, negLo, negHi};
  // Both non-negative [posLo, posHi] and negative [negLo, negHi] bit patterns
  // survive. Unsigned hull spans posLo..negHi; signed hull spans negLo..posHi.
  return ConstantIntRanges{posLo, negHi, negLo, posHi};
}

/// Fixed-width addition of two ranges. Constants fold exactly, even when the
/// sum wraps in both signed and unsigned arithmetic.
inline mlir::ConstantIntRanges addRanges(
    const mlir::ConstantIntRanges &lhs, const mlir::ConstantIntRanges &rhs) {
  auto lhsCst = lhs.getConstantValue(), rhsCst = rhs.getConstantValue();
  if (lhsCst && rhsCst)
    return mlir::ConstantIntRanges::constant(*lhsCst + *rhsCst);
  return mlir::intrange::inferAdd({lhs, rhs});
}

/// Fixed-width subtraction of two ranges. Constants fold exactly, even when
/// the difference wraps in both signed and unsigned arithmetic.
inline mlir::ConstantIntRanges subRanges(
    const mlir::ConstantIntRanges &lhs, const mlir::ConstantIntRanges &rhs) {
  auto lhsCst = lhs.getConstantValue(), rhsCst = rhs.getConstantValue();
  if (lhsCst && rhsCst)
    return mlir::ConstantIntRanges::constant(*lhsCst - *rhsCst);
  return mlir::intrange::inferSub({lhs, rhs});
}

/// Zero- or sign-extend an integer range to `destWidth`.
inline mlir::ConstantIntRanges extendRange(
    const mlir::ConstantIntRanges &range, unsigned destWidth, bool isUnsigned) {
  return isUnsigned ? mlir::intrange::extUIRange(range, destWidth)
                    : mlir::intrange::extSIRange(range, destWidth);
}

/// ONNX Clip forward range semantics: `min(max(input, minRange), maxRange)`.
inline mlir::ConstantIntRanges clipRanges(mlir::ConstantIntRanges input,
    const std::optional<mlir::ConstantIntRanges> &minRange,
    const std::optional<mlir::ConstantIntRanges> &maxRange, bool isUnsigned) {
  if (minRange) {
    const mlir::ConstantIntRanges args[] = {input, *minRange};
    input = isUnsigned ? mlir::intrange::inferMaxU(args)
                       : mlir::intrange::inferMaxS(args);
  }
  if (maxRange) {
    const mlir::ConstantIntRanges args[] = {input, *maxRange};
    input = isUnsigned ? mlir::intrange::inferMinU(args)
                       : mlir::intrange::inferMinS(args);
  }
  return input;
}

inline bool isSupportedPadMode(llvm::StringRef mode) {
  return mode == "constant" || mode == "reflect" || mode == "edge" ||
         mode == "wrap";
}

inline bool isUnsignedIntType(mlir::Type type) {
  auto intType =
      mlir::cast<mlir::IntegerType>(mlir::getElementTypeOrSelf(type));
  return intType.isUnsigned() || intType.getWidth() == 1;
}

inline bool isUnsignedIntValue(mlir::Value value) {
  return isUnsignedIntType(value.getType());
}

inline std::optional<mlir::ConstantIntRanges> integerElementsRange(
    mlir::ElementsAttr elements) {
  auto type = elements
                  ? mlir::dyn_cast<mlir::IntegerType>(elements.getElementType())
                  : mlir::IntegerType();
  if (!type || elements.size() == 0)
    return std::nullopt;
  if (elements.isSplat())
    return mlir::ConstantIntRanges::constant(
        elements.getSplatValue<llvm::APInt>());

  unsigned width = type.getWidth();
  bool unsignedType = type.isUnsigned() || width == 1;
  // Reuse the bulk integer views for ONNX's usual storage types, including
  // disposable constants. Dense attributes also allow other integer widths.
  if (width == 4 || width == 8 || width == 16 || width == 32 || width == 64) {
    auto bounds = getIntegerElementRanges(elements);
    return mlir::ConstantIntRanges::range(
        bounds.front().min, bounds.front().max, !unsignedType);
  }
  llvm::APInt lo = unsignedType ? llvm::APInt::getMinValue(width)
                                : llvm::APInt::getSignedMinValue(width);
  llvm::APInt hi = lo;
  bool first = true;
  for (const llvm::APInt &value : elements.getValues<llvm::APInt>()) {
    if (first) {
      lo = hi = value;
      first = false;
    } else {
      lo = unsignedType ? llvm::APIntOps::umin(lo, value)
                        : llvm::APIntOps::smin(lo, value);
      hi = unsignedType ? llvm::APIntOps::umax(hi, value)
                        : llvm::APIntOps::smax(hi, value);
    }
  }
  return mlir::ConstantIntRanges::range(lo, hi, !unsignedType);
}

inline std::optional<mlir::ConstantIntRanges> constantIntValueRange(
    mlir::Value value) {
  unsigned resultWidth =
      mlir::ConstantIntRanges::getStorageBitwidth(value.getType());
  if (resultWidth == 0)
    return std::nullopt;
  if (auto range =
          integerElementsRange(getDenseOrDisposableConstLikeElements(value));
      range && range->smin().getBitWidth() == resultWidth)
    return *range;
  auto constant = value.getDefiningOp<mlir::ONNXConstantOp>();
  if (!constant)
    return std::nullopt;
  if (auto attr = constant.getValueIntAttr();
      attr && attr.getValue().getBitWidth() == resultWidth)
    return mlir::ConstantIntRanges::constant(attr.getValue());
  if (auto values = constant.getValueIntsAttr();
      resultWidth == 64 && values && !values.empty()) {
    int64_t lo = mlir::cast<mlir::IntegerAttr>(values[0]).getInt(), hi = lo;
    for (mlir::Attribute attr : values) {
      int64_t integer = mlir::cast<mlir::IntegerAttr>(attr).getInt();
      lo = std::min(lo, integer);
      hi = std::max(hi, integer);
    }
    return mlir::ConstantIntRanges::fromSigned(
        llvm::APInt(64, lo, true), llvm::APInt(64, hi, true));
  }
  return std::nullopt;
}

} // namespace onnx_mlir::intrange_detail

#endif // ONNX_MLIR_INT_RANGE_HELPERS_H
