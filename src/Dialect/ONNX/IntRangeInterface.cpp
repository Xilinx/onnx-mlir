/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/IntRangeInterface.hpp"

#include "src/Dialect/ONNX/ElementsAttr/ElementsAttrHelper.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"

#include <optional>
#include <type_traits>

using namespace mlir;

namespace onnx_mlir {
namespace {

using Range = ConstantIntRanges;
using Ranges = ArrayRef<IntegerValueRange>;

bool isUnsigned(Value value) {
  auto type = cast<IntegerType>(getElementTypeOrSelf(value.getType()));
  return type.isUnsigned() || type.getWidth() == 1;
}

/// Read only the data operands a model needs. Unknown shape operands do not
/// delay inference. An uninitialized data range remains uninitialized so a
/// later solver update can still establish a precise result.
IntegerValueRange operandRange(Operation *op, Ranges ranges, unsigned index) {
  Value value = op->getOperand(index);
  if (!isa<IntegerType>(getElementTypeOrSelf(value.getType())))
    return IntegerValueRange::getMaxRange(value);
  return ranges[index];
}

std::optional<Range> integerElementsRange(ElementsAttr elements) {
  auto type = elements ? dyn_cast<IntegerType>(elements.getElementType())
                       : IntegerType();
  if (!type || elements.size() == 0)
    return std::nullopt;
  if (elements.isSplat())
    return Range::constant(elements.getSplatValue<APInt>());

  unsigned width = type.getWidth();
  bool unsignedType = type.isUnsigned() || width == 1;
  // Reuse the bulk integer views for ONNX's usual storage types, including
  // disposable constants. Dense attributes also allow other integer widths.
  if (width == 4 || width == 8 || width == 16 || width == 32 || width == 64) {
    auto bounds = getIntegerElementRanges(elements);
    return Range::range(bounds.front().min, bounds.front().max, !unsignedType);
  }
  APInt lo = unsignedType ? APInt::getMinValue(width)
                          : APInt::getSignedMinValue(width);
  APInt hi = lo;
  bool first = true;
  for (const APInt &value : elements.getValues<APInt>()) {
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
  return Range::range(lo, hi, !unsignedType);
}

/// Construct a nonnegative range without truncating a shape-derived bound.
IntegerValueRange indexRange(Value result, int64_t bound) {
  unsigned width = Range::getStorageBitwidth(result.getType());
  APInt upper(64, bound);
  if (bound < 0 || upper.getActiveBits() > width - !isUnsigned(result))
    return IntegerValueRange::getMaxRange(result);
  return Range::fromUnsigned(APInt::getZero(width), upper.zextOrTrunc(width));
}

IntegerValueRange axisRange(Value result, Value input, int64_t axis) {
  auto type = dyn_cast<RankedTensorType>(input.getType());
  if (!type || axis < -type.getRank() || axis >= type.getRank())
    return IntegerValueRange::getMaxRange(result);
  if (axis < 0)
    axis += type.getRank();
  if (type.isDynamicDim(axis) || type.getDimSize(axis) <= 0)
    return IntegerValueRange::getMaxRange(result);
  return indexRange(result, type.getDimSize(axis) - 1);
}

std::optional<llvm::SmallBitVector> reductionAxes(
    int64_t rank, Value axesValue, bool noopWithEmptyAxes) {
  llvm::SmallBitVector axes(rank);
  if (isNoneValue(axesValue)) {
    if (!noopWithEmptyAxes)
      axes.set();
    return axes;
  }
  auto elements = getDenseOrDisposableConstLikeElements(axesValue);
  if (!elements || cast<RankedTensorType>(elements.getType()).getRank() != 1 ||
      !elements.getElementType().isInteger(64))
    return std::nullopt;
  auto addAxis = [&](int64_t axis) {
    if (axis < -rank || axis >= rank)
      return false;
    axes.set(axis < 0 ? axis + rank : axis);
    return true;
  };
  if (elements.size() && elements.isSplat()) {
    if (!addAxis(elements.getSplatValue<int64_t>()))
      return std::nullopt;
  } else {
    for (int64_t axis : elements.getValues<int64_t>())
      if (!addAxis(axis))
        return std::nullopt;
  }
  if (axes.none() && !noopWithEmptyAxes)
    axes.set();
  return axes;
}

template <typename Model, typename OpTy>
struct IntRangeModel : InferIntRangeInterface::ExternalModel<Model, OpTy> {
  void inferResultRanges(Operation *op, ArrayRef<Range> ranges,
      SetIntRangeFn setResultRanges) const {
    auto optionalRanges = llvm::to_vector_of<IntegerValueRange>(ranges);
    inferResultRangesFromOptional(
        op, optionalRanges, [&](Value value, const IntegerValueRange &range) {
          if (!range.isUninitialized())
            setResultRanges(value, range.getValue());
        });
  }

  void inferResultRangesFromOptional(
      Operation *op, Ranges ranges, SetIntLatticeFn setResultRanges) const {
    assert(ranges.size() == op->getNumOperands());
    for (Value result : op->getResults()) {
      if (isa<IntegerType>(getElementTypeOrSelf(result.getType())))
        setResultRanges(result, Model::infer(op, result, ranges));
      else
        setResultRanges(result, IntegerValueRange::getMaxRange(result));
    }
  }
};

template <typename OpTy>
struct ForwardModel : IntRangeModel<ForwardModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    if (getElementTypeOrSelf(op->getOperand(0).getType()) !=
        getElementTypeOrSelf(result.getType()))
      return IntegerValueRange::getMaxRange(result);
    return operandRange(op, ranges, 0);
  }
};

struct ConstantModel : IntRangeModel<ConstantModel, ONNXConstantOp> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges) {
    unsigned resultWidth = Range::getStorageBitwidth(result.getType());
    if (auto range =
            integerElementsRange(getDenseOrDisposableConstLikeElements(result));
        range && range->smin().getBitWidth() == resultWidth)
      return *range;
    auto constant = cast<ONNXConstantOp>(op);
    if (auto value = constant.getValueIntAttr();
        value && value.getValue().getBitWidth() == resultWidth)
      return Range::constant(value.getValue());
    if (auto values = constant.getValueIntsAttr();
        resultWidth == 64 && values && !values.empty()) {
      int64_t lo = cast<IntegerAttr>(values[0]).getInt(), hi = lo;
      for (Attribute value : values) {
        int64_t integer = cast<IntegerAttr>(value).getInt();
        lo = std::min(lo, integer);
        hi = std::max(hi, integer);
      }
      return Range::fromSigned(APInt(64, lo, true), APInt(64, hi, true));
    }
    return IntegerValueRange::getMaxRange(result);
  }
};

/// Recognize x - (x / c) * c for nonnegative x and positive constant c.
/// This equals the remainder x mod c, which lies in [0, c - 1]. Intersecting
/// with plain subtraction bounds avoids loosening ranges when x < c.
std::optional<Range> quotientRemainderRange(ONNXSubOp sub, const Range &input) {
  auto mul = sub.getB().getDefiningOp<ONNXMulOp>();
  auto div = mul ? mul.getA().getDefiningOp<ONNXDivOp>() : ONNXDivOp();
  if (!div || div.getA() != sub.getA() || div.getB() != mul.getB() ||
      (!isUnsigned(sub.getA()) && input.smin().isNegative()))
    return std::nullopt;
  auto divisor =
      integerElementsRange(getDenseOrDisposableConstLikeElements(div.getB()));
  auto constant = divisor ? divisor->getConstantValue() : std::nullopt;
  if (!constant || constant->isZero() ||
      (!isUnsigned(div.getB()) && constant->isNegative()))
    return std::nullopt;
  // For nonnegative x and positive c, x - (x / c) * c is in [0, c - 1].
  return Range::fromUnsigned(
      APInt::getZero(constant->getBitWidth()), *constant - 1);
}

template <typename OpTy>
struct ArithmeticModel : IntRangeModel<ArithmeticModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    auto lhs = operandRange(op, ranges, 0);
    auto rhs = operandRange(op, ranges, 1);
    if (lhs.isUninitialized() || rhs.isUninitialized())
      return IntegerValueRange();
    const Range args[] = {lhs.getValue(), rhs.getValue()};
    if constexpr (std::is_same_v<OpTy, ONNXAddOp>)
      return intrange::inferAdd(args);
    if constexpr (std::is_same_v<OpTy, ONNXSubOp>) {
      Range subRange = intrange::inferSub(args);
      if (auto range = quotientRemainderRange(cast<ONNXSubOp>(op), args[0])) {
        Range narrowed = range->intersection(subRange);
        if (narrowed.umin().ule(narrowed.umax()) &&
            narrowed.smin().sle(narrowed.smax()))
          return narrowed;
      }
      return subRange;
    }
    if constexpr (std::is_same_v<OpTy, ONNXMulOp>)
      return intrange::inferMul(args);
    if constexpr (std::is_same_v<OpTy, ONNXDivOp>)
      return isUnsigned(result) ? intrange::inferDivU(args)
                                : intrange::inferDivS(args);
    if constexpr (std::is_same_v<OpTy, ONNXModOp>) {
      if (isUnsigned(result))
        return intrange::inferRemU(args);
      if (cast<ONNXModOp>(op).getFmod() != 0)
        return intrange::inferRemS(args);
      // Floor remainder equals truncating remainder when dividend and divisor
      // have matching signs (nonnegative quotient).
      if ((args[0].smin().isNonNegative() &&
              args[1].smin().isStrictlyPositive()) ||
          (args[0].smax().isNonPositive() && args[1].smax().isNegative()))
        return intrange::inferRemS(args);
      if (args[1].smin().isStrictlyPositive())
        return Range::fromSigned(
            APInt::getZero(args[1].smax().getBitWidth()), args[1].smax() - 1);
      if (args[1].smax().isNegative())
        return Range::fromSigned(
            args[1].smin() + 1, APInt::getZero(args[1].smin().getBitWidth()));
    }
    return IntegerValueRange::getMaxRange(result);
  }
};

template <typename OpTy>
struct MinMaxModel : IntRangeModel<MinMaxModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    if (op->getNumOperands() == 0)
      return IntegerValueRange::getMaxRange(result);
    auto range = operandRange(op, ranges, 0);
    if (range.isUninitialized())
      return IntegerValueRange();
    for (unsigned i = 1; i < op->getNumOperands(); ++i) {
      auto other = operandRange(op, ranges, i);
      if (other.isUninitialized())
        return IntegerValueRange();
      const Range args[] = {range.getValue(), other.getValue()};
      if constexpr (std::is_same_v<OpTy, ONNXMinOp>)
        range = isUnsigned(result) ? intrange::inferMinU(args)
                                   : intrange::inferMinS(args);
      else
        range = isUnsigned(result) ? intrange::inferMaxU(args)
                                   : intrange::inferMaxS(args);
    }
    return range;
  }
};

IntegerValueRange unionRanges(
    Operation *op, Value result, Ranges ranges, ArrayRef<unsigned> indices) {
  if (indices.empty())
    return IntegerValueRange::getMaxRange(result);
  auto range = operandRange(op, ranges, indices.front());
  if (range.isUninitialized())
    return IntegerValueRange();
  for (unsigned index : indices.drop_front()) {
    auto other = operandRange(op, ranges, index);
    if (other.isUninitialized())
      return IntegerValueRange();
    range = range.getValue().rangeUnion(other.getValue());
  }
  return range;
}

template <typename OpTy>
struct UnionModel : IntRangeModel<UnionModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    if constexpr (std::is_same_v<OpTy, ONNXWhereOp>)
      return unionRanges(op, result, ranges, {1, 2});
    if constexpr (std::is_same_v<OpTy, ONNXScatterElementsOp>) {
      StringRef reduction = cast<ONNXScatterElementsOp>(op).getReduction();
      if (reduction != "none" && reduction != "min" && reduction != "max")
        return IntegerValueRange::getMaxRange(result);
      return unionRanges(op, result, ranges, {0, 2});
    }
    SmallVector<unsigned> indices;
    for (unsigned i = 0; i < op->getNumOperands(); ++i)
      indices.push_back(i);
    return unionRanges(op, result, ranges, indices);
  }
};

template <typename OpTy>
struct ComparisonModel : IntRangeModel<ComparisonModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *, Value result, Ranges) {
    return indexRange(result, 1);
  }
};

template <typename OpTy>
struct UnaryModel : IntRangeModel<UnaryModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    auto input = operandRange(op, ranges, 0);
    if (input.isUninitialized())
      return IntegerValueRange();
    const Range &range = input.getValue();
    unsigned width = Range::getStorageBitwidth(result.getType());
    if constexpr (std::is_same_v<OpTy, ONNXSignOp>) {
      if (isUnsigned(result))
        return Range::fromUnsigned(APInt(width, !range.umin().isZero()),
            APInt(width, !range.umax().isZero()));
      auto sign = [width](const APInt &value) {
        return APInt(width, value.isNegative() ? -1 : !value.isZero(), true);
      };
      return Range::fromSigned(sign(range.smin()), sign(range.smax()));
    }
    if (isUnsigned(result) || range.smin().isNonNegative())
      return input;
    // abs(INT_MIN) is not a representable positive signed integer.
    if (range.smin().isMinSignedValue())
      return IntegerValueRange::getMaxRange(result);
    if (range.smax().isNegative())
      return Range::fromSigned(-range.smax(), -range.smin());
    return Range::fromSigned(APInt::getZero(width),
        llvm::APIntOps::smax(-range.smin(), range.smax()));
  }
};

struct CastModel : IntRangeModel<CastModel, ONNXCastOp> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    auto source = dyn_cast<IntegerType>(
        getElementTypeOrSelf(op->getOperand(0).getType()));
    if (!source)
      return IntegerValueRange::getMaxRange(result);
    auto input = operandRange(op, ranges, 0);
    if (input.isUninitialized())
      return IntegerValueRange();
    unsigned width = Range::getStorageBitwidth(result.getType());
    if (width == 1)
      return indexRange(result, 1);
    if (width < source.getWidth())
      return intrange::truncRange(input.getValue(), width);
    if (width > source.getWidth())
      return isUnsigned(op->getOperand(0))
                 ? intrange::extUIRange(input.getValue(), width)
                 : intrange::extSIRange(input.getValue(), width);
    return input;
  }
};

struct ClipModel : IntRangeModel<ClipModel, ONNXClipOp> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    auto range = operandRange(op, ranges, 0);
    if (range.isUninitialized())
      return IntegerValueRange();
    for (unsigned i = 1; i <= 2; ++i) {
      if (isNoneValue(op->getOperand(i)))
        continue;
      auto limit = operandRange(op, ranges, i);
      if (limit.isUninitialized())
        return IntegerValueRange();
      const Range args[] = {range.getValue(), limit.getValue()};
      if (i == 1)
        range = isUnsigned(result) ? intrange::inferMaxU(args)
                                   : intrange::inferMaxS(args);
      else
        range = isUnsigned(result) ? intrange::inferMinU(args)
                                   : intrange::inferMinS(args);
    }
    return range;
  }
};

struct PadModel : IntRangeModel<PadModel, ONNXPadOp> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    StringRef mode = cast<ONNXPadOp>(op).getMode();
    if (mode != "constant" && mode != "reflect" && mode != "edge" &&
        mode != "wrap")
      return IntegerValueRange::getMaxRange(result);
    auto input = operandRange(op, ranges, 0);
    if (input.isUninitialized())
      return IntegerValueRange();
    if (mode != "constant")
      return input;
    if (!isNoneValue(op->getOperand(2)))
      return unionRanges(op, result, ranges, {0, 2});
    return input.getValue().rangeUnion(Range::constant(
        APInt::getZero(Range::getStorageBitwidth(result.getType()))));
  }
};

struct TopKModel : IntRangeModel<TopKModel, ONNXTopKOp> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    auto topk = cast<ONNXTopKOp>(op);
    if (result == topk.getIndices())
      return axisRange(result, topk.getX(), topk.getAxis());
    return operandRange(op, ranges, 0);
  }
};

template <typename OpTy>
struct ArgMinMaxModel : IntRangeModel<ArgMinMaxModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges) {
    auto arg = cast<OpTy>(op);
    return axisRange(result, arg.getData(), arg.getAxis());
  }
};

template <typename OpTy>
struct ReduceExtremumModel : IntRangeModel<ReduceExtremumModel<OpTy>, OpTy> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    auto reduce = cast<OpTy>(op);
    auto type = dyn_cast<RankedTensorType>(reduce.getData().getType());
    if (!type)
      return IntegerValueRange::getMaxRange(result);
    // Empty extrema may yield a dtype-dependent identity outside input bounds.
    bool nonempty =
        llvm::all_of(type.getShape(), [](int64_t size) { return size > 0; });
    if (!nonempty) {
      auto axes = reductionAxes(
          type.getRank(), reduce.getAxes(), reduce.getNoopWithEmptyAxes());
      nonempty = axes && llvm::all_of(axes->set_bits(), [type](unsigned axis) {
        return type.getDimSize(axis) > 0;
      });
    }
    return nonempty ? operandRange(op, ranges, 0)
                    : IntegerValueRange::getMaxRange(result);
  }
};

struct ReduceSumModel : IntRangeModel<ReduceSumModel, ONNXReduceSumOp> {
  static IntegerValueRange infer(Operation *op, Value result, Ranges ranges) {
    auto reduce = cast<ONNXReduceSumOp>(op);
    auto type = dyn_cast<RankedTensorType>(reduce.getData().getType());
    if (!type)
      return IntegerValueRange::getMaxRange(result);
    auto axes = reductionAxes(
        type.getRank(), reduce.getAxes(), reduce.getNoopWithEmptyAxes());
    if (!axes)
      return IntegerValueRange::getMaxRange(result);
    unsigned width = Range::getStorageBitwidth(result.getType());
    for (unsigned axis : axes->set_bits())
      if (type.getDimSize(axis) == 0)
        return Range::constant(APInt::getZero(width));
    APInt count(64, 1);
    for (unsigned axis : axes->set_bits()) {
      if (type.isDynamicDim(axis))
        return IntegerValueRange::getMaxRange(result);
      bool overflow = false;
      count = count.smul_ov(APInt(64, type.getDimSize(axis)), overflow);
      if (overflow)
        return IntegerValueRange::getMaxRange(result);
    }
    auto input = operandRange(op, ranges, 0);
    if (input.isUninitialized())
      return IntegerValueRange();
    const Range &range = input.getValue();
    // Compute mathematical bounds in a domain large enough for the product.
    // If a sum can overflow its actual dtype, retain the full result range.
    unsigned workWidth = width + 64;
    APInt factor = count.zext(workWidth);
    bool unsignedType = isUnsigned(result);
    APInt lo = unsignedType ? range.umin().zext(workWidth)
                            : range.smin().sext(workWidth);
    APInt hi = unsignedType ? range.umax().zext(workWidth)
                            : range.smax().sext(workWidth);
    lo *= factor;
    hi *= factor;
    if (unsignedType ? !hi.isIntN(width)
                     : (!lo.isSignedIntN(width) || !hi.isSignedIntN(width)))
      return IntegerValueRange::getMaxRange(result);
    return Range::range(lo.trunc(width), hi.trunc(width), !unsignedType);
  }
};

} // namespace

void registerONNXIntRangeInterfaceExternalModels(DialectRegistry &registry) {
  registry.addExtension<ONNXDialect>(+[](MLIRContext *ctx,
                                          ONNXDialect * /*dialect*/) {
    ONNXConstantOp::attachInterface<ConstantModel>(*ctx);
    ONNXIdentityOp::attachInterface<ForwardModel<ONNXIdentityOp>>(*ctx);
    ONNXReshapeOp::attachInterface<ForwardModel<ONNXReshapeOp>>(*ctx);
    ONNXTransposeOp::attachInterface<ForwardModel<ONNXTransposeOp>>(*ctx);
    ONNXSqueezeOp::attachInterface<ForwardModel<ONNXSqueezeOp>>(*ctx);
    ONNXUnsqueezeOp::attachInterface<ForwardModel<ONNXUnsqueezeOp>>(*ctx);
    ONNXFlattenOp::attachInterface<ForwardModel<ONNXFlattenOp>>(*ctx);
    ONNXSliceOp::attachInterface<ForwardModel<ONNXSliceOp>>(*ctx);
    ONNXExpandOp::attachInterface<ForwardModel<ONNXExpandOp>>(*ctx);
    ONNXTileOp::attachInterface<ForwardModel<ONNXTileOp>>(*ctx);
    ONNXGatherOp::attachInterface<ForwardModel<ONNXGatherOp>>(*ctx);
    ONNXGatherElementsOp::attachInterface<ForwardModel<ONNXGatherElementsOp>>(
        *ctx);
    ONNXGatherNDOp::attachInterface<ForwardModel<ONNXGatherNDOp>>(*ctx);
    ONNXSplitOp::attachInterface<ForwardModel<ONNXSplitOp>>(*ctx);
    ONNXAddOp::attachInterface<ArithmeticModel<ONNXAddOp>>(*ctx);
    ONNXSubOp::attachInterface<ArithmeticModel<ONNXSubOp>>(*ctx);
    ONNXMulOp::attachInterface<ArithmeticModel<ONNXMulOp>>(*ctx);
    ONNXDivOp::attachInterface<ArithmeticModel<ONNXDivOp>>(*ctx);
    ONNXModOp::attachInterface<ArithmeticModel<ONNXModOp>>(*ctx);
    ONNXMinOp::attachInterface<MinMaxModel<ONNXMinOp>>(*ctx);
    ONNXMaxOp::attachInterface<MinMaxModel<ONNXMaxOp>>(*ctx);
    ONNXConcatOp::attachInterface<UnionModel<ONNXConcatOp>>(*ctx);
    ONNXWhereOp::attachInterface<UnionModel<ONNXWhereOp>>(*ctx);
    ONNXScatterElementsOp::attachInterface<UnionModel<ONNXScatterElementsOp>>(
        *ctx);
    ONNXEqualOp::attachInterface<ComparisonModel<ONNXEqualOp>>(*ctx);
    ONNXLessOp::attachInterface<ComparisonModel<ONNXLessOp>>(*ctx);
    ONNXLessOrEqualOp::attachInterface<ComparisonModel<ONNXLessOrEqualOp>>(
        *ctx);
    ONNXGreaterOp::attachInterface<ComparisonModel<ONNXGreaterOp>>(*ctx);
    ONNXGreaterOrEqualOp::attachInterface<
        ComparisonModel<ONNXGreaterOrEqualOp>>(*ctx);
    ONNXAbsOp::attachInterface<UnaryModel<ONNXAbsOp>>(*ctx);
    ONNXSignOp::attachInterface<UnaryModel<ONNXSignOp>>(*ctx);
    ONNXCastOp::attachInterface<CastModel>(*ctx);
    ONNXClipOp::attachInterface<ClipModel>(*ctx);
    ONNXPadOp::attachInterface<PadModel>(*ctx);
    ONNXTopKOp::attachInterface<TopKModel>(*ctx);
    ONNXArgMaxOp::attachInterface<ArgMinMaxModel<ONNXArgMaxOp>>(*ctx);
    ONNXArgMinOp::attachInterface<ArgMinMaxModel<ONNXArgMinOp>>(*ctx);
    ONNXReduceMaxOp::attachInterface<ReduceExtremumModel<ONNXReduceMaxOp>>(
        *ctx);
    ONNXReduceMinOp::attachInterface<ReduceExtremumModel<ONNXReduceMinOp>>(
        *ctx);
    ONNXReduceSumOp::attachInterface<ReduceSumModel>(*ctx);
  });
}

} // namespace onnx_mlir
