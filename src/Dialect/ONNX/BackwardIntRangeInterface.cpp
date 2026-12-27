/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/BackwardIntRangeInterface.hpp"

#include "src/Dialect/ONNX/IntRangeHelpers.hpp"
#include "src/Dialect/ONNX/IntRangeInterface.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Interface/InferBackwardIntRangeInterface.hpp"

#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "llvm/ADT/APInt.h"

#include <array>
#include <optional>
#include <type_traits>

using namespace mlir;

namespace onnx_mlir {
namespace {

using Range = ConstantIntRanges;
using Ranges = ArrayRef<BackwardIntRange>;

bool isIntValue(Value value) {
  return isa<IntegerType>(getElementTypeOrSelf(value.getType()));
}

bool sameIntElementType(Value lhs, Value rhs) {
  auto lhsType = dyn_cast<IntegerType>(getElementTypeOrSelf(lhs.getType()));
  auto rhsType = dyn_cast<IntegerType>(getElementTypeOrSelf(rhs.getType()));
  return lhsType && lhsType == rhsType;
}

std::optional<Range> knownRange(Value value, Ranges ranges, unsigned index) {
  if (!isIntValue(value) || index >= ranges.size() || !ranges[index].hasRange())
    return std::nullopt;
  const Range &range = ranges[index].getRange();
  unsigned width = Range::getStorageBitwidth(value.getType());
  if (width == 0 || range.umin().getBitWidth() != width)
    return std::nullopt;
  return range;
}

bool isEmptyRange(Value value, Ranges ranges, unsigned index) {
  return isIntValue(value) && index < ranges.size() && ranges[index].isEmpty();
}

/// Return a known operand range from `operandRanges`, falling back to constant
/// element inspection when the caller did not pre-populate constant operands.
std::optional<Range> knownOrConstantOperandRange(
    Operation *op, Ranges operandRanges, unsigned index) {
  if (auto range = knownRange(op->getOperand(index), operandRanges, index))
    return range;
  return intrange_detail::constantIntValueRange(op->getOperand(index));
}

/// Verify that under ONNX multidirectional broadcasting, every element of
/// `operand` appears at least once in `result` whenever `operand` is non-empty.
///
/// Static equal dimensions match 1-to-1 (including 0 == 0, where both tensors
/// are empty). Any dynamic or broadcast-introduced/expanded dimension must
/// correspond to a statically strictly positive output dimension (and any
/// mismatched static input dimension must be 1), because under ONNX
/// broadcasting a dynamic dimension of runtime size 1 can broadcast with 0 to
/// collapse a non-empty operand into an empty result.
bool broadcastOutputCoversOperand(Value operand, Value result) {
  auto inType = dyn_cast<RankedTensorType>(operand.getType());
  auto outType = dyn_cast<RankedTensorType>(result.getType());
  if (!inType || !outType)
    return false;
  int64_t inRank = inType.getRank();
  int64_t outRank = outType.getRank();
  if (outRank < inRank)
    return false;
  int64_t rankDiff = outRank - inRank;
  for (int64_t i = 0; i < outRank; ++i) {
    int64_t outDim = outType.getDimSize(i);
    if (i < rankDiff) {
      if (ShapedType::isDynamic(outDim) || outDim <= 0)
        return false;
      continue;
    }
    int64_t inDim = inType.getDimSize(i - rankDiff);
    if (inDim == outDim && !ShapedType::isDynamic(inDim))
      continue;
    if (ShapedType::isDynamic(outDim) || outDim <= 0)
      return false;
    if (!ShapedType::isDynamic(inDim) && inDim != 1)
      return false;
  }
  return true;
}

/// Verify that every integer entry of a 1-D constant tensor satisfies `pred`.
bool allConstInt64ElementsSatisfy(
    Value value, llvm::function_ref<bool(int64_t)> pred) {
  auto elements = getDenseOrDisposableConstLikeElements(value);
  auto elemType =
      elements ? dyn_cast<RankedTensorType>(elements.getType()) : nullptr;
  if (!elemType || elemType.getRank() != 1 ||
      !elemType.getElementType().isSignlessInteger(64))
    return false;
  if (elements.size() == 0)
    return true;
  if (elements.isSplat())
    return pred(elements.getSplatValue<int64_t>());
  for (int64_t elem : elements.getValues<int64_t>())
    if (!pred(elem))
      return false;
  return true;
}

template <typename Model, typename OpTy>
struct BackwardIntRangeModel
    : InferBackwardIntRangeInterface::ExternalModel<Model, OpTy> {
  void inferOperandRanges(Operation *op, Ranges resultRanges,
      Ranges operandRanges, RefineIntRangeFn refineOperandRange) const {
    assert(resultRanges.size() == op->getNumResults());
    assert(operandRanges.size() == op->getNumOperands());
    Model::infer(
        cast<OpTy>(op), resultRanges, operandRanges, refineOperandRange);
  }
};

/// Bijective element-preserving structural ops: every element of operand 0
/// appears in result 0 with the same element type.
template <typename OpTy>
struct BackwardBijectionModel
    : BackwardIntRangeModel<BackwardBijectionModel<OpTy>, OpTy> {
  static void infer(OpTy op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    Value input = op->getOperand(0);
    Value result = op->getResult(0);
    if (!sameIntElementType(input, result))
      return;
    if (isEmptyRange(result, resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    if (auto resRange = knownRange(result, resultRanges, 0))
      refineOperandRange(0, *resRange);
  }
};

struct BackwardExpandModel
    : BackwardIntRangeModel<BackwardExpandModel, ONNXExpandOp> {
  static void infer(ONNXExpandOp op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    if (!sameIntElementType(op.getInput(), op.getOutput()) ||
        !broadcastOutputCoversOperand(op.getInput(), op.getOutput()))
      return;
    if (isEmptyRange(op.getOutput(), resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    if (auto resRange = knownRange(op.getOutput(), resultRanges, 0))
      refineOperandRange(0, *resRange);
  }
};

struct BackwardTileModel
    : BackwardIntRangeModel<BackwardTileModel, ONNXTileOp> {
  static void infer(ONNXTileOp op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    if (!sameIntElementType(op.getInput(), op.getOutput()))
      return;
    // Tile covers all input elements iff every repeat factor is >= 1.
    bool coversInput = allConstInt64ElementsSatisfy(
        op.getRepeats(), [](int64_t r) { return r >= 1; });
    if (!coversInput) {
      auto outType = dyn_cast<RankedTensorType>(op.getOutput().getType());
      coversInput = outType && llvm::all_of(outType.getShape(), [](int64_t d) {
        return !ShapedType::isDynamic(d) && d > 0;
      });
    }
    if (!coversInput)
      return;
    if (isEmptyRange(op.getOutput(), resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    if (auto resRange = knownRange(op.getOutput(), resultRanges, 0))
      refineOperandRange(0, *resRange);
  }
};

struct BackwardConcatModel
    : BackwardIntRangeModel<BackwardConcatModel, ONNXConcatOp> {
  static void infer(ONNXConcatOp op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    if (isEmptyRange(op.getConcatResult(), resultRanges, 0)) {
      for (unsigned i = 0, e = op->getNumOperands(); i < e; ++i) {
        if (sameIntElementType(op->getOperand(i), op.getConcatResult()))
          refineOperandRange(i, std::nullopt);
      }
      return;
    }
    auto resRange = knownRange(op.getConcatResult(), resultRanges, 0);
    if (!resRange)
      return;
    for (unsigned i = 0, e = op->getNumOperands(); i < e; ++i) {
      if (sameIntElementType(op->getOperand(i), op.getConcatResult()))
        refineOperandRange(i, *resRange);
    }
  }
};

struct BackwardPadModel : BackwardIntRangeModel<BackwardPadModel, ONNXPadOp> {
  static void infer(ONNXPadOp op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    StringRef mode = op.getMode();
    if (mode != "constant" && mode != "reflect" && mode != "edge" &&
        mode != "wrap")
      return;
    if (!sameIntElementType(op.getData(), op.getOutput()))
      return;
    // Negative pads crop input elements; require all pad amounts >= 0.
    if (!allConstInt64ElementsSatisfy(
            op.getPads(), [](int64_t p) { return p >= 0; }))
      return;
    if (isEmptyRange(op.getOutput(), resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    if (auto resRange = knownRange(op.getOutput(), resultRanges, 0))
      refineOperandRange(0, *resRange);
  }
};

struct BackwardSplitModel
    : BackwardIntRangeModel<BackwardSplitModel, ONNXSplitOp> {
  static void infer(ONNXSplitOp op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    unsigned numResults = op->getNumResults();
    if (numResults == 0 || !isIntValue(op.getInput()))
      return;
    std::optional<Range> combined;
    for (unsigned i = 0; i < numResults; ++i) {
      Value res = op->getResult(i);
      if (!sameIntElementType(op.getInput(), res))
        return;
      if (isEmptyRange(res, resultRanges, i))
        continue;
      auto resRange = knownRange(res, resultRanges, i);
      if (!resRange)
        return;
      combined = combined ? combined->rangeUnion(*resRange) : *resRange;
    }
    refineOperandRange(0, combined);
  }
};

/// Backward rules for Add and Sub.
///
/// In fixed-width two's-complement arithmetic (mod 2^W), `y = a + b` is
/// algebraically equivalent to `a = y - b` and `b = y - a`; similarly `y = a -
/// b` is equivalent to `a = y + b` and `b = a - y`. MLIR's modular arithmetic
/// helpers (`intrange::inferAdd` / `intrange::inferSub`) preserve soundness
/// across wraparound boundaries, widening any signed/unsigned view that wraps.
template <typename OpTy>
struct BackwardAdditiveModel
    : BackwardIntRangeModel<BackwardAdditiveModel<OpTy>, OpTy> {
  static void infer(OpTy op, Ranges resultRanges, Ranges operandRanges,
      RefineIntRangeFn refineOperandRange) {
    Value lhs = op->getOperand(0);
    Value rhs = op->getOperand(1);
    Value res = op->getResult(0);
    if (!sameIntElementType(lhs, res) || !sameIntElementType(rhs, res))
      return;
    if (isEmptyRange(res, resultRanges, 0)) {
      if (broadcastOutputCoversOperand(lhs, res))
        refineOperandRange(0, std::nullopt);
      if (broadcastOutputCoversOperand(rhs, res))
        refineOperandRange(1, std::nullopt);
      return;
    }
    auto yRange = knownRange(res, resultRanges, 0);
    if (!yRange)
      return;

    if (broadcastOutputCoversOperand(lhs, res)) {
      if (auto bRange = knownOrConstantOperandRange(op, operandRanges, 1)) {
        const Range args[] = {*yRange, *bRange};
        auto yCst = yRange->getConstantValue();
        auto bCst = bRange->getConstantValue();
        Range candidate =
            (yCst && bCst)
                ? Range::constant(std::is_same_v<OpTy, ONNXAddOp>
                                      ? (*yCst - *bCst)
                                      : (*yCst + *bCst))
                : (std::is_same_v<OpTy, ONNXAddOp> ? intrange::inferSub(args)
                                                   : intrange::inferAdd(args));
        refineOperandRange(0, candidate);
      }
    }

    if (broadcastOutputCoversOperand(rhs, res)) {
      if (auto aRange = knownOrConstantOperandRange(op, operandRanges, 0)) {
        auto yCst = yRange->getConstantValue();
        auto aCst = aRange->getConstantValue();
        if constexpr (std::is_same_v<OpTy, ONNXAddOp>) {
          const Range args[] = {*yRange, *aRange};
          refineOperandRange(1, (yCst && aCst) ? Range::constant(*yCst - *aCst)
                                               : intrange::inferSub(args));
        } else {
          const Range args[] = {*aRange, *yRange};
          refineOperandRange(1, (yCst && aCst) ? Range::constant(*aCst - *yCst)
                                               : intrange::inferSub(args));
        }
      }
    }
  }
};

struct IntegerInterval {
  APInt lo;
  APInt hi;

  bool isEmpty() const { return lo.sgt(hi); }
  bool isSingleton() const { return lo == hi; }
  IntegerInterval negate() const { return {-hi, -lo}; }

  IntegerInterval intersect(const IntegerInterval &other) const {
    return {
        llvm::APIntOps::smax(lo, other.lo), llvm::APIntOps::smin(hi, other.hi)};
  }
};

struct MagnitudeInterval {
  IntegerInterval bounds;
  bool negative;

  IntegerInterval values() const { return negative ? bounds.negate() : bounds; }
};

/// Separate negative, zero, and positive values while respecting both views
/// of the original range. Widen before taking the magnitude of INT_MIN.
SmallVector<MagnitudeInterval> splitMagnitudeIntervals(
    const Range &range, bool unsignedType, unsigned workWidth) {
  unsigned width = range.umin().getBitWidth();
  APInt zero(width, 0), one(width, 1);
  SmallVector<MagnitudeInterval> parts;
  if (intrange_detail::intersectIntRanges(range, Range::constant(zero))) {
    APInt wideZero = zero.zext(workWidth);
    parts.push_back({{wideZero, wideZero}, false});
  }
  if (width > 1) {
    auto positive = intrange_detail::intersectIntRanges(
        range, Range::fromSigned(one, APInt::getSignedMaxValue(width)));
    if (positive)
      parts.push_back(
          {{positive->umin().zext(workWidth), positive->umax().zext(workWidth)},
              false});
  }
  auto highBits = intrange_detail::intersectIntRanges(
      range, Range::fromSigned(APInt::getSignedMinValue(width), -one));
  if (highBits) {
    if (unsignedType)
      parts.push_back(
          {{highBits->umin().zext(workWidth), highBits->umax().zext(workWidth)},
              false});
    else
      parts.push_back({{-highBits->smax().sext(workWidth),
                           -highBits->smin().sext(workWidth)},
          true});
  }
  return parts;
}

/// Take the hull of the part of `domain` congruent to `residues` modulo a
/// positive modulus. The first and last overlapping periods suffice.
IntegerInterval intersectPeriodicInterval(const IntegerInterval &domain,
    const IntegerInterval &residues, const APInt &modulus) {
  APInt first = llvm::APIntOps::RoundingSDiv(
      domain.lo - residues.hi, modulus, APInt::Rounding::UP);
  APInt last = llvm::APIntOps::RoundingSDiv(
      domain.hi - residues.lo, modulus, APInt::Rounding::DOWN);
  return domain.intersect(
      {residues.lo + first * modulus, residues.hi + last * modulus});
}

using OperandIntervals = std::array<IntegerInterval, 2>;

std::optional<IntegerInterval> invertProductFactor(const IntegerInterval &input,
    const IntegerInterval &other, const IntegerInterval &products,
    const IntegerInterval &residues, unsigned width) {
  if (other.lo.isZero())
    return input;
  IntegerInterval candidate = input.intersect(
      {llvm::APIntOps::RoundingUDiv(products.lo, other.hi, APInt::Rounding::UP),
          products.hi.udiv(other.lo)});
  if (candidate.isEmpty())
    return std::nullopt;
  if (!other.isSingleton())
    return candidate;

  // A constant factor with t trailing zeros can only produce multiples of
  // 2^t. If only one such result survives, solve the reduced odd congruence.
  unsigned shift = other.lo.countr_zero();
  unsigned workWidth = residues.lo.getBitWidth();
  APInt zero(workWidth, 0);
  IntegerInterval attainable = intersectPeriodicInterval(
      residues, {zero, zero}, APInt::getOneBitSet(workWidth, shift));
  if (attainable.isEmpty())
    return std::nullopt;
  if (!attainable.isSingleton())
    return candidate;
  unsigned reducedWidth = width - shift;
  APInt oddFactor = other.lo.lshr(shift).trunc(reducedWidth);
  APInt target = attainable.lo.ashr(shift).trunc(reducedWidth);
  APInt solution = (target * oddFactor.multiplicativeInverse()).zext(workWidth);
  return intersectPeriodicInterval(candidate, {solution, solution},
      APInt::getOneBitSet(workWidth, reducedWidth));
}

std::optional<OperandIntervals> invertMultiplication(
    const MagnitudeInterval &lhs, const MagnitudeInterval &rhs,
    const MagnitudeInterval &result, unsigned width) {
  const IntegerInterval &x = lhs.bounds;
  const IntegerInterval &y = rhs.bounds;
  IntegerInterval residues = result.values();
  if (lhs.negative != rhs.negative)
    residues = residues.negate();
  // The unsigned product of the magnitudes must match the result bit pattern
  // up to the product's sign and an integer multiple of 2^width.
  APInt modulus = APInt::getOneBitSet(x.lo.getBitWidth(), width);
  IntegerInterval products =
      intersectPeriodicInterval({x.lo * y.lo, x.hi * y.hi}, residues, modulus);
  if (products.isEmpty())
    return std::nullopt;
  auto xCandidate = invertProductFactor(x, y, products, residues, width);
  auto yCandidate = invertProductFactor(y, x, products, residues, width);
  if (!xCandidate || !yCandidate)
    return std::nullopt;
  return OperandIntervals{*xCandidate, *yCandidate};
}

std::optional<OperandIntervals> invertDivision(const MagnitudeInterval &lhs,
    const MagnitudeInterval &rhs, const MagnitudeInterval &result,
    unsigned width) {
  const IntegerInterval &x = lhs.bounds;
  const IntegerInterval &y = rhs.bounds;
  const IntegerInterval &q = result.bounds;
  if (y.lo.isZero())
    return std::nullopt;
  if (!q.lo.isZero() && result.negative != (lhs.negative != rhs.negative)) {
    // Retain INT_MIN / -1 for an INT_MIN result. Narrow integer constant
    // folding computes the quotient at a wider width before converting it.
    APInt signedMinMagnitude =
        APInt::getOneBitSet(x.lo.getBitWidth(), width - 1);
    if (lhs.negative && rhs.negative && result.negative && y.lo.isOne() &&
        x.hi == signedMinMagnitude && q.hi == signedMinMagnitude)
      return OperandIntervals{
          IntegerInterval{x.hi, x.hi}, IntegerInterval{y.lo, y.lo}};
    return std::nullopt;
  }

  // Truncation toward zero gives |q| * |y| <= |x| < (|q| + 1) * |y|.
  APInt qHiPlusOne = q.hi + 1;
  APInt yHi = q.lo.isZero() ? y.hi : x.hi.udiv(q.lo);
  return OperandIntervals{IntegerInterval{q.lo * y.lo, qHiPlusOne * y.hi - 1},
      IntegerInterval{x.lo.udiv(qHiPlusOne) + 1, yHi}};
}

std::optional<OperandIntervals> invertModulo(const MagnitudeInterval &lhs,
    const MagnitudeInterval &rhs, const MagnitudeInterval &result,
    bool truncate) {
  const IntegerInterval &x = lhs.bounds;
  const IntegerInterval &y = rhs.bounds;
  const IntegerInterval &r = result.bounds;
  bool zeroRemainder = r.lo.isZero();
  if (y.lo.isZero() ||
      (!zeroRemainder &&
          result.negative != (truncate ? lhs.negative : rhs.negative)))
    return std::nullopt;

  bool adjust = !truncate && !zeroRemainder && lhs.negative != rhs.negative;
  // For floor modulo with opposite signs, |r| = |y| - (|x| % |y|).
  // Otherwise |r| equals the magnitude remainder, including for r == 0.
  IntegerInterval divisor = y.intersect({r.lo + 1, y.hi});
  if (adjust)
    divisor.hi = llvm::APIntOps::umin(divisor.hi, x.hi + r.hi);
  else if (x.lo.ugt(r.hi))
    divisor.hi = llvm::APIntOps::umin(divisor.hi, x.hi - r.lo);
  if (divisor.isEmpty())
    return std::nullopt;

  APInt maxRemainder = llvm::APIntOps::umin(r.hi, divisor.hi - 1);
  APInt one(x.lo.getBitWidth(), 1);
  IntegerInterval residues =
      adjust ? IntegerInterval{llvm::APIntOps::smax(
                                   divisor.lo - maxRemainder, one),
                   divisor.hi - r.lo}
             : IntegerInterval{r.lo, maxRemainder};
  IntegerInterval dividend{residues.lo, x.hi};
  if (divisor.isSingleton())
    dividend = intersectPeriodicInterval(x, residues, divisor.lo);
  else if (x.hi.ult(divisor.lo))
    dividend = residues;
  return OperandIntervals{dividend, divisor};
}

template <typename OpTy>
struct BackwardMultiplicativeModel
    : BackwardIntRangeModel<BackwardMultiplicativeModel<OpTy>, OpTy> {
  static void infer(OpTy op, Ranges resultRanges, Ranges operandRanges,
      RefineIntRangeFn refineOperandRange) {
    Value result = op->getResult(0);
    if (!sameIntElementType(op->getOperand(0), result) ||
        !sameIntElementType(op->getOperand(1), result))
      return;
    if constexpr (std::is_same_v<OpTy, ONNXModOp>) {
      if (op.getFmod() != 0 && op.getFmod() != 1)
        return;
    }
    bool coversLhs = broadcastOutputCoversOperand(op->getOperand(0), result);
    bool coversRhs = broadcastOutputCoversOperand(op->getOperand(1), result);
    if (!coversLhs && !coversRhs)
      return;
    if (isEmptyRange(result, resultRanges, 0)) {
      if (coversLhs)
        refineOperandRange(0, std::nullopt);
      if (coversRhs)
        refineOperandRange(1, std::nullopt);
      return;
    }
    auto resultRange = knownRange(result, resultRanges, 0);
    if (!resultRange)
      return;
    unsigned width = resultRange->umin().getBitWidth();
    Range full = Range::maxRange(width);
    if (*resultRange == full)
      return;
    std::array<Range, 2> operands{
        knownOrConstantOperandRange(op, operandRanges, 0).value_or(full),
        knownOrConstantOperandRange(op, operandRanges, 1).value_or(full)};
    bool unsignedType = intrange_detail::isUnsignedIntValue(result);
    // Products and the neighboring residue periods must fit even for ui64.
    unsigned workWidth = 2 * width + 2;
    auto lhsParts =
        splitMagnitudeIntervals(operands[0], unsignedType, workWidth);
    auto rhsParts =
        splitMagnitudeIntervals(operands[1], unsignedType, workWidth);
    auto resultParts =
        splitMagnitudeIntervals(*resultRange, unsignedType, workWidth);

    std::array<std::optional<Range>, 2> combined;
    for (const auto &lhs : lhsParts) {
      for (const auto &rhs : rhsParts) {
        for (const auto &res : resultParts) {
          std::optional<OperandIntervals> candidates;
          if constexpr (std::is_same_v<OpTy, ONNXMulOp>)
            candidates = invertMultiplication(lhs, rhs, res, width);
          else if constexpr (std::is_same_v<OpTy, ONNXDivOp>)
            candidates = invertDivision(lhs, rhs, res, width);
          else
            candidates = invertModulo(lhs, rhs, res, op.getFmod() == 1);
          if (!candidates)
            continue;

          auto x = (*candidates)[0].intersect(lhs.bounds);
          auto y = (*candidates)[1].intersect(rhs.bounds);
          if (x.isEmpty() || y.isEmpty())
            continue;
          std::array<IntegerInterval, 2> values{
              lhs.negative ? x.negate() : x, rhs.negative ? y.negate() : y};
          for (unsigned i = 0; i < combined.size(); ++i) {
            Range range = Range::range(values[i].lo.trunc(width),
                values[i].hi.trunc(width), !unsignedType);
            combined[i] = combined[i] ? combined[i]->rangeUnion(range) : range;
          }
        }
      }
    }

    for (unsigned i = 0; i < combined.size(); ++i) {
      if (!(i == 0 ? coversLhs : coversRhs))
        continue;
      if (combined[i])
        combined[i] =
            intrange_detail::intersectIntRanges(*combined[i], operands[i]);
      if (!combined[i] || *combined[i] != operands[i])
        refineOperandRange(i, combined[i]);
    }
  }
};

struct BackwardNegModel : BackwardIntRangeModel<BackwardNegModel, ONNXNegOp> {
  static void infer(ONNXNegOp op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    if (!sameIntElementType(op.getX(), op.getY()))
      return;
    if (isEmptyRange(op.getY(), resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    auto yRange = knownRange(op.getY(), resultRanges, 0);
    if (!yRange)
      return;
    if (auto yCst = yRange->getConstantValue()) {
      refineOperandRange(0, Range::constant(-*yCst));
      return;
    }
    unsigned width = Range::getStorageBitwidth(op.getX().getType());
    const Range args[] = {Range::constant(APInt::getZero(width)), *yRange};
    refineOperandRange(0, intrange::inferSub(args));
  }
};

struct BackwardAbsModel : BackwardIntRangeModel<BackwardAbsModel, ONNXAbsOp> {
  static void infer(ONNXAbsOp op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    if (!sameIntElementType(op.getX(), op.getY()))
      return;
    if (isEmptyRange(op.getY(), resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    auto yRange = knownRange(op.getY(), resultRanges, 0);
    if (!yRange)
      return;
    if (intrange_detail::isUnsignedIntValue(op.getX())) {
      refineOperandRange(0, *yRange);
      return;
    }
    // Signed two's-complement abs(x): non-negative results come from
    // [-yMax, yMax]; the only representable negative output is INT_MIN
    // (when x == INT_MIN).
    unsigned width = Range::getStorageBitwidth(op.getX().getType());
    if (yRange->smin().isNonNegative()) {
      refineOperandRange(0, Range::fromSigned(-yRange->smax(), yRange->smax()));
      return;
    }
    if (yRange->smax().isNegative()) {
      if (yRange->smin().isMinSignedValue())
        refineOperandRange(0, Range::constant(APInt::getSignedMinValue(width)));
      else
        refineOperandRange(0, std::nullopt);
    }
  }
};

template <typename OpTy>
struct BackwardMinMaxModel
    : BackwardIntRangeModel<BackwardMinMaxModel<OpTy>, OpTy> {
  static void infer(OpTy op, Ranges resultRanges, Ranges,
      RefineIntRangeFn refineOperandRange) {
    Value res = op->getResult(0);
    if (isEmptyRange(res, resultRanges, 0)) {
      for (unsigned i = 0, e = op->getNumOperands(); i < e; ++i) {
        Value operand = op->getOperand(i);
        if (sameIntElementType(operand, res) &&
            broadcastOutputCoversOperand(operand, res))
          refineOperandRange(i, std::nullopt);
      }
      return;
    }
    auto yRange = knownRange(res, resultRanges, 0);
    if (!yRange)
      return;
    bool unsignedType = intrange_detail::isUnsignedIntValue(res);
    unsigned width = Range::getStorageBitwidth(res.getType());
    Range candidate = Range::maxRange(width);
    if constexpr (std::is_same_v<OpTy, ONNXMaxOp>) {
      // y = max(x0, ..., xk) implies every xi <= y_max.
      candidate =
          unsignedType
              ? Range::fromUnsigned(APInt::getMinValue(width), yRange->umax())
              : Range::fromSigned(
                    APInt::getSignedMinValue(width), yRange->smax());
    } else {
      // y = min(x0, ..., xk) implies every xi >= y_min.
      candidate = unsignedType ? Range::fromUnsigned(
                                     yRange->umin(), APInt::getMaxValue(width))
                               : Range::fromSigned(yRange->smin(),
                                     APInt::getSignedMaxValue(width));
    }
    for (unsigned i = 0, e = op->getNumOperands(); i < e; ++i) {
      Value operand = op->getOperand(i);
      if (sameIntElementType(operand, res) &&
          broadcastOutputCoversOperand(operand, res))
        refineOperandRange(i, candidate);
    }
  }
};

struct BackwardCastModel
    : BackwardIntRangeModel<BackwardCastModel, ONNXCastOp> {
  static void infer(ONNXCastOp op, Ranges resultRanges, Ranges operandRanges,
      RefineIntRangeFn refineOperandRange) {
    auto srcType =
        dyn_cast<IntegerType>(getElementTypeOrSelf(op.getInput().getType()));
    auto dstType =
        dyn_cast<IntegerType>(getElementTypeOrSelf(op.getOutput().getType()));
    if (!srcType || !dstType)
      return;
    if (isEmptyRange(op.getOutput(), resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    auto yRange = knownRange(op.getOutput(), resultRanges, 0);
    if (!yRange)
      return;

    unsigned srcW = srcType.getWidth();
    unsigned dstW = dstType.getWidth();
    bool srcUnsigned = intrange_detail::isUnsignedIntType(srcType);

    // Same-width integer cast preserves bit patterns bijectively.
    if (srcW == dstW) {
      refineOperandRange(0, *yRange);
      return;
    }

    // Widening cast is injective: intersect yRange with the image of srcType in
    // dstW, then truncate the surviving bounds back to srcW.
    if (srcW < dstW) {
      Range image =
          srcUnsigned
              ? Range::fromUnsigned(
                    APInt::getZero(dstW), APInt::getLowBitsSet(dstW, srcW))
              : Range::fromSigned(APInt::getSignedMinValue(srcW).sext(dstW),
                    APInt::getSignedMaxValue(srcW).sext(dstW));
      auto valid = intrange_detail::intersectIntRanges(*yRange, image);
      if (!valid) {
        refineOperandRange(0, std::nullopt);
        return;
      }
      Range candidate = srcUnsigned
                            ? Range::fromUnsigned(valid->umin().trunc(srcW),
                                  valid->umax().trunc(srcW))
                            : Range::fromSigned(valid->smin().trunc(srcW),
                                  valid->smax().trunc(srcW));
      refineOperandRange(0, candidate);
      return;
    }

    // Narrowing cast to boolean: ONNX maps 0 -> false and nonzero -> true.
    if (dstW == 1) {
      if (auto cst = yRange->getConstantValue(); cst && cst->isZero())
        refineOperandRange(0, Range::constant(APInt::getZero(srcW)));
      return;
    }

    // Narrowing integer cast (srcW > dstW > 1) is only invertible when the
    // source range already proves that truncation is injective (no wrap).
    auto xRange = knownOrConstantOperandRange(op, operandRanges, 0);
    if (!xRange)
      return;
    bool fitsUnsigned = xRange->umax().ule(APInt::getLowBitsSet(srcW, dstW));
    bool fitsSigned =
        xRange->smin().sge(APInt::getSignedMinValue(dstW).sext(srcW)) &&
        xRange->smax().sle(APInt::getSignedMaxValue(dstW).sext(srcW));
    if (!fitsUnsigned && !fitsSigned)
      return;

    std::optional<Range> candidate;
    if (fitsUnsigned)
      candidate = intrange::extUIRange(*yRange, srcW);
    if (fitsSigned) {
      Range signedExt = intrange::extSIRange(*yRange, srcW);
      if (candidate) {
        candidate = intrange_detail::intersectIntRanges(*candidate, signedExt);
        if (!candidate) {
          refineOperandRange(0, std::nullopt);
          return;
        }
      } else {
        candidate = signedExt;
      }
    }
    if (candidate)
      refineOperandRange(0, *candidate);
  }
};

struct BackwardClipModel
    : BackwardIntRangeModel<BackwardClipModel, ONNXClipOp> {
  static void infer(ONNXClipOp op, Ranges resultRanges, Ranges operandRanges,
      RefineIntRangeFn refineOperandRange) {
    Value input = op.getInput();
    Value output = op.getOutput();
    if (!sameIntElementType(input, output))
      return;
    bool hasMin = !isNoneValue(op.getMin());
    bool hasMax = !isNoneValue(op.getMax());
    if ((hasMin && !sameIntElementType(op.getMin(), input)) ||
        (hasMax && !sameIntElementType(op.getMax(), input)))
      return;
    if (isEmptyRange(output, resultRanges, 0)) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    auto yRange = knownRange(output, resultRanges, 0);
    if (!yRange)
      return;

    bool unsignedType = intrange_detail::isUnsignedIntValue(input);
    unsigned width = Range::getStorageBitwidth(input.getType());
    auto loOf = [&](const Range &r) -> const APInt & {
      return unsignedType ? r.umin() : r.smin();
    };
    auto hiOf = [&](const Range &r) -> const APInt & {
      return unsignedType ? r.umax() : r.smax();
    };
    auto lt = [&](const APInt &a, const APInt &b) {
      return unsignedType ? a.ult(b) : a.slt(b);
    };
    auto gt = [&](const APInt &a, const APInt &b) {
      return unsignedType ? a.ugt(b) : a.sgt(b);
    };

    std::optional<Range> minRange =
        hasMin ? knownOrConstantOperandRange(op, operandRanges, 1)
               : std::nullopt;
    std::optional<Range> maxRange =
        hasMax ? knownOrConstantOperandRange(op, operandRanges, 2)
               : std::nullopt;

    const APInt &yLo = loOf(*yRange);
    const APInt &yHi = hiOf(*yRange);

    // ONNX Clip semantics: y = min(max(x, min), max).
    // Therefore y <= max always holds when `max` is present.
    if (maxRange && gt(yLo, hiOf(*maxRange))) {
      refineOperandRange(0, std::nullopt);
      return;
    }
    // When `min` is present, y >= min (if `max` is absent) or
    // y >= min(min, max) (if both bounds are present, including min > max).
    if (minRange) {
      if (!hasMax) {
        if (lt(yHi, loOf(*minRange))) {
          refineOperandRange(0, std::nullopt);
          return;
        }
      } else if (maxRange) {
        const APInt &effLo = lt(loOf(*minRange), loOf(*maxRange))
                                 ? loOf(*minRange)
                                 : loOf(*maxRange);
        if (lt(yHi, effLo)) {
          refineOperandRange(0, std::nullopt);
          return;
        }
      }
    }

    APInt xLo = unsignedType ? APInt::getMinValue(width)
                             : APInt::getSignedMinValue(width);
    APInt xHi = unsignedType ? APInt::getMaxValue(width)
                             : APInt::getSignedMaxValue(width);
    bool tightened = false;

    // A lower bound on y transfers to x if no lower clamp exists, or if y is
    // strictly above every possible lower-clamp value.
    if (!hasMin || (minRange && gt(yLo, hiOf(*minRange)))) {
      xLo = yLo;
      tightened = true;
    }

    // An upper bound on y transfers to x if no upper clamp exists, or if y is
    // strictly below every possible upper-clamp value.
    if (!hasMax || (maxRange && lt(yHi, loOf(*maxRange)))) {
      xHi = yHi;
      tightened = true;
    }

    if (tightened)
      refineOperandRange(0, Range::range(xLo, xHi, !unsignedType));
  }
};

} // namespace

void registerONNXBackwardIntRangeInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension<ONNXDialect>(+[](MLIRContext *ctx,
                                          ONNXDialect * /*dialect*/) {
    ONNXIdentityOp::attachInterface<BackwardBijectionModel<ONNXIdentityOp>>(
        *ctx);
    ONNXReshapeOp::attachInterface<BackwardBijectionModel<ONNXReshapeOp>>(*ctx);
    ONNXTransposeOp::attachInterface<BackwardBijectionModel<ONNXTransposeOp>>(
        *ctx);
    ONNXSqueezeOp::attachInterface<BackwardBijectionModel<ONNXSqueezeOp>>(*ctx);
    ONNXUnsqueezeOp::attachInterface<BackwardBijectionModel<ONNXUnsqueezeOp>>(
        *ctx);
    ONNXFlattenOp::attachInterface<BackwardBijectionModel<ONNXFlattenOp>>(*ctx);
    ONNXExpandOp::attachInterface<BackwardExpandModel>(*ctx);
    ONNXTileOp::attachInterface<BackwardTileModel>(*ctx);
    ONNXConcatOp::attachInterface<BackwardConcatModel>(*ctx);
    ONNXPadOp::attachInterface<BackwardPadModel>(*ctx);
    ONNXSplitOp::attachInterface<BackwardSplitModel>(*ctx);
    ONNXAddOp::attachInterface<BackwardAdditiveModel<ONNXAddOp>>(*ctx);
    ONNXSubOp::attachInterface<BackwardAdditiveModel<ONNXSubOp>>(*ctx);
    ONNXMulOp::attachInterface<BackwardMultiplicativeModel<ONNXMulOp>>(*ctx);
    ONNXDivOp::attachInterface<BackwardMultiplicativeModel<ONNXDivOp>>(*ctx);
    ONNXModOp::attachInterface<BackwardMultiplicativeModel<ONNXModOp>>(*ctx);
    ONNXNegOp::attachInterface<BackwardNegModel>(*ctx);
    ONNXAbsOp::attachInterface<BackwardAbsModel>(*ctx);
    ONNXMinOp::attachInterface<BackwardMinMaxModel<ONNXMinOp>>(*ctx);
    ONNXMaxOp::attachInterface<BackwardMinMaxModel<ONNXMaxOp>>(*ctx);
    ONNXCastOp::attachInterface<BackwardCastModel>(*ctx);
    ONNXClipOp::attachInterface<BackwardClipModel>(*ctx);
  });
}

void registerONNXAllIntRangeInterfaceExternalModels(DialectRegistry &registry) {
  registerONNXIntRangeInterfaceExternalModels(registry);
  registerONNXBackwardIntRangeInterfaceExternalModels(registry);
}

} // namespace onnx_mlir
