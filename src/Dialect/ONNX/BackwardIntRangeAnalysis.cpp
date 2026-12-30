/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/BackwardIntRangeAnalysis.hpp"

#include "src/Dialect/ONNX/IntRangeHelpers.hpp"
#include "src/Interface/InferBackwardIntRangeInterface.hpp"

#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace onnx_mlir {
namespace {

/// Returns true if `range` covers all bit patterns of its width (or width 0).
bool isFullRange(const ConstantIntRanges &range) {
  unsigned width = range.umin().getBitWidth();
  if (width == 0)
    return true;
  return range == ConstantIntRanges::maxRange(width);
}

/// Returns true iff `value` is guaranteed to hold at least one element (a
/// scalar integer or a statically shaped tensor whose dimensions are all > 0,
/// including 0-D tensors). Dimensions are checked individually rather than
/// multiplied to avoid `int64_t` overflow on large shapes. Dynamic, unranked,
/// and zero-dimension tensors return false because an empty element-value set
/// holds vacuously for zero elements.
bool isDefinitelyNonEmpty(Value value) {
  if (auto shaped = dyn_cast<ShapedType>(value.getType()))
    return shaped.hasStaticShape() &&
           llvm::all_of(shaped.getShape(), [](int64_t dim) { return dim > 0; });
  return isa<IntegerType>(value.getType());
}

/// Infers a constant range directly from `value` or via a 0-operand
/// `InferIntRangeInterface` defining op.
std::optional<ConstantIntRanges> inferZeroOperandConstantRange(Value value) {
  if (auto range = intrange_detail::constantIntValueRange(value))
    return range;
  unsigned width = ConstantIntRanges::getStorageBitwidth(value.getType());
  if (width == 0)
    return std::nullopt;
  Operation *defOp = value.getDefiningOp();
  if (!defOp || defOp->getNumOperands() != 0)
    return std::nullopt;
  auto forward = dyn_cast<InferIntRangeInterface>(defOp);
  if (!forward)
    return std::nullopt;
  std::optional<ConstantIntRanges> result;
  forward.inferResultRangesFromOptional(
      {}, [&](Value res, const IntegerValueRange &range) {
        if (res == value && !range.isUninitialized() &&
            range.getValue().umin().getBitWidth() == width)
          result = range.getValue();
      });
  return result;
}

/// Intersects `candidate` into `state` (normalizing `Unknown` and marking
/// disjoint intersections `Empty`). Returns true iff `state` changed.
bool intersectState(
    BackwardIntRange &state, const ConstantIntRanges &candidate) {
  if (state.isEmpty())
    return false;
  if (state.isUnknown()) {
    // Normalize candidate against itself to ensure signed/unsigned consistency
    // and reject already-inverted intervals.
    auto normalized = intrange_detail::intersectIntRanges(candidate, candidate);
    if (!normalized) {
      state = BackwardIntRange::empty();
      return true;
    }
    state = BackwardIntRange::fromRange(*normalized);
    return true;
  }
  auto intersected =
      intrange_detail::intersectIntRanges(state.getRange(), candidate);
  if (!intersected) {
    state = BackwardIntRange::empty();
    return true;
  }
  if (*intersected == state.getRange())
    return false;
  state = BackwardIntRange::fromRange(*intersected);
  return true;
}

/// Transitions `state` to `Empty`. Returns true iff `state` changed.
bool markStateEmpty(BackwardIntRange &state) {
  if (state.isEmpty())
    return false;
  state = BackwardIntRange::empty();
  return true;
}

} // namespace

BackwardIntRangeAnalysis::BackwardIntRangeAnalysis(
    Block &block, BackwardIntRangeAnalysisOptions options)
    : block(block), options(options) {}

bool BackwardIntRangeAnalysis::canEnqueue(Operation *op) const {
  // Conservative boundary for ops outside `block` or bearing nested regions.
  return op && op->getBlock() == &block && op->getNumRegions() == 0 &&
         !inWorklist.contains(op);
}

/// Returns true if `value` has at least one eligible dependent not already in
/// `worklist`. Used by `applyCandidate` so repeated pre-solve seeds or updates
/// to dependent-free values do not consume `maxRefinementsPerValue` or falsely
/// flag `hitRefinementCap`.
bool BackwardIntRangeAnalysis::hasUnqueuedDependent(Value value) const {
  if (canEnqueue(value.getDefiningOp()))
    return true;
  for (Operation *user : value.getUsers()) {
    if (canEnqueue(user) && hasAnyKnownResult(user))
      return true;
  }
  return false;
}

void BackwardIntRangeAnalysis::enqueue(Operation *op) {
  if (!canEnqueue(op))
    return;
  inWorklist.insert(op);
  worklist.push_back(op);
}

bool BackwardIntRangeAnalysis::hasAnyKnownResult(Operation *op) const {
  for (Value result : op->getResults()) {
    auto it = states.find(result);
    if (it != states.end() && !it->second.isUnknown())
      return true;
  }
  return false;
}

/// Enqueues operations in `block` whose backward rules may produce new operand
/// refinements after `value` tightens:
/// - `value`'s defining op, to propagate the tighter result bound backward;
/// - same-block users that already have a non-`Unknown` result state. This is
///   not forward propagation onto the user's result—it re-runs the user's
///   *backward* rule because `inferOperandRanges` also consults
///   `operandRanges` (for example, cross-operand refinement on `Add`/`Sub`/
///   `Mul`/`Div`/`Mod`, `Clip` limit bounds, and narrowing `Cast`).
void BackwardIntRangeAnalysis::scheduleDependents(Value value) {
  if (Operation *defOp = value.getDefiningOp())
    enqueue(defOp);
  for (Operation *user : value.getUsers()) {
    if (hasAnyKnownResult(user))
      enqueue(user);
  }
}

/// Lazily seeds `states[value]` with a normalized constant range when
/// `foldConstants` is enabled and `value` has no state yet. Full-width (or
/// unnormalizable) constants are cached as `Unknown` so they are not rescanned
/// on subsequent visits. Returns true iff a non-`Unknown` constant range was
/// inserted, allowing `applyCandidate` to treat lazy constant initialization on
/// an explicit `seed()` as a state change even when the seeded bound is wider
/// than the constant.
bool BackwardIntRangeAnalysis::ensureConstantSeeded(Value value) {
  if (!options.foldConstants || states.count(value))
    return false;
  if (!isa<IntegerType>(getElementTypeOrSelf(value.getType())))
    return false;
  auto constantRange = inferZeroOperandConstantRange(value);
  if (!constantRange)
    return false;
  if (isFullRange(*constantRange)) {
    states.try_emplace(value, BackwardIntRange::unknown());
    return false;
  }
  auto normalized =
      intrange_detail::intersectIntRanges(*constantRange, *constantRange);
  if (!normalized) {
    states.try_emplace(value, BackwardIntRange::unknown());
    return false;
  }
  return states.try_emplace(value, BackwardIntRange::fromRange(*normalized))
      .second;
}

/// Applies a candidate bound (`std::nullopt` for `Empty`) to `value`,
/// ignoring non-integer, bitwidth-mismatched, and trivial full-width
/// (`maxRange`) candidates. Lazily seeds constants before intersecting so
/// conflicting bounds on constants are detected as `Empty`. Transitions to
/// `Empty` always schedule dependents once (bypassing
/// `maxRefinementsPerValue`, since `Empty` is absorbing and cannot cycle).
bool BackwardIntRangeAnalysis::applyCandidate(
    Value value, const std::optional<ConstantIntRanges> &candidate) {
  if (!value || !isa<IntegerType>(getElementTypeOrSelf(value.getType())))
    return false;
  unsigned width = ConstantIntRanges::getStorageBitwidth(value.getType());
  if (width == 0)
    return false;
  if (candidate) {
    if (candidate->umin().getBitWidth() != width || isFullRange(*candidate))
      return false;
  }

  bool seededConstant = ensureConstantSeeded(value);
  BackwardIntRange &state = states[value];
  bool wasEmpty = state.isEmpty();
  bool changed =
      candidate ? intersectState(state, *candidate) : markStateEmpty(state);
  if (!seededConstant && !changed)
    return false;
  if (!wasEmpty && state.isEmpty()) {
    if (isDefinitelyNonEmpty(value))
      ++infeasibleCount;
    // Empty is absorbing, so propagating it once cannot cycle.
    scheduleDependents(value);
    return true;
  }
  if (!hasUnqueuedDependent(value))
    return true;
  unsigned &count = refinementCounts[value];
  if (count < options.maxRefinementsPerValue) {
    ++count;
    scheduleDependents(value);
  } else {
    hitRefinementCap = true;
  }
  return true;
}

bool BackwardIntRangeAnalysis::seed(
    Value value, const ConstantIntRanges &range) {
  return applyCandidate(value, range);
}

void BackwardIntRangeAnalysis::seedFromLookup(
    llvm::function_ref<IntegerValueRange(Value)> lookup) {
  auto importValue = [&](Value value) {
    if (!isa<IntegerType>(getElementTypeOrSelf(value.getType())))
      return;
    IntegerValueRange range = lookup(value);
    if (range.isUninitialized() || isFullRange(range.getValue()))
      return;
    seed(value, range.getValue());
  };
  for (BlockArgument arg : block.getArguments())
    importValue(arg);
  llvm::SmallDenseSet<Value, 8> importedLiveIns;
  for (Operation &op : block) {
    for (Value operand : op.getOperands()) {
      if (operand.getParentBlock() != &block &&
          importedLiveIns.insert(operand).second)
        importValue(operand);
    }
    for (Value result : op.getResults())
      importValue(result);
  }
}

void BackwardIntRangeAnalysis::visitOperation(Operation *op) {
  auto backward = dyn_cast<InferBackwardIntRangeInterface>(op);
  if (!backward || !hasAnyKnownResult(op))
    return;

  SmallVector<BackwardIntRange> resultRanges;
  resultRanges.reserve(op->getNumResults());
  for (Value result : op->getResults())
    resultRanges.push_back(getState(result));

  SmallVector<BackwardIntRange> operandRanges;
  operandRanges.reserve(op->getNumOperands());
  for (Value operand : op->getOperands()) {
    ensureConstantSeeded(operand);
    operandRanges.push_back(getState(operand));
  }

  backward.inferOperandRanges(resultRanges, operandRanges,
      [&](unsigned operandIndex, std::optional<ConstantIntRanges> candidate) {
        if (operandIndex >= op->getNumOperands())
          return;
        applyCandidate(op->getOperand(operandIndex), candidate);
      });
}

bool BackwardIntRangeAnalysis::solve() {
  while (!worklist.empty()) {
    Operation *op = worklist.front();
    worklist.pop_front();
    inWorklist.erase(op);
    visitOperation(op);
  }
  return reachedFixedPoint();
}

BackwardIntRange BackwardIntRangeAnalysis::getState(Value value) const {
  auto it = states.find(value);
  if (it == states.end())
    return BackwardIntRange::unknown();
  return it->second;
}

std::optional<ConstantIntRanges> BackwardIntRangeAnalysis::getRange(
    Value value) const {
  BackwardIntRange state = getState(value);
  if (state.hasRange())
    return state.getRange();
  return std::nullopt;
}

bool BackwardIntRangeAnalysis::isInfeasible(Value value) const {
  return getState(value).isEmpty() && isDefinitelyNonEmpty(value);
}

} // namespace onnx_mlir
