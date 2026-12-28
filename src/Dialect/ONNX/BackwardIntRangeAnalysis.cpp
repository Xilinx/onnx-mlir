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

bool isFullRange(const ConstantIntRanges &range) {
  unsigned width = range.umin().getBitWidth();
  if (width == 0)
    return true;
  return range == ConstantIntRanges::maxRange(width);
}

bool isDefinitelyNonEmpty(Value value) {
  if (auto shaped = dyn_cast<ShapedType>(value.getType()))
    return shaped.hasStaticShape() &&
           llvm::all_of(shaped.getShape(), [](int64_t dim) { return dim > 0; });
  return isa<IntegerType>(value.getType());
}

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

void BackwardIntRangeAnalysis::scheduleDependents(Value value) {
  if (Operation *defOp = value.getDefiningOp())
    enqueue(defOp);
  for (Operation *user : value.getUsers()) {
    if (user->getBlock() == &block && hasAnyKnownResult(user))
      enqueue(user);
  }
}

bool BackwardIntRangeAnalysis::ensureConstantSeeded(Value value) {
  if (!options.foldConstants || states.count(value))
    return false;
  if (!isa<IntegerType>(getElementTypeOrSelf(value.getType())))
    return false;
  auto constantRange = inferZeroOperandConstantRange(value);
  if (!constantRange || isFullRange(*constantRange))
    return false;
  auto normalized =
      intrange_detail::intersectIntRanges(*constantRange, *constantRange);
  if (!normalized)
    return false;
  return states.try_emplace(value, BackwardIntRange::fromRange(*normalized))
      .second;
}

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
  if (!backward)
    return;

  SmallVector<BackwardIntRange> resultRanges;
  resultRanges.reserve(op->getNumResults());
  bool anyKnownResult = false;
  for (Value result : op->getResults()) {
    BackwardIntRange state = getState(result);
    if (!state.isUnknown())
      anyKnownResult = true;
    resultRanges.push_back(state);
  }
  if (!anyKnownResult)
    return;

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
