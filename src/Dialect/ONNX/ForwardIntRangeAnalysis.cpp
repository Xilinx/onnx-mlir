/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/ForwardIntRangeAnalysis.hpp"

#include "src/Dialect/ONNX/IntRangeHelpers.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"

#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace onnx_mlir {
namespace {

std::optional<ConstantIntRanges> normalizeRangeForValue(
    Value value, const ConstantIntRanges &range) {
  if (!value || !isa<IntegerType>(getElementTypeOrSelf(value.getType())))
    return std::nullopt;
  unsigned width = ConstantIntRanges::getStorageBitwidth(value.getType());
  if (width == 0 || range.umin().getBitWidth() != width)
    return std::nullopt;
  return intrange_detail::intersectIntRanges(range, range);
}

} // namespace

std::optional<ConstantIntRanges> inferConstantIntRange(
    Value value, ConstantIntRangeCache *cache) {
  auto compute = [&]() -> std::optional<ConstantIntRanges> {
    if (!value)
      return std::nullopt;
    unsigned width = ConstantIntRanges::getStorageBitwidth(value.getType());
    if (width == 0)
      return std::nullopt;
    Operation *defOp = value.getDefiningOp();
    if (!defOp || defOp->getNumOperands() != 0)
      return std::nullopt;
    auto interface = dyn_cast<InferIntRangeInterface>(defOp);
    if (!interface)
      return std::nullopt;
    std::optional<ConstantIntRanges> result;
    interface.inferResultRangesFromOptional(
        {}, [&](Value res, const IntegerValueRange &range) {
          if (res == value && !range.isUninitialized() &&
              range.getValue().umin().getBitWidth() == width)
            result = range.getValue();
        });
    return result;
  };
  if (!cache)
    return compute();
  auto [it, inserted] = cache->try_emplace(value, std::nullopt);
  if (inserted)
    it->second = compute();
  return it->second;
}

ForwardIntRangeAnalysis::ForwardIntRangeAnalysis(
    DataFlowSolver &solver, ForwardIntRangeAnalysisOptions options)
    : SparseForwardDataFlowAnalysis(solver), options(std::move(options)) {}

bool ForwardIntRangeAnalysis::shouldAnalyzeOp(Operation *op) const {
  if (!op)
    return false;
  if (options.scopeOp && op->getParentOp() != options.scopeOp)
    return false;
  if (options.scopeBlock && op->getBlock() != options.scopeBlock)
    return false;
  if (options.skipOpsWithRegions && op->getNumRegions() != 0)
    return false;
  if (options.excludedOps.contains(op))
    return false;
  if (options.excludeOp && options.excludeOp(op))
    return false;
  return true;
}

ConstantIntRangeCache &ForwardIntRangeAnalysis::getConstantCache() {
  return options.constantCache ? *options.constantCache : ownedConstantCache;
}

IntegerValueRange ForwardIntRangeAnalysis::refineWithBounds(
    Value value, const IntegerValueRange &forward) const {
  if (forward.isUninitialized())
    return forward;
  auto it = options.refinedRanges.find(value);
  if (it == options.refinedRanges.end())
    return forward;
  auto bound = normalizeRangeForValue(value, it->second);
  if (!bound)
    return forward;
  if (auto intersected =
          intrange_detail::intersectIntRanges(forward.getValue(), *bound))
    return IntegerValueRange(*intersected);
  // Keep the forward range on empty/contradictory intersections instead of
  // fabricating an invalid interval.
  return forward;
}

void ForwardIntRangeAnalysis::initializeConstant(Value value) {
  if (!options.lazyConstants)
    return;
  auto constOp = value.getDefiningOp<ONNXConstantOp>();
  if (!constOp || !shouldAnalyzeOp(constOp))
    return;
  auto *lattice = getLatticeElement(value);
  if (!lattice->getValue().isUninitialized())
    return;
  auto elem = inferConstantIntRange(value, &getConstantCache());
  IntegerValueRange init =
      elem ? IntegerValueRange(*elem) : IntegerValueRange::getMaxRange(value);
  init = refineWithBounds(value, init);
  propagateIfChanged(lattice, lattice->join(init));
}

std::optional<ConstantIntRanges>
ForwardIntRangeAnalysis::inferQuotientRemainder(
    Operation *op, ArrayRef<IntegerValueRange> argRanges, bool &delayed) {
  delayed = false;
  if (!options.enableQuotientRemainderRefinement)
    return std::nullopt;
  auto sub = dyn_cast<ONNXSubOp>(op);
  if (!sub || argRanges.size() < 2)
    return std::nullopt;
  auto mul = sub.getB().getDefiningOp<ONNXMulOp>();
  if (!mul || !shouldAnalyzeOp(mul))
    return std::nullopt;

  ONNXDivOp div;
  Value factorVal;
  if (auto lhsDiv = mul.getA().getDefiningOp<ONNXDivOp>();
      lhsDiv && lhsDiv.getA() == sub.getA()) {
    div = lhsDiv;
    factorVal = mul.getB();
  } else if (auto rhsDiv = mul.getB().getDefiningOp<ONNXDivOp>();
      rhsDiv && rhsDiv.getA() == sub.getA()) {
    div = rhsDiv;
    factorVal = mul.getA();
  }
  if (!div || !shouldAnalyzeOp(div))
    return std::nullopt;

  Value divisorVal = div.getB();
  auto elemTy = dyn_cast<IntegerType>(getElementTypeOrSelf(sub.getType()));
  if (!elemTy || elemTy.getWidth() == 0 ||
      getElementTypeOrSelf(sub.getA().getType()) != elemTy ||
      getElementTypeOrSelf(divisorVal.getType()) != elemTy ||
      getElementTypeOrSelf(factorVal.getType()) != elemTy)
    return std::nullopt;

  // Register dependencies on divisor and factor before joining Sub's result so
  // a broader interval is not joined first.
  initializeConstant(divisorVal);
  initializeConstant(factorVal);
  const auto *divisor =
      getLatticeElementFor(getProgramPointAfter(op), divisorVal);
  const auto *factor =
      getLatticeElementFor(getProgramPointAfter(op), factorVal);
  if (divisor->getValue().isUninitialized() ||
      factor->getValue().isUninitialized()) {
    Region *opRegion = op->getParentRegion();
    if ((divisor->getValue().isUninitialized() &&
            divisorVal.getParentRegion() == opRegion) ||
        (factor->getValue().isUninitialized() &&
            factorVal.getParentRegion() == opRegion))
      delayed = true;
    return std::nullopt;
  }

  if (argRanges[0].isUninitialized())
    return std::nullopt;

  const ConstantIntRanges &lhs = argRanges[0].getValue();
  auto divCst = divisor->getValue().getValue().getConstantValue();
  auto mulCst = factor->getValue().getValue().getConstantValue();
  if (!divCst || !mulCst || *divCst != *mulCst)
    return std::nullopt;

  unsigned width = elemTy.getWidth();
  if (lhs.umin().getBitWidth() != width || divCst->getBitWidth() != width)
    return std::nullopt;

  bool isUnsigned = intrange_detail::isUnsignedIntType(elemTy);
  if (!isUnsigned && lhs.smin().isNegative())
    return std::nullopt;
  if (isUnsigned ? divCst->isZero() : !divCst->isStrictlyPositive())
    return std::nullopt;

  // For nonnegative x and positive c, x - (x / c) * c lies in [0, c - 1].
  // For signed types c > 0 implies (c - 1) is non-negative, so fromUnsigned
  // yields tight signed and unsigned bounds [0, c - 1]; for unsigned types it
  // preserves exact unsigned bounds even when (c - 1) has the MSB set.
  return ConstantIntRanges::fromUnsigned(APInt::getZero(width), *divCst - 1);
}

void ForwardIntRangeAnalysis::setToEntryState(ForwardIntRangeLattice *lattice) {
  Value anchor = lattice->getAnchor();
  IntegerValueRange init = IntegerValueRange::getMaxRange(anchor);
  if (auto it = options.entryRanges.find(anchor);
      it != options.entryRanges.end()) {
    if (auto normalized = normalizeRangeForValue(anchor, it->second))
      init = IntegerValueRange(*normalized);
  }
  init = refineWithBounds(anchor, init);
  propagateIfChanged(lattice, lattice->join(init));
}

LogicalResult ForwardIntRangeAnalysis::visitOperation(Operation *op,
    ArrayRef<const ForwardIntRangeLattice *> operands,
    ArrayRef<ForwardIntRangeLattice *> results) {
  auto interface = dyn_cast<InferIntRangeInterface>(op);
  if (!shouldAnalyzeOp(op) || !interface) {
    setAllToEntryStates(results);
    return success();
  }
  if (isa<ONNXConstantOp>(op)) {
    if (options.lazyConstants)
      return success();
    Value result = op->getResult(0);
    auto elem = inferConstantIntRange(result, &getConstantCache());
    IntegerValueRange init = elem ? IntegerValueRange(*elem)
                                  : IntegerValueRange::getMaxRange(result);
    init = refineWithBounds(result, init);
    propagateIfChanged(results[0], results[0]->join(init));
    return success();
  }

  SmallVector<IntegerValueRange> argRanges;
  argRanges.reserve(operands.size());
  for (auto [value, lattice] : llvm::zip(op->getOperands(), operands)) {
    if (value.getDefiningOp<ONNXConstantOp>())
      initializeConstant(value);
    argRanges.push_back(lattice->getValue());
  }

  bool delayed = false;
  std::optional<ConstantIntRanges> remainder =
      inferQuotientRemainder(op, argRanges, delayed);
  if (delayed)
    return success();

  interface.inferResultRangesFromOptional(
      argRanges, [&](Value value, const IntegerValueRange &range) {
        auto result = dyn_cast<OpResult>(value);
        if (!result || result.getOwner() != op)
          return;
        IntegerValueRange candidate = range;
        if (remainder && !candidate.isUninitialized()) {
          if (auto narrowed = intrange_detail::intersectIntRanges(
                  candidate.getValue(), *remainder))
            candidate = IntegerValueRange(*narrowed);
        }
        candidate = refineWithBounds(value, candidate);
        ForwardIntRangeLattice *lattice = results[result.getResultNumber()];
        propagateIfChanged(lattice, lattice->join(candidate));
      });
  return success();
}

std::unique_ptr<DataFlowSolver> runForwardIntRangeAnalysis(
    Operation *root, ForwardIntRangeAnalysisOptions options) {
  if (!root)
    return nullptr;
  auto solver = std::make_unique<DataFlowSolver>(
      DataFlowConfig().setInterprocedural(false));
  solver->load<dataflow::DeadCodeAnalysis>();
  solver->load<ForwardIntRangeAnalysis>(std::move(options));
  if (failed(solver->initializeAndRun(root)))
    return nullptr;
  return solver;
}

IntegerValueRange lookupForwardIntRange(
    const DataFlowSolver &solver, Value value) {
  if (const auto *lattice = solver.lookupState<ForwardIntRangeLattice>(value))
    return lattice->getValue();
  return IntegerValueRange();
}

} // namespace onnx_mlir
