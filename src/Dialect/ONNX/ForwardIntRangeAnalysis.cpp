/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/ForwardIntRangeAnalysis.hpp"

#include "src/Dialect/ONNX/IntRangeHelpers.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"

#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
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

bool ForwardIntRangeAnalysis::shouldRecurseIntoRegions(
    Operation *op, Operation *top) const {
  if (op == top)
    return true;
  if (shouldAnalyzeOp(op))
    return true;
  if (options.scopeOp &&
      (op == options.scopeOp || op->isProperAncestor(options.scopeOp)))
    return true;
  if (options.scopeBlock) {
    Operation *blockParent = options.scopeBlock->getParentOp();
    if (blockParent && (op == blockParent || op->isProperAncestor(blockParent)))
      return true;
  }
  if (!options.scopeOp && !options.scopeBlock &&
      (isa<CallableOpInterface>(op) || op->hasTrait<OpTrait::SymbolTable>()))
    return true;
  return false;
}

LogicalResult ForwardIntRangeAnalysis::initialize(Operation *top) {
  for (Region &region : top->getRegions()) {
    if (region.empty())
      continue;
    for (Value argument : region.front().getArguments())
      setToEntryState(getLatticeElement(argument));
  }
  return initializeRecursively(top, top);
}

LogicalResult ForwardIntRangeAnalysis::initializeRecursively(
    Operation *op, Operation *top) {
  if (failed(this->visit(getProgramPointAfter(op))))
    return failure();
  if (!shouldRecurseIntoRegions(op, top))
    return success();
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      getOrCreate<dataflow::Executable>(getProgramPointBefore(&block))
          ->blockContentSubscribe(this);
      if (failed(this->visit(getProgramPointBefore(&block))))
        return failure();
      for (Operation &nested : block)
        if (failed(initializeRecursively(&nested, top)))
          return failure();
    }
  }
  return success();
}

LogicalResult ForwardIntRangeAnalysis::visit(ProgramPoint *point) {
  if (point->isBlockStart()) {
    Block *block = point->getBlock();
    if (block->isEntryBlock()) {
      if (auto deferred =
              dyn_cast_or_null<ONNXDeferredFoldableOp>(block->getParentOp())) {
        if (!shouldAnalyzeOp(deferred))
          return success();
        if (block->getNumArguments() == 0)
          return success();
        if (!getOrCreate<dataflow::Executable>(point)->isLive())
          return success();
        if (deferred.getCaptures().size() != block->getNumArguments()) {
          for (Value arg : block->getArguments())
            setToEntryState(getLatticeElement(arg));
          return success();
        }
        for (auto [capture, arg] :
            llvm::zip(deferred.getCaptures(), block->getArguments())) {
          initializeConstant(capture);
          const auto *srcLattice = getLatticeElementFor(point, capture);
          IntegerValueRange candidate =
              refineWithBounds(arg, srcLattice->getValue());
          ForwardIntRangeLattice *dstLattice = getLatticeElement(arg);
          propagateIfChanged(dstLattice, dstLattice->join(candidate));
        }
        return success();
      }
      if (auto branch =
              dyn_cast_or_null<RegionBranchOpInterface>(block->getParentOp())) {
        if (!shouldAnalyzeOp(branch))
          return success();
        if (block->getNumArguments() == 0)
          return success();
        if (!getOrCreate<dataflow::Executable>(point)->isLive())
          return success();
        for (Value operand :
            branch.getEntrySuccessorOperands(block->getParent()))
          initializeConstant(operand);
        return SparseForwardDataFlowAnalysis::visit(point);
      }
    }
    return SparseForwardDataFlowAnalysis::visit(point);
  }

  Operation *op = point->getPrevOp();
  if (op->getNumResults() == 0)
    return success();
  if (auto branch = dyn_cast<RegionBranchOpInterface>(op)) {
    if (op->getBlock() != nullptr && !getOrCreate<dataflow::Executable>(
                                         getProgramPointBefore(op->getBlock()))
                                         ->isLive())
      return success();
    if (!shouldAnalyzeOp(branch)) {
      for (Value result : branch->getResults())
        setToEntryState(getLatticeElement(result));
      return success();
    }
    if (auto deferred = dyn_cast<ONNXDeferredFoldableOp>(op)) {
      if (deferred.getBody().empty() || deferred.getBody().front().empty()) {
        for (Value result : deferred.getResults())
          setToEntryState(getLatticeElement(result));
        return success();
      }
      // DeadCodeAnalysis::visitRegionBranchOperation bails out unless a
      // Lattice<ConstantValue> analysis (such as SparseConstantPropagation)
      // initializes every capture. ONNXDeferredFoldableOp always executes its
      // single body block once whenever its parent block is live.
      Block &body = deferred.getBody().front();
      auto *bodyExecutable =
          getOrCreate<dataflow::Executable>(getProgramPointBefore(&body));
      propagateIfChanged(bodyExecutable, bodyExecutable->setToLive());
      auto yield = dyn_cast<ONNXYieldOp>(body.getTerminator());
      if (!yield || yield.getNumOperands() != deferred.getNumResults()) {
        for (Value result : deferred.getResults())
          setToEntryState(getLatticeElement(result));
        return success();
      }
      for (auto [yieldOperand, result] :
          llvm::zip(yield.getOperands(), deferred.getResults())) {
        initializeConstant(yieldOperand);
        const auto *srcLattice = getLatticeElementFor(point, yieldOperand);
        IntegerValueRange candidate =
            refineWithBounds(result, srcLattice->getValue());
        ForwardIntRangeLattice *dstLattice = getLatticeElement(result);
        propagateIfChanged(dstLattice, dstLattice->join(candidate));
      }
      return success();
    }
  }
  return SparseForwardDataFlowAnalysis::visit(point);
}

bool ForwardIntRangeAnalysis::shouldAnalyzeOp(Operation *op) const {
  if (!op)
    return false;
  if (options.skipOpsWithRegions && op->getNumRegions() != 0)
    return false;
  if (options.excludedOps.contains(op))
    return false;
  if (options.excludeOp && options.excludeOp(op))
    return false;
  bool directScopeMatch =
      (!options.scopeOp || op->getParentOp() == options.scopeOp) &&
      (!options.scopeBlock || op->getBlock() == options.scopeBlock);
  if (auto enclosingDeferred =
          dyn_cast_or_null<ONNXDeferredFoldableOp>(op->getParentOp())) {
    bool explicitlyTargeted =
        (options.scopeOp && options.scopeOp == enclosingDeferred) ||
        (options.scopeBlock && options.scopeBlock == op->getBlock());
    if (explicitlyTargeted)
      return directScopeMatch;
    return shouldAnalyzeOp(enclosingDeferred);
  }
  return directScopeMatch;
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
