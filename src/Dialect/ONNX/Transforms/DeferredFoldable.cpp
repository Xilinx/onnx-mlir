/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

// Form flat deferred expressions bottom-up after ordinary constant rewrites.
// Each round rewrites only operations outside existing expression bodies.
// New operations become eligible on the next round; body operations never do.
// Captured expressions are flattened, and unshared bodies can be extended
// in place to avoid repeatedly cloning a growing chain.

#include "src/Dialect/ONNX/Transforms/DeferredFoldable.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/Transforms/ConstProp.hpp"
#include "src/Dialect/ONNX/Transforms/ResultNamesUpdater.hpp"
#include "src/Interface/DeferredConstantOpInterface.hpp"
#include "src/Pass/Passes.hpp"

#include <algorithm>

using namespace mlir;
using namespace onnx_mlir;

namespace onnx_mlir {
#define GEN_PASS_DEF_FORMDEFERREDFOLDABLEEXPRESSIONSPASS
#include "src/Dialect/ONNX/Transforms/Passes.h.inc"
} // namespace onnx_mlir

namespace {

// Non-tensor ConstantLike values are compiler metadata rather than replaceable
// initializer payloads. Keep their defining operation in a deferred expression
// so dialect verifier contracts, such as TOSA's resolvable shape operands,
// remain valid inside the isolated body.
bool shouldInlineConstant(Value value) {
  return isConstLikeValue(value) && !isa<TensorType, NoneType>(value.getType());
}

// Select pure, regionless computations that could extend a deferred expression
// if their operands become constant-foldable. Existing deferred values serve
// as operands. Operations already inside a deferred body are skipped.
bool isFormationCandidate(Operation *op) {
  return op && op->getNumOperands() != 0 && op->getNumResults() != 0 &&
         op->getNumRegions() == 0 &&
         !isa<DeferredConstantOpInterface, ONNXYieldOp>(op) &&
         !op->getParentOfType<ONNXDeferredFoldableOp>() && isPure(op);
}

// Checking the direct operands is sufficient: a DeferredFoldable result is
// already known to be constant-foldable.
bool canFormDeferredFoldableExpression(
    Operation *op, bool requireDeferredSource = false) {
  return isFormationCandidate(op) &&
         llvm::all_of(op->getOperands(), isConstantOrDeferredValue) &&
         (!requireDeferredSource ||
             llvm::any_of(op->getOperands(), isDeferredConstant));
}

// Import a deferred body into the current block with remapped captures.
// The source may have other users, so clone rather than move its operations.
SmallVector<Value> cloneDeferredBodyInto(
    ONNXDeferredFoldableOp source, ValueRange captures, OpBuilder &builder) {
  IRMapping mapping;
  for (auto [argument, capture] :
      llvm::zip_equal(source.getBody().getArguments(), captures))
    mapping.map(argument, capture);
  for (Operation &operation : source.getBody().front().without_terminator())
    builder.clone(operation, mapping);
  auto yield = cast<ONNXYieldOp>(source.getBody().front().getTerminator());
  SmallVector<Value> results;
  for (Value value : yield.getOperands())
    results.push_back(mapping.lookup(value));
  return results;
}

// Construction mechanics for one operation whose direct operands satisfy the
// deferred-expression contract. Matching policy belongs to the fallback
// pattern (and the checked public single-operation entry point), rather than
// this builder.
class DeferredFoldableExpressionBuilder {
public:
  // Replace the operation with one deferred expression per result.
  static FailureOr<SmallVector<Value>> build(
      Operation *op, RewriterBase &rewriter) {
    assert(canFormDeferredFoldableExpression(op) &&
           "expected an eligible direct constant expression");
    if (op->getNumResults() == 1) {
      FailureOr<Value> result = buildSingleResult(op, rewriter);
      if (failed(result))
        return failure();
      return SmallVector<Value>{*result};
    }
    return buildMultiResult(op, rewriter);
  }

private:
  // Reuse a single unshared operand wrapper only when its new captures
  // dominate it; otherwise build a new wrapper at the consuming operation.
  static ONNXDeferredFoldableOp findExtensibleDeferredFoldable(Operation *op) {
    ONNXDeferredFoldableOp extensible;
    bool hasMultipleDeferredWrappers = false;
    for (Value operand : op->getOperands()) {
      auto nested =
          dyn_cast_or_null<ONNXDeferredFoldableOp>(operand.getDefiningOp());
      if (nested && nested.getNumResults() != 1)
        return {};
      if (!nested)
        continue;
      if (!extensible)
        extensible = nested;
      else if (extensible != nested)
        hasMultipleDeferredWrappers = true;
    }
    bool capturesDominateExtensible = true;
    if (extensible) {
      DominanceInfo dominance(extensible->getParentOp());
      capturesDominateExtensible =
          llvm::all_of(op->getOperands(), [&](Value operand) {
            return operand == extensible.getResult(0) ||
                   shouldInlineConstant(operand) ||
                   dominance.dominates(operand, extensible.getOperation());
          });
    }
    if (extensible && !hasMultipleDeferredWrappers &&
        capturesDominateExtensible &&
        llvm::all_of(extensible.getResult(0).getUses(),
            [&](OpOperand &use) { return use.getOwner() == op; }))
      return extensible;
    return {};
  }

  // Append the consumer to a reusable body, adding captures and updating the
  // yielded value, result type and provenance before replacing the consumer.
  static Value extendDeferredFoldable(Operation *op,
      ONNXDeferredFoldableOp extensible, RewriterBase &rewriter) {
    Block &body = extensible.getBody().front();
    auto oldYield = cast<ONNXYieldOp>(body.getTerminator());
    Value prefix = oldYield.getOperand(0);
    IRMapping mapping;
    mapping.map(extensible.getResult(0), prefix);

    OpBuilder::InsertionGuard guard(rewriter);
    OpBuilder &bodyBuilder = rewriter;
    bodyBuilder.setInsertionPoint(oldYield);

    DenseMap<Value, BlockArgument> captureArguments;
    for (auto [capture, argument] :
        llvm::zip_equal(extensible.getCaptures(), body.getArguments()))
      captureArguments.try_emplace(capture, argument);
    for (Value operand : op->getOperands()) {
      if (operand == extensible.getResult(0))
        continue;
      if (mapping.contains(operand))
        continue;
      if (shouldInlineConstant(operand)) {
        Operation *clone = bodyBuilder.clone(*operand.getDefiningOp());
        mapping.map(operand, clone->getResult(0));
        continue;
      }
      BlockArgument argument = captureArguments.lookup(operand);
      if (!argument) {
        rewriter.modifyOpInPlace(extensible, [&]() {
          extensible.getCapturesMutable().append(operand);
          argument = body.addArgument(operand.getType(), op->getLoc());
        });
        captureArguments.try_emplace(operand, argument);
      }
      mapping.map(operand, argument);
    }

    Operation *terminal = bodyBuilder.clone(*op, mapping);
    ONNXYieldOp::create(bodyBuilder, op->getLoc(), terminal->getResult(0));
    rewriter.eraseOp(oldYield);
    rewriter.modifyOpInPlace(extensible, [&]() {
      extensible.getResult(0).setType(op->getResult(0).getType());
      extensible->setLoc(op->getLoc());
      for (StringRef name : {"onnx_node_name", "ResultNames"}) {
        if (Attribute attr = op->getAttr(name))
          extensible->setAttr(name, attr);
        else
          extensible->removeAttr(name);
      }
    });
    rewriter.replaceOp(op, extensible.getResult(0));
    return extensible.getResult(0);
  }

  // Collect unique external inputs in operand order. Nested expressions
  // contribute their captures because their bodies will be inlined.
  static SmallVector<Value> collectCaptures(Operation *op) {
    SmallVector<Value> captures;
    DenseMap<Value, unsigned> captureIndices;
    auto addCapture = [&](Value capture) {
      auto [it, inserted] =
          captureIndices.try_emplace(capture, captures.size());
      if (inserted)
        captures.push_back(capture);
      return it->second;
    };
    for (Value operand : op->getOperands()) {
      if (auto nested = dyn_cast_or_null<ONNXDeferredFoldableOp>(
              operand.getDefiningOp())) {
        for (Value capture : nested.getCaptures())
          addCapture(capture);
      } else if (!shouldInlineConstant(operand)) {
        addCapture(operand);
      }
    }

    return captures;
  }

  // Build an isolated body for one result, inlining nested deferred operands
  // and cloning non-tensor metadata constants needed by body verifiers.
  static ONNXDeferredFoldableOp buildDeferredFoldableForResults(
      Operation *op, ArrayRef<Value> captures, RewriterBase &rewriter) {
    DenseMap<Value, unsigned> captureIndices;
    for (auto [index, capture] : llvm::enumerate(captures))
      captureIndices.try_emplace(capture, index);
    auto deferred = ONNXDeferredFoldableOp::create(
        rewriter, op->getLoc(), op->getResultTypes(), captures);
    if (Attribute nodeName = op->getAttr("onnx_node_name"))
      deferred->setAttr("onnx_node_name", nodeName);

    if (Attribute resultNames = op->getAttr("ResultNames"))
      deferred->setAttr("ResultNames", resultNames);

    Region &body = deferred.getBody();
    Block *block = rewriter.createBlock(&body);
    SmallVector<BlockArgument> arguments;
    arguments.reserve(captures.size());
    for (Value capture : captures)
      arguments.push_back(block->addArgument(capture.getType(), op->getLoc()));

    OpBuilder::InsertionGuard guard(rewriter);
    OpBuilder &bodyBuilder = rewriter;
    bodyBuilder.setInsertionPointToStart(block);
    IRMapping expressionMapping;
    for (Value operand : op->getOperands()) {
      if (expressionMapping.contains(operand))
        continue;
      if (shouldInlineConstant(operand)) {
        Operation *clone = bodyBuilder.clone(*operand.getDefiningOp());
        expressionMapping.map(operand, clone->getResult(0));
        continue;
      }
      if (auto nested = dyn_cast_or_null<ONNXDeferredFoldableOp>(
              operand.getDefiningOp())) {
        SmallVector<Value> nestedCaptures;
        for (Value capture : nested.getCaptures())
          nestedCaptures.push_back(arguments[captureIndices.lookup(capture)]);
        SmallVector<Value> values =
            cloneDeferredBodyInto(nested, nestedCaptures, bodyBuilder);
        for (auto [result, value] :
            llvm::zip_equal(nested.getResults(), values))
          expressionMapping.map(result, value);
        continue;
      }
      expressionMapping.map(operand, arguments[captureIndices.lookup(operand)]);
    }

    Operation *terminal = bodyBuilder.clone(*op, expressionMapping);
    ONNXYieldOp::create(bodyBuilder, op->getLoc(), terminal->getResults());
    for (Operation &operation :
        llvm::make_early_inc_range(llvm::drop_begin(llvm::reverse(*block))))
      if (operation.use_empty())
        rewriter.eraseOp(&operation);
    return deferred;
  }

  // Prefer extending an unshared operand body over cloning its computation.
  static FailureOr<Value> buildSingleResult(
      Operation *op, RewriterBase &rewriter) {
    assert(op->getNumResults() == 1);
    if (auto extensible = findExtensibleDeferredFoldable(op))
      return extendDeferredFoldable(op, extensible, rewriter);
    SmallVector<Value> captures = collectCaptures(op);
    Value replacement =
        buildDeferredFoldableForResults(op, captures, rewriter).getResult(0);
    rewriter.replaceOp(op, replacement);
    return replacement;
  }

  // Retain a multi-result producer once, preserving sharing between results.
  static FailureOr<SmallVector<Value>> buildMultiResult(
      Operation *op, RewriterBase &rewriter) {
    SmallVector<Value> captures = collectCaptures(op);
    auto deferred = buildDeferredFoldableForResults(op, captures, rewriter);
    SmallVector<Value> replacements(
        deferred.getResults().begin(), deferred.getResults().end());
    rewriter.replaceOp(op, replacements);
    return replacements;
  }
};

// Apply a body pattern to the new operation before the outer worklist can
// revisit a user. Existing body operations were normalized on entry or when
// they were created. A captured body is cloned in that same form.
void applyBodyPattern(Operation *op, const FrozenRewritePatternSet &patterns,
    PatternRewriter &rewriter) {
  if (!patterns.getOpSpecificNativePatterns().contains(op->getName()))
    return;
  OpBuilder::InsertionGuard guard(rewriter);
  PatternApplicator applicator(patterns);
  applicator.applyDefaultCostModel();
  (void)applicator.matchAndRewrite(op, rewriter);
}

// Retain a pure, regionless operation with at least one operand and result when
// every direct operand is ConstantLike or a DeferredConstant. The ordinary
// fallback additionally requires a DeferredConstant operand. Greedy requeueing
// grows chains bottom-up, while the builder flattens direct deferred expression
// operands. Give this pattern lower benefit than ordinary rewrites so they can
// consume the original operation first.
class FormDeferredFoldableExpression : public RewritePattern {
public:
  FormDeferredFoldableExpression(MLIRContext *context, PatternBenefit benefit,
      bool requireDeferredSource,
      std::optional<FrozenRewritePatternSet> bodyPatterns)
      : RewritePattern(MatchAnyOpTypeTag(), benefit, context),
        requireDeferredSource(requireDeferredSource),
        bodyPatterns(std::move(bodyPatterns)) {}

  LogicalResult matchAndRewrite(
      Operation *op, PatternRewriter &rewriter) const override {
    if (!canFormDeferredFoldableExpression(op, requireDeferredSource))
      return failure();
    auto results = DeferredFoldableExpressionBuilder::build(op, rewriter);
    if (failed(results))
      return failure();
    if (bodyPatterns) {
      auto deferred = results->front().getDefiningOp<ONNXDeferredFoldableOp>();
      applyBodyPattern(
          deferred.getTerminalOperation(0), *bodyPatterns, rewriter);
    }
    return success();
  }

private:
  bool requireDeferredSource;
  std::optional<FrozenRewritePatternSet> bodyPatterns;
};

// Keep an existing deferred expression flat when ordinary formation replaces
// one of its captured producers with another deferred expression. Formation
// cannot match the outer wrapper itself, so this canonicalization inlines a
// direct deferred expression capture and deduplicates its captures.
class FlattenDeferredFoldableCapture
    : public OpRewritePattern<ONNXDeferredFoldableOp> {
public:
  FlattenDeferredFoldableCapture(MLIRContext *context, PatternBenefit benefit,
      std::optional<FrozenRewritePatternSet> bodyPatterns)
      : OpRewritePattern(context, benefit),
        bodyPatterns(std::move(bodyPatterns)) {}

  LogicalResult matchAndRewrite(ONNXDeferredFoldableOp deferred,
      PatternRewriter &rewriter) const override {
    ONNXDeferredFoldableOp nested;
    SmallVector<unsigned> captureIndices;
    for (auto [index, capture] : llvm::enumerate(deferred.getCaptures())) {
      auto producer = capture.getDefiningOp<ONNXDeferredFoldableOp>();
      if (!producer || (nested && producer != nested))
        continue;
      nested = producer;
      captureIndices.push_back(index);
    }
    if (!nested)
      return failure();

    Block &body = deferred.getBody().front();
    auto getOrAddCaptureArgument = [&](Value capture) -> BlockArgument {
      for (auto [index, existing] : llvm::enumerate(deferred.getCaptures()))
        if (existing == capture)
          return body.getArgument(index);

      BlockArgument argument;
      rewriter.modifyOpInPlace(deferred, [&]() {
        deferred.getCapturesMutable().append(capture);
        argument = body.addArgument(capture.getType(), deferred.getLoc());
      });
      return argument;
    };

    SmallVector<BlockArgument> oldArguments;
    for (unsigned captureIndex : captureIndices)
      oldArguments.push_back(body.getArgument(captureIndex));
    SmallVector<Value> nestedCaptures;
    for (Value capture : nested.getCaptures())
      nestedCaptures.push_back(getOrAddCaptureArgument(capture));

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&body);
    SmallVector<Value> nestedResults =
        cloneDeferredBodyInto(nested, nestedCaptures, rewriter);
    for (auto [captureIndex, oldArgument] :
        llvm::zip_equal(captureIndices, oldArguments)) {
      unsigned resultIndex =
          cast<OpResult>(deferred.getCaptures()[captureIndex])
              .getResultNumber();
      rewriter.replaceAllUsesWith(oldArgument, nestedResults[resultIndex]);
    }
    rewriter.modifyOpInPlace(deferred, [&]() {
      for (unsigned captureIndex : llvm::reverse(captureIndices)) {
        deferred->eraseOperand(captureIndex);
        body.eraseArgument(captureIndex);
      }
    });
    for (Operation &operation :
        llvm::make_early_inc_range(llvm::drop_begin(llvm::reverse(body))))
      if (operation.use_empty())
        rewriter.eraseOp(&operation);
    if (nested->use_empty())
      rewriter.eraseOp(nested);
    // Inlining exposes the producers of the old capture to their body users.
    if (bodyPatterns)
      for (Operation &op :
          llvm::make_early_inc_range(body.without_terminator()))
        applyBodyPattern(&op, *bodyPatterns, rewriter);
    return success();
  }

private:
  std::optional<FrozenRewritePatternSet> bodyPatterns;
};

// Form expressions without evaluating them, preserving result-name updates.
LogicalResult formDeferredFoldableExpressions(
    func::FuncOp function, bool enableQDQ) {
  MLIRContext *context = function.getContext();
  RewritePatternSet patterns(context);
  populateFormDeferredFoldableExpressionPatterns(
      patterns, PatternBenefit(1), /*requireDeferredSource=*/true);
  GreedyRewriteConfig config;
  config.enableFolding(false)
      .enableConstantCSE(false)
      .setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
  if (failed(applyPatternsOutsideDeferredFoldable(
          function, FrozenRewritePatternSet(std::move(patterns)), config)))
    return failure();
  // This standalone pass only forms expressions. Batch body rewrites before
  // returning to the pipeline, where consumers can inspect the yielded ops.
  if (enableQDQ) {
    ResultNamesUpdater names;
    return normalizeDequantizationInDeferredBodies(function, &names);
  }
  return success();
}

struct FormDeferredFoldableExpressionsPass
    : public onnx_mlir::impl::FormDeferredFoldableExpressionsPassBase<
          FormDeferredFoldableExpressionsPass> {
  using Base::Base;

  void runOnOperation() final {
    if (failed(formDeferredFoldableExpressions(getOperation(), enableQDQ)))
      signalPassFailure();
  }
};

} // namespace

static bool simplifyUnprotectedRegions(Region &region, IRRewriter &rewriter,
    const llvm::SmallPtrSetImpl<Region *> &protectedRegions, bool mergeBlocks) {
  if (!protectedRegions.contains(&region))
    return succeeded(simplifyRegions(rewriter, region, mergeBlocks));

  bool changed = false;
  for (Block &block : region)
    for (Operation &op : block) {
      if (isa<ONNXDeferredFoldableOp>(op))
        continue;
      for (Region &child : op.getRegions())
        changed |= simplifyUnprotectedRegions(
            child, rewriter, protectedRegions, mergeBlocks);
    }
  return changed;
}

static bool simplifyRegionsOutsideDeferredBodies(
    Region &scope, IRRewriter &rewriter, GreedySimplifyRegionLevel level) {
  if (level == GreedySimplifyRegionLevel::Disabled)
    return false;

  // The pinned region simplifier visits descendant regions recursively.
  // Invoke it only on subtrees that contain no deferred bodies.
  llvm::SmallPtrSet<Region *, 8> protectedRegions;
  scope.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!isa<ONNXDeferredFoldableOp>(op))
      return WalkResult::advance();
    for (Region *region = op->getParentRegion(); region;
        region = region->getParentRegion()) {
      if (!protectedRegions.insert(region).second || region == &scope)
        break;
    }
    return WalkResult::skip();
  });
  return simplifyUnprotectedRegions(scope, rewriter, protectedRegions,
      level == GreedySimplifyRegionLevel::Aggressive);
}

struct ExistingRewriteOps : RewriterBase::ForwardingListener {
  using ForwardingListener::ForwardingListener;

  void notifyOperationErased(Operation *op) override {
    operations.erase(op);
    ForwardingListener::notifyOperationErased(op);
  }

  llvm::SmallPtrSet<Operation *, 16> operations;
};

static LogicalResult rewriteFunctionOutsideDeferredBodies(func::FuncOp function,
    const FrozenRewritePatternSet &patterns, GreedyRewriteConfig config) {
  Region *scope = config.getScope() ? config.getScope() : &function.getBody();
  if (!function.getBody().isAncestor(scope))
    return function.emitError("deferred rewrite scope is outside the function");
  Operation *scopeOwner = scope->getParentOp();
  if (isa<ONNXDeferredFoldableOp>(scopeOwner) ||
      scopeOwner->getParentOfType<ONNXDeferredFoldableOp>())
    return success();

  // The selected-op driver must not enqueue any new body operations.
  // Keep the caller's original set across rescans when it asked for
  // ExistingOps.
  const bool existingOnly =
      config.getStrictness() == GreedyRewriteStrictness::ExistingOps;
  ExistingRewriteOps existing(config.getListener());
  if (existingOnly)
    config.setListener(&existing);
  config.setStrictness(GreedyRewriteStrictness::ExistingOps).setScope(scope);
  IRRewriter rewriter(function.getContext(), config.getListener());
  const int64_t limit = config.getMaxIterations();
  for (int64_t iteration = 0;
      limit == GreedyRewriteConfig::kNoLimit || iteration < limit;
      ++iteration) {
    // Replace the region-based greedy driver's recursive worklist collection:
    // include DeferredFoldable operations, but skip their bodies.
    SmallVector<Operation *> operations;
    bool erasedUnreachable =
        succeeded(eraseUnreachableBlocks(rewriter, *scope, /*recurse=*/false));
    bool topDown = config.getUseTopDownTraversal();
    auto collect = [&](Operation *op, const WalkStage &stage) -> WalkResult {
      if (isa<ONNXDeferredFoldableOp>(op)) {
        operations.push_back(op);
        return WalkResult::skip();
      }
      // As in region greedy rewriting, do not give patterns unreachable IR.
      if (stage.isBeforeAllRegions() &&
          llvm::any_of(op->getRegions(), [](Region &region) {
            return !region.empty() && !region.hasOneBlock();
          }))
        erasedUnreachable |= succeeded(eraseUnreachableBlocks(
            rewriter, op->getRegions(), /*recurse=*/false));
      if (topDown ? stage.isBeforeAllRegions() : stage.isAfterAllRegions())
        operations.push_back(op);
      return WalkResult::advance();
    };
    for (Block &block : *scope)
      for (Operation &op : block)
        op.walk(collect);
    if (existingOnly) {
      if (iteration == 0)
        existing.operations.insert_range(operations);
      else
        llvm::erase_if(operations,
            [&](Operation *op) { return !existing.operations.contains(op); });
    }
    // The selected-op driver skips the region driver's initial constant CSE.
    // Seed the same folder from the outer operations only.
    if (config.isConstantCSEEnabled() && scope == &function.getBody()) {
      OperationFolder folder(function.getContext(), config.getListener());
      llvm::erase_if(operations, [&](Operation *op) {
        Attribute value;
        return matchPattern(op, m_Constant(&value)) &&
               !folder.insertKnownConstant(op, value);
      });
    }
    // Greedy uses a stack. Only its preorder traversal reverses the seeds.
    if (topDown)
      std::reverse(operations.begin(), operations.end());

    // Delegate pattern application, folding and worklist processing to greedy.
    bool changed = false;
    LogicalResult result =
        applyOpPatternsGreedily(operations, patterns, config, &changed);
    changed |= simplifyRegionsOutsideDeferredBodies(
        *scope, rewriter, config.getRegionSimplificationLevel());
    // The rewrite limit applies to one iteration. A nonempty worklist at
    // that limit is a failure only if we cannot make progress.
    if (!changed && (!erasedUnreachable || failed(result)))
      return result;

    // Reproduce the region-based greedy driver's fixed-point rescanning,
    // collecting new outer operations and revisiting transitive users that
    // the selected-op driver's notifications alone may not requeue.
  }
  return failure();
}

LogicalResult onnx_mlir::applyPatternsOutsideDeferredFoldable(
    func::FuncOp function, RewritePatternSet &&patterns,
    RewriterBase::Listener *listener, bool enableFolding) {
  GreedyRewriteConfig config;
  config.setListener(listener).enableFolding(enableFolding);
  return rewriteFunctionOutsideDeferredBodies(
      function, FrozenRewritePatternSet(std::move(patterns)), config);
}

LogicalResult onnx_mlir::applyPatternsOutsideDeferredFoldable(Operation *root,
    const FrozenRewritePatternSet &patterns, GreedyRewriteConfig config) {
  NamePreservingListener listener(config.getListener());
  config.setListener(&listener);
  if (auto function = dyn_cast<func::FuncOp>(root))
    return rewriteFunctionOutsideDeferredBodies(function, patterns, config);

  auto module = dyn_cast<ModuleOp>(root);
  if (!module)
    return root->emitError(
        "expected a module or function for deferred rewrites");
  if (Region *scope = config.getScope()) {
    Operation *owner = scope->getParentOp();
    auto function = dyn_cast<func::FuncOp>(owner);
    if (!function)
      function = owner->getParentOfType<func::FuncOp>();
    if (!function || function->getParentOp() != module.getOperation())
      return module.emitError(
          "deferred rewrite scope is outside a module function");
    return rewriteFunctionOutsideDeferredBodies(function, patterns, config);
  }
  for (auto function : module.getOps<func::FuncOp>())
    if (failed(
            rewriteFunctionOutsideDeferredBodies(function, patterns, config)))
      return failure();
  return success();
}

FailureOr<Value> onnx_mlir::formDeferredFoldableExpression(
    Operation *op, RewriterBase &rewriter) {
  if (!canFormDeferredFoldableExpression(op) || op->getNumResults() != 1)
    return failure();
  FailureOr<SmallVector<Value>> results =
      DeferredFoldableExpressionBuilder::build(op, rewriter);
  if (failed(results))
    return failure();
  rewriter.setInsertionPointAfter(results->front().getDefiningOp());
  return results->front();
}

void onnx_mlir::populateFormDeferredFoldableExpressionPatterns(
    RewritePatternSet &patterns, PatternBenefit benefit,
    bool requireDeferredSource,
    std::optional<FrozenRewritePatternSet> bodyPatterns) {
  patterns.insert<FormDeferredFoldableExpression>(
      patterns.getContext(), benefit, requireDeferredSource, bodyPatterns);
  patterns.insert<FlattenDeferredFoldableCapture>(patterns.getContext(),
      PatternBenefit(benefit.getBenefit() + 1), bodyPatterns);
  ONNXDeferredFoldableOp::getCanonicalizationPatterns(
      patterns, patterns.getContext());
}
