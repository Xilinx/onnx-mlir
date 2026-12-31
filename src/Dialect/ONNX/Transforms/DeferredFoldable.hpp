/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#ifndef ONNX_MLIR_DEFERRED_FOLDABLE_H
#define ONNX_MLIR_DEFERRED_FOLDABLE_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "llvm/ADT/SetVector.h"

#include <optional>

namespace mlir::func {
class FuncOp;
}

namespace mlir {
class GreedyRewriteConfig;
}

namespace onnx_mlir {

/// Move a per-tensor ONNX dequantization after a data movement operation.
/// Operand zero and the single result must carry the same element values.
/// Outside a deferred body, require a constant or deferred integer input.
mlir::LogicalResult sinkPerTensorDequantizationAfterDataMovement(
    mlir::Operation *op, mlir::RewriterBase &rewriter);

// Apply the per-tensor DQ movement rules inside existing deferred expressions
// before a pass uses their yielded producers for matching.
mlir::LogicalResult normalizeDequantizationInDeferredBodies(
    mlir::Operation *root, mlir::RewriterBase::Listener *listener);

// Add a low-benefit fallback that forms deferred expressions bottom-up and
// flattens captured expression bodies. Ordinary optimization patterns run
// first. Set requireDeferredSource=false to also retain compiler-owned constant
// expressions. Run these patterns with applyPatternsOutsideDeferredFoldable
// to keep expression bodies opaque. Formation moves per-tensor DQ after
// eligible ONNX data movement. Optional body patterns handle additional ops
// before a caller can inspect the yielded producer.
void populateFormDeferredFoldableExpressionPatterns(
    mlir::RewritePatternSet &patterns,
    std::optional<mlir::FrozenRewritePatternSet> bodyPatterns = std::nullopt);

// Allow callers to override the fallback benefit or form expressions from
// compiler-owned constants.
void populateFormDeferredFoldableExpressionPatterns(
    mlir::RewritePatternSet &patterns, mlir::PatternBenefit benefit,
    bool requireDeferredSource = true,
    std::optional<mlir::FrozenRewritePatternSet> bodyPatterns = std::nullopt);

// Form or extend a deferred expression for one newly created operation. On
// success, the insertion point is immediately after the replacement producer.
// Failure means that the operation is not eligible. Body construction notifies
// the rewriter; greedy callers must exclude bodies using outer-only seeds and
// ExistingOps strictness, as applyPatternsOutsideDeferredFoldable does.
mlir::FailureOr<mlir::Value> formDeferredFoldableExpression(
    mlir::Operation *op, mlir::RewriterBase &rewriter);

/// Collect operations changed by a rewrite that uses its own driver.
/// Call formExpressions after the rewrite has committed. The scope and any
/// listener receiving rewrite notifications must outlive the worklist.
class DeferredFormationWorklist
    : public mlir::RewriterBase::ForwardingListener {
public:
  explicit DeferredFormationWorklist(
      mlir::Region &scope, mlir::RewriterBase::Listener *listener = nullptr)
      : ForwardingListener(listener), scope(scope),
        downstreamListener(listener) {}
  void notifyOperationInserted(
      mlir::Operation *op, mlir::OpBuilder::InsertPoint previous) override;
  void notifyOperationModified(mlir::Operation *op) override;
  void notifyOperationErased(mlir::Operation *op) override;

  /// Queue users of the deferred results of an existing operation.
  void collectDeferredUsers(mlir::Operation *producer);

  /// Return whether any operations are queued for deferred formation.
  bool empty() const { return operations.empty(); }

  /// Form deferred expressions from the surviving operations in this worklist.
  mlir::LogicalResult formExpressions(
      std::optional<mlir::FrozenRewritePatternSet> bodyPatterns = std::nullopt,
      bool *changed = nullptr);

private:
  void recordFormationCandidate(mlir::Operation *op);

  mlir::Region &scope;
  mlir::RewriterBase::Listener *downstreamListener;
  llvm::SetVector<mlir::Operation *> operations;
};

/// Rewrite a function or each direct function of a module to a fixed point.
/// Patterns and folding can visit DeferredFoldable operations but never enter
/// their bodies, including those created during rewriting. Preserve ResultNames
/// before forwarding notifications to any listener in `config`.
mlir::LogicalResult applyPatternsOutsideDeferredFoldable(mlir::Operation *root,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config);

/// Run formation as part of the main pattern set, preserving ResultNames.
/// Formation matches computations that already have a deferred operand.
mlir::LogicalResult applyPatternsAndFormDeferredExpressions(
    mlir::Operation *root, mlir::RewritePatternSet &&patterns,
    mlir::GreedyRewriteConfig config);

/// Form deferred expressions in a separate worklist after the main worklist
/// drains. These steps preserve ResultNames. Formation does not count toward
/// the main worklist's rewrite limit. The main patterns can then match users
/// of the newly formed expressions. Return false if the rewrite limit is
/// reached with no pending formation. Return failure if formation stops early
/// or the rewrite scope is invalid.
mlir::FailureOr<bool> applyPatternsThenFormDeferredExpressions(
    mlir::func::FuncOp root, const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config);

// Deprecated compatibility overload for callers that supply their own
// ResultNames listener. Use the config overload with only supplemental
// listeners.
mlir::LogicalResult applyPatternsOutsideDeferredFoldable(
    mlir::func::FuncOp function, mlir::RewritePatternSet &&patterns,
    mlir::RewriterBase::Listener *listener, bool enableFolding);

} // namespace onnx_mlir
#endif
