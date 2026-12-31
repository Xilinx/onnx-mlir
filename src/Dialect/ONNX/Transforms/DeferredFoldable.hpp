/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#ifndef ONNX_MLIR_DEFERRED_FOLDABLE_H
#define ONNX_MLIR_DEFERRED_FOLDABLE_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <optional>

namespace mlir::func {
class FuncOp;
}

namespace onnx_mlir {

// Add a low-benefit fallback that forms deferred expressions bottom-up and
// flattens captured expression bodies. Ordinary optimization patterns run
// first. Set requireDeferredSource=false to also retain compiler-owned constant
// expressions. Run these patterns with applyPatternsOutsideDeferredFoldable
// to keep expression bodies opaque. Optional body patterns run on newly added
// operations before a caller can inspect the yielded producer.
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

/// Rewrite a function or each direct function of a module to a fixed point.
/// Patterns and folding can visit DeferredFoldable operations but never enter
/// their bodies, including those created during rewriting. Preserve ResultNames
/// before forwarding notifications to any listener in `config`.
mlir::LogicalResult applyPatternsOutsideDeferredFoldable(mlir::Operation *root,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config);

// Deprecated compatibility overload for callers that supply their own
// ResultNames listener. Use the config overload with only supplemental
// listeners.
mlir::LogicalResult applyPatternsOutsideDeferredFoldable(
    mlir::func::FuncOp function, mlir::RewritePatternSet &&patterns,
    mlir::RewriterBase::Listener *listener, bool enableFolding);

} // namespace onnx_mlir
#endif
