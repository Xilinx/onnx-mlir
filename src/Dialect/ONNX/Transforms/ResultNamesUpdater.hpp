// Copyright (C) 2022 - 2025 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <mlir/IR/Action.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace onnx_mlir {

/// Let installed metadata readers snapshot a live source before native name
/// inference or merging runs. A replacement's stored result entries are
/// published without inferring its definition. The flag controls source
/// inference only; Legacy callers can leave it disabled.
struct SnapshotTensorNamesAction
    : public mlir::tracing::ActionImpl<SnapshotTensorNamesAction> {
  using Base = mlir::tracing::ActionImpl<SnapshotTensorNamesAction>;
  SnapshotTensorNamesAction(llvm::ArrayRef<mlir::IRUnit> units,
      mlir::Value source, mlir::Value replacement = {}, bool inferSource = true)
      : Base(units), source(source), replacement(replacement),
        inferSource(inferSource) {}
  static constexpr llvm::StringLiteral tag = "snapshot-tensor-names";
  mlir::Value getSource() const { return source; }
  mlir::Value getReplacement() const { return replacement; }
  bool shouldInferSource() const { return inferSource; }

private:
  mlir::Value source;
  mlir::Value replacement;
  bool inferSource;
};

/// Return the selected occurrence of a nonempty bool-splat Where only for
/// the same fully static ranked branch/result type. No tensor scan or
/// broadcast identity is inferred.
mlir::OpOperand *getSelectedConstantWhereOperand(mlir::Value source);

/// FromContext uses Legacy unless alternative discovery is enabled.
/// Legacy keeps singleton transfer (including representation-type changes)
/// and shared/protected endpoint guards. It preserves existing alternatives
/// but does not discover the first set.
/// PreserveAlternatives unions valid histories of proved equivalent endpoints.
enum class TensorNameMergeMode { FromContext, Legacy, PreserveAlternatives };

/// Enable alternative discovery in this context. Call before running passes;
/// the setting is immutable, idempotent and lives until context destruction.
void enableTensorNameAlternatives(mlir::MLIRContext &context);

/// Resolve FromContext without loading a dialect. Unconfigured contexts retain
/// Legacy behavior; an explicit mode always takes precedence over the setting.
TensorNameMergeMode resolveTensorNameMergeMode(
    mlir::MLIRContext &context, TensorNameMergeMode mode);

class ResultNamesUpdater : public mlir::RewriterBase::Listener {
  TensorNameMergeMode mergeMode;

public:
  explicit ResultNamesUpdater(
      TensorNameMergeMode mergeMode = TensorNameMergeMode::FromContext)
      : mergeMode(mergeMode) {}
  void notifyOperationReplaced(
      mlir::Operation *op, mlir::Operation *replacement) override;
  /// Map corresponding source results independently, retaining unrelated
  /// replacement-result slots. Null replacements are skipped (the rewriter
  /// contract permits dropping only an unused result); arity mismatch is
  /// ignored.
  void notifyOperationReplaced(
      mlir::Operation *op, mlir::ValueRange replacement) override;
  void updateForReplacement(mlir::Operation *op, mlir::ValueRange replacements);
};

/// Run a stock canonicalizer synchronously with a name-preserving listener.
/// The callback keeps the caller's module scope, canonicalizer options and
/// disabled pattern labels. The listener is valid only during the callback.
mlir::LogicalResult runCanonicalizerWithResultNames(mlir::Operation *scope,
    llvm::function_ref<mlir::LogicalResult(const mlir::GreedyRewriteConfig &)>
        run);

/// Like mlir::applyPatternsGreedily for an operation, propagating ResultNames
/// before forwarding rewrite notifications to the caller's listener.
/// Alternative discovery requires context or explicit-mode opt-in. Existing
/// entries retain all their records.
mlir::LogicalResult applyPatternsGreedilyWithResultNames(mlir::Operation *op,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config = {}, bool *changed = nullptr,
    TensorNameMergeMode mergeMode = TensorNameMergeMode::FromContext);

/// Like mlir::applyPatternsGreedily for a region, preserving its rewrite scope.
mlir::LogicalResult applyPatternsGreedilyWithResultNames(mlir::Region &region,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config = {}, bool *changed = nullptr,
    TensorNameMergeMode mergeMode = TensorNameMergeMode::FromContext);

/// Like mlir::applyOpPatternsGreedily, preserving selection and allErased.
mlir::LogicalResult applyOpPatternsGreedilyWithResultNames(
    llvm::ArrayRef<mlir::Operation *> ops,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config = {}, bool *changed = nullptr,
    bool *allErased = nullptr,
    TensorNameMergeMode mergeMode = TensorNameMergeMode::FromContext);

} // namespace onnx_mlir
