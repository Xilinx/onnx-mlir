// Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace onnx_mlir {

/// Remove the ONNX node name and ResultNames from a rebuilt or cloned
/// operation so it can receive its own name metadata.
void clearONNXNameAttrs(mlir::Operation *op);

class ResultNamesUpdater : public mlir::RewriterBase::Listener {
public:
  void notifyOperationReplaced(
      mlir::Operation *op, mlir::Operation *replacement) override;
  void notifyOperationReplaced(
      mlir::Operation *op, mlir::ValueRange replacement) override;
};

/// Update ResultNames before forwarding replacement notifications.
class NamePreservingListener : public mlir::RewriterBase::ForwardingListener {
public:
  using ForwardingListener::ForwardingListener;

  void notifyOperationReplaced(
      mlir::Operation *op, mlir::Operation *replacement) override;
  void notifyOperationReplaced(
      mlir::Operation *op, mlir::ValueRange replacements) override;

private:
  ResultNamesUpdater updater;
};

/// Like mlir::applyPatternsGreedily for an operation, propagating ResultNames
/// before forwarding rewrite notifications to the caller's listener.
mlir::LogicalResult applyPatternsGreedilyWithResultNames(mlir::Operation *op,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config = {}, bool *changed = nullptr);

/// Like mlir::applyPatternsGreedily for a region, preserving its rewrite scope.
mlir::LogicalResult applyPatternsGreedilyWithResultNames(mlir::Region &region,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config = {}, bool *changed = nullptr);

/// Like mlir::applyOpPatternsGreedily, preserving selection and allErased.
mlir::LogicalResult applyOpPatternsGreedilyWithResultNames(
    llvm::ArrayRef<mlir::Operation *> ops,
    const mlir::FrozenRewritePatternSet &patterns,
    mlir::GreedyRewriteConfig config = {}, bool *changed = nullptr,
    bool *allErased = nullptr);

} // namespace onnx_mlir
