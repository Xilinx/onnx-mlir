/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#ifndef ONNX_MLIR_CONST_PROP_H
#define ONNX_MLIR_CONST_PROP_H

#include <cstdint>

#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace onnx_mlir {

// Recheck structural operands after greedy rewriting replaces a loop or
// selects an If branch. Source reads can fail independently of the successful
// rewrite.
class ControlFlowRewriteListener : public mlir::RewriterBase::Listener {
public:
  void notifyOperationReplaced(
      mlir::Operation *op, mlir::ValueRange replacements) override;
  mlir::LogicalResult materializeStructuralInitializers(mlir::Region &scope);

private:
  bool rewroteControlFlow = false;
};

void populateReshapeConstantPropagation(
    mlir::RewritePatternSet &patterns, mlir::PatternBenefit benefit = 1);

// Exports the ConstPropONNXToONNXPass patterns.
void getConstPropONNXToONNXPatterns(mlir::RewritePatternSet &patterns,
    bool enableQDQ = false, bool enableQuantConstFold = false,
    int64_t maxLoopUnrollCount = 64, bool enableDequantConstFold = false,
    bool enableDequantConstFoldWeights = false);

} // namespace onnx_mlir
#endif
