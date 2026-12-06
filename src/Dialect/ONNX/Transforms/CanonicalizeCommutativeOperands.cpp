/*
 * SPDX-License-Identifier: Apache-2.0
 */

// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

#include <algorithm>
#include <cstddef>

#include "llvm/ADT/DenseMap.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include "src/Pass/Passes.hpp"

namespace onnx_mlir {
#define GEN_PASS_DEF_CANONICALIZECOMMUTATIVEOPERANDSPASS
#include "src/Dialect/ONNX/Transforms/Passes.h.inc"
} // namespace onnx_mlir

using namespace mlir;

namespace {

bool isConstant(Value value) {
  Operation *producer = value.getDefiningOp();
  return producer && producer->hasTrait<OpTrait::ConstantLike>();
}

void normalizeBlock(Block &block, IRRewriter &rewriter) {
  llvm::DenseMap<Value, size_t> depths;
  for (Operation &op : block) {
    size_t depth = 0;
    for (Value operand : op.getOperands())
      depth = std::max(depth, depths.lookup(operand));
    for (Value result : op.getResults())
      depths[result] = depth + 1;

    if (!op.hasTrait<OpTrait::IsCommutative>() || op.getNumOperands() != 2)
      continue;
    Value lhs = op.getOperand(0);
    Value rhs = op.getOperand(1);
    bool lhsConstant = isConstant(lhs);
    bool rhsConstant = isConstant(rhs);
    bool swap = lhsConstant != rhsConstant
                    ? lhsConstant
                    : !lhsConstant && depths.lookup(lhs) > depths.lookup(rhs);
    if (swap)
      rewriter.modifyOpInPlace(&op, [&] { op.setOperands({rhs, lhs}); });
  }
}

struct CanonicalizeCommutativeOperandsPass
    : onnx_mlir::impl::CanonicalizeCommutativeOperandsPassBase<
          CanonicalizeCommutativeOperandsPass> {
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    for (Block &block : getOperation().getBody())
      normalizeBlock(block, rewriter);
  }
};

} // namespace
