/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef ONNX_MLIR_BACKWARD_INT_RANGE_ANALYSIS_H
#define ONNX_MLIR_BACKWARD_INT_RANGE_ANALYSIS_H

#include "src/Interface/InferBackwardIntRangeInterface.hpp"

#include "mlir/IR/Block.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <deque>
#include <optional>

namespace onnx_mlir {

/// Configuration options for `BackwardIntRangeAnalysis`.
struct BackwardIntRangeAnalysisOptions {
  /// Maximum number of strict range tightenings per SSA value before stopping
  /// further re-propagation from that value. Bounds compile time on cyclic
  /// cross-operand constraints while preserving soundness.
  unsigned maxRefinementsPerValue = 32;

  /// When true, lazily populate integer constant operands (via constant value
  /// folding or 0-operand `InferIntRangeInterface` ops) when no explicit fact
  /// has been seeded for them yet.
  bool foldConstants = true;
};

/// Single-block SSA backward integer range refinement driver.
///
/// Callers seed known integer bounds (consumer constraints and optionally
/// forward-inferred facts), then invoke `solve()` to propagate refinements
/// backward through operations implementing `InferBackwardIntRangeInterface`.
///
/// Within a single straight-line block, compatible facts on the same SSA value
/// intersect monotonically. Incompatible intersections transition that value to
/// `Empty` (and propagate `Empty` backward through element-covering operations)
/// without fabricating an ordinary numeric interval; `isInfeasible` reports
/// true only when an `Empty` value is guaranteed non-empty.
class BackwardIntRangeAnalysis {
public:
  explicit BackwardIntRangeAnalysis(
      mlir::Block &block, BackwardIntRangeAnalysisOptions options = {});

  /// Seed a known integer range for `value`, intersecting with any existing
  /// state. Trivial full-width ranges are ignored. Returns true if the recorded
  /// state changed.
  bool seed(mlir::Value value, const mlir::ConstantIntRanges &range);

  /// Import known integer ranges for block arguments, operation results, and
  /// live-in operands used in the target block from an external lookup (for
  /// example, a forward MLIR `DataFlowSolver` that ran `IntegerRangeAnalysis`).
  /// Uninitialized ranges and trivial full-width ranges are skipped.
  void seedFromLookup(
      llvm::function_ref<mlir::IntegerValueRange(mlir::Value)> lookup);

  /// Propagate refinements within the target block until the worklist empties,
  /// either reaching a fixed point or stopping further re-propagation from
  /// values that reach `options.maxRefinementsPerValue`. Returns true iff
  /// propagation reached a fixed point without hitting the refinement cap.
  bool solve();

  /// Return true when the worklist is empty and the refinement cap allowed all
  /// requested propagation.
  bool reachedFixedPoint() const {
    return worklist.empty() && !hitRefinementCap;
  }

  /// Query the refined `BackwardIntRange` state for `value`.
  mlir::BackwardIntRange getState(mlir::Value value) const;

  /// Convenience accessor returning the concrete range when `hasRange()`.
  std::optional<mlir::ConstantIntRanges> getRange(mlir::Value value) const;

  /// Return whether `value` has an `Empty` element-value set and is statically
  /// guaranteed non-empty (so no valid runtime tensor value exists).
  bool isInfeasible(mlir::Value value) const;

  /// Return whether any guaranteed non-empty value tracked by this analysis
  /// became infeasible.
  bool hasInfeasibleValues() const { return infeasibleCount > 0; }

private:
  bool canEnqueue(mlir::Operation *op) const;
  bool hasUnqueuedDependent(mlir::Value value) const;
  void enqueue(mlir::Operation *op);
  void scheduleDependents(mlir::Value value);
  bool hasAnyKnownResult(mlir::Operation *op) const;
  bool ensureConstantSeeded(mlir::Value value);
  bool applyCandidate(mlir::Value value,
      const std::optional<mlir::ConstantIntRanges> &candidate);
  void visitOperation(mlir::Operation *op);

  mlir::Block &block;
  BackwardIntRangeAnalysisOptions options;
  llvm::DenseMap<mlir::Value, mlir::BackwardIntRange> states;
  llvm::DenseMap<mlir::Value, unsigned> refinementCounts;
  std::deque<mlir::Operation *> worklist;
  llvm::DenseSet<mlir::Operation *> inWorklist;
  unsigned infeasibleCount = 0;
  bool hitRefinementCap = false;
};

} // namespace onnx_mlir

#endif // ONNX_MLIR_BACKWARD_INT_RANGE_ANALYSIS_H
