/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef ONNX_MLIR_FORWARD_INT_RANGE_ANALYSIS_H
#define ONNX_MLIR_FORWARD_INT_RANGE_ANALYSIS_H

#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <functional>
#include <memory>
#include <optional>

namespace onnx_mlir {

/// Plain lattice element for forward ONNX integer range analysis.
///
/// Unlike upstream `mlir::dataflow::IntegerValueRangeLattice`, this lattice
/// does not synthesize `SplatElementsAttr` constants on singleton updates, so
/// singleton bounds on dynamically shaped ONNX tensors remain valid.
using ForwardIntRangeLattice = mlir::dataflow::Lattice<mlir::IntegerValueRange>;

/// Cache mapping zero-operand constant values to their inferred element-width
/// integer range (or `std::nullopt` when no integer range can be inferred).
using ConstantIntRangeCache =
    llvm::DenseMap<mlir::Value, std::optional<mlir::ConstantIntRanges>>;

/// Configuration options for `ForwardIntRangeAnalysis`.
struct ForwardIntRangeAnalysisOptions {
  /// Optional parent operation scope. When non-null, only operations with
  /// `op->getParentOp() == scopeOp` (and, when `skipOpsWithRegions` is false,
  /// operations inside an analyzed `onnx.DeferredFoldable` in that scope) are
  /// analyzed; other operations receive entry states for their results.
  mlir::Operation *scopeOp = nullptr;

  /// Optional block scope. When non-null, only operations with
  /// `op->getBlock() == scopeBlock` (and, when `skipOpsWithRegions` is false,
  /// operations inside an analyzed `onnx.DeferredFoldable` in that block) are
  /// analyzed; other operations receive entry states for their results.
  mlir::Block *scopeBlock = nullptr;

  /// When true, operations with nested regions (including
  /// `RegionBranchOpInterface` operations such as `onnx.DeferredFoldable`) are
  /// treated as conservative boundaries: their regions are not traversed and
  /// their results receive entry states. When false, `onnx.DeferredFoldable`
  /// bodies are analyzed, lazily initializing captured `onnx.Constant`
  /// operands when `lazyConstants` is enabled and propagating `onnx.Yield`
  /// bounds (intersected with `refinedRanges`) to the operation's results.
  bool skipOpsWithRegions = true;

  /// When true, `onnx.Constant` operations are skipped during forward
  /// traversal and lazily evaluated only when consumed by an analyzed
  /// operation, avoiding element scans over unrelated tensor constants.
  bool lazyConstants = true;

  /// When true, recognize non-local `x - (x / c) * c` (and `x - c * (x / c)`)
  /// quotient-remainder patterns for nonnegative `x` and positive singleton
  /// `c`, even when divisor and multiplier are distinct SSA values (such as
  /// per-use casts or seeded singletons).
  bool enableQuotientRemainderRefinement = true;

  /// Optional element-width initial bounds applied in `setToEntryState` (for
  /// example, seeded function entry block arguments). Entries whose bitwidth
  /// does not match the anchor's integer element width or whose interval is
  /// empty/invalid are ignored.
  llvm::DenseMap<mlir::Value, mlir::ConstantIntRanges> entryRanges =
      llvm::DenseMap<mlir::Value, mlir::ConstantIntRanges>();

  /// Optional element-width externally proven refinement bounds (for example,
  /// from `BackwardIntRangeAnalysis`) intersected with forward bounds on entry
  /// states, evaluated constants, and operation results. Contradictory
  /// (empty) intersections preserve the forward bound instead of fabricating
  /// an invalid interval.
  llvm::DenseMap<mlir::Value, mlir::ConstantIntRanges> refinedRanges =
      llvm::DenseMap<mlir::Value, mlir::ConstantIntRanges>();

  /// Operations excluded from inference; their results receive entry states.
  llvm::SmallPtrSet<mlir::Operation *, 4> excludedOps =
      llvm::SmallPtrSet<mlir::Operation *, 4>();

  /// Optional predicate to exclude operations dynamically; returning true
  /// assigns entry states to the operation's results.
  std::function<bool(mlir::Operation *)> excludeOp;

  /// Optional caller-owned cache for constant range evaluation, allowing
  /// repeated forward runs and external queries to share constant scans. When
  /// null, the analysis uses an internal cache.
  ConstantIntRangeCache *constantCache = nullptr;
};

/// Sparse forward dataflow integer range analysis for ONNX operations backed
/// by `InferIntRangeInterface` external models.
///
/// Uses plain `ForwardIntRangeLattice` (`Lattice<IntegerValueRange>`) rather
/// than upstream `mlir::dataflow::IntegerRangeAnalysis` so singleton bounds on
/// dynamically shaped ONNX tensors do not crash in `SplatElementsAttr::get`,
/// `onnx.Constant` ops can be evaluated lazily on demand, and callers can seed
/// entry bounds and intersect externally refined (e.g. backward-inferred)
/// bounds.
class ForwardIntRangeAnalysis
    : public mlir::dataflow::SparseForwardDataFlowAnalysis<
          ForwardIntRangeLattice> {
public:
  explicit ForwardIntRangeAnalysis(mlir::DataFlowSolver &solver,
      ForwardIntRangeAnalysisOptions options = {});

  mlir::LogicalResult initialize(mlir::Operation *top) override;

  mlir::LogicalResult visit(mlir::ProgramPoint *point) override;

  void setToEntryState(ForwardIntRangeLattice *lattice) override;

  mlir::LogicalResult visitOperation(mlir::Operation *op,
      llvm::ArrayRef<const ForwardIntRangeLattice *> operands,
      llvm::ArrayRef<ForwardIntRangeLattice *> results) override;

private:
  bool shouldRecurseIntoRegions(
      mlir::Operation *op, mlir::Operation *top) const;
  mlir::LogicalResult initializeRecursively(
      mlir::Operation *op, mlir::Operation *top);
  bool shouldAnalyzeOp(mlir::Operation *op) const;
  ConstantIntRangeCache &getConstantCache();
  mlir::IntegerValueRange refineWithBounds(
      mlir::Value value, const mlir::IntegerValueRange &forward) const;
  void initializeConstant(mlir::Value value);
  std::optional<mlir::ConstantIntRanges> inferQuotientRemainder(
      mlir::Operation *op, llvm::ArrayRef<mlir::IntegerValueRange> argRanges,
      bool &delayed);

  ForwardIntRangeAnalysisOptions options;
  ConstantIntRangeCache ownedConstantCache;
};

/// Infer (and optionally cache) the element-width integer range of a
/// zero-operand operation implementing `InferIntRangeInterface` (such as
/// `onnx.Constant`). Returns `std::nullopt` for non-integer values or ops
/// without an attached `InferIntRangeInterface`.
std::optional<mlir::ConstantIntRanges> inferConstantIntRange(
    mlir::Value value, ConstantIntRangeCache *cache = nullptr);

/// Create a local (intraprocedural) `DataFlowSolver` loaded with
/// `DeadCodeAnalysis` and `ForwardIntRangeAnalysis`, initialize and run it on
/// `root`, and return the solver on success or `nullptr` on failure.
std::unique_ptr<mlir::DataFlowSolver> runForwardIntRangeAnalysis(
    mlir::Operation *root, ForwardIntRangeAnalysisOptions options = {});

/// Look up the `IntegerValueRange` recorded for `value` in a `DataFlowSolver`
/// that ran `ForwardIntRangeAnalysis`. Returns an uninitialized range if no
/// state exists.
mlir::IntegerValueRange lookupForwardIntRange(
    const mlir::DataFlowSolver &solver, mlir::Value value);

} // namespace onnx_mlir

#endif // ONNX_MLIR_FORWARD_INT_RANGE_ANALYSIS_H
