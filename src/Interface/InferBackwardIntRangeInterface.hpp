/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef ONNX_MLIR_INFER_BACKWARD_INT_RANGE_INTERFACE_H
#define ONNX_MLIR_INFER_BACKWARD_INT_RANGE_INTERFACE_H

#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cassert>
#include <optional>

namespace mlir {

/// Three-state integer range value used by backward integer range inference.
///
/// Unlike `IntegerValueRange` (which models a forward union lattice with no
/// empty element), `BackwardIntRange` distinguishes:
/// - `Unknown`: no bound established yet;
/// - `Range`: a concrete `ConstantIntRanges` element bound;
/// - `Empty`: empty set of valid element values (vacuously satisfiable by a
///   zero-element tensor; proves infeasibility only for non-empty values).
class BackwardIntRange {
public:
  enum class Kind { Unknown, Range, Empty };

  BackwardIntRange() = default;
  BackwardIntRange(const ConstantIntRanges &range)
      : kind(Kind::Range), range(range) {}

  static BackwardIntRange unknown() { return BackwardIntRange(); }

  static BackwardIntRange fromRange(const ConstantIntRanges &range) {
    return BackwardIntRange(range);
  }

  static BackwardIntRange empty() {
    BackwardIntRange state;
    state.kind = Kind::Empty;
    return state;
  }

  Kind getKind() const { return kind; }
  bool isUnknown() const { return kind == Kind::Unknown; }
  bool hasRange() const { return kind == Kind::Range; }
  bool isEmpty() const { return kind == Kind::Empty; }

  const ConstantIntRanges &getRange() const {
    assert(hasRange() && "BackwardIntRange does not hold a concrete range");
    return *range;
  }

  bool operator==(const BackwardIntRange &other) const {
    if (kind != other.kind)
      return false;
    if (kind == Kind::Range)
      return *range == *other.range;
    return true;
  }

  bool operator!=(const BackwardIntRange &other) const {
    return !(*this == other);
  }

private:
  Kind kind = Kind::Unknown;
  std::optional<ConstantIntRanges> range;
};

/// Callback for reporting a backward-inferred candidate bound for an integer
/// operand. Passing `std::nullopt` signals an empty set of valid element values
/// for that operand (vacuously satisfiable by a zero-element tensor; infeasible
/// only when the operand is known to be non-empty).
using RefineIntRangeFn = llvm::function_ref<void(
    unsigned operandIndex, std::optional<ConstantIntRanges> candidate)>;

} // namespace mlir

#include "src/Interface/InferBackwardIntRangeInterface.hpp.inc"

#endif // ONNX_MLIR_INFER_BACKWARD_INT_RANGE_INTERFACE_H
