<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved. -->

# Backward integer range inference for ONNX operations

The [backward integer range interface](../src/Interface/InferBackwardIntRangeInterface.td)
uses known result ranges and any available operand ranges to refine operands.
A tensor range describes all integer elements of a single SSA value.

## Registration

The compiler registers both forward and backward models. Other clients
register the models on the context's dialect registry:

```cpp
#include "src/Dialect/ONNX/BackwardIntRangeInterface.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "mlir/IR/MLIRContext.h"

mlir::DialectRegistry registry;
registry.insert<mlir::ONNXDialect>();
onnx_mlir::registerONNXBackwardIntRangeInterfaceExternalModels(registry);
mlir::MLIRContext context(registry);
```

Use `registerONNXAllIntRangeInterfaceExternalModels` to register both directions.

## Interface contract

`inferOperandRanges` takes `BackwardIntRange` entries in result and operand
order. Each entry is `Unknown`, a concrete `ConstantIntRanges` (`Range`), or
`Empty` (no valid element value). A callback reports a candidate
`ConstantIntRanges` for an operand, or `std::nullopt` for `Empty`. The empty
set is valid for a zero-element tensor; it proves infeasibility only for an
operand known to be non-empty. When a result is `Empty`, rules propagate
`std::nullopt` to operands whose elements are all covered by the result(s)
(for `Split`, `Empty` slices are omitted from the union, yielding `std::nullopt`
only when all results are `Empty`). If a rule cannot refine an operand, it does
not call the callback for that operand.

## Supported rules

- **Shape and data movement:** `Identity`, `Reshape`, `Transpose`, `Squeeze`,
  `Unsqueeze`, `Flatten`, `Expand`, `Tile`, `Concat`, `Pad`, and `Split`.
- **Elementwise:** `Add`, `Sub`, `Mul`, `Div`, `Mod`, `Neg`, `Abs`, `Min`,
  `Max`, `Cast`, and `Clip`. `Mul` accounts for fixed-width wraparound. `Div`
  truncates toward zero. `Mod` supports floor modulo and truncating remainder.

Rules that depend on broadcasting or data movement refine an operand only
when the results cover all of its elements. For example, `Split` needs a range
for every result, and `Pad` skips negative padding that can crop the input.
See [the models](../src/Dialect/ONNX/BackwardIntRangeInterface.cpp) for each
rule's prerequisites. Selection and reduction operations have no backward
models. Only latest-opset unversioned ONNX operations are registered.

The unit test `TestBackwardIntRangeInterface` exercises registration, exact
range intersection, and each supported operator family.

## Refinement driver (`BackwardIntRangeAnalysis`)

[BackwardIntRangeAnalysis](../src/Dialect/ONNX/BackwardIntRangeAnalysis.hpp)
refines SSA values within a single straight-line `mlir::Block`. Call
`seed(value, range)` to provide a known bound, `solve()` to propagate
refinements, and `getRange(value)` to query the result.

- Each value holds a `mlir::BackwardIntRange` (`Unknown`, normalized non-empty
  `Range`, or `Empty`). Exact signed/unsigned bit-pattern intersection tightens
  ranges monotonically and transitions disjoint inputs to `Empty` rather than
  an inverted interval. Trivial full-width ranges are ignored.
- Incompatible facts mark the affected value's element-value set `Empty` and
  propagate `Empty` backward through element-covering operations without
  halting unrelated refinements. Because an empty element-value set holds
  vacuously for a zero-element tensor, `isInfeasible(value)` and
  `hasInfeasibleValues()` report infeasibility only for values guaranteed to be
  non-empty (statically positive element count or scalar integer).
- Tightening a value re-enqueues its defining operation and any same-block
  users that already have a non-`Unknown` result state, enabling cross-operand
  inference (for example, refining one operand of `Add` once the other operand
  becomes known). Operations outside the target block or bearing nested regions
  are treated as conservative boundaries and are never enqueued. `solve()`
  drains the worklist and returns `true` iff a fixed point was reached without
  hitting `options.maxRefinementsPerValue` (also queryable via
  `reachedFixedPoint()`).
- `seedFromLookup` imports forward ranges for block arguments, operation
  results, and live-in operands used in the block from MLIR's `DataFlowSolver`
  (`ForwardIntRangeAnalysis` or `IntegerRangeAnalysis`) so forward and
  backward facts combine naturally.

The unit test `TestBackwardIntRangeAnalysis` exercises block propagation,
cross-operand scheduling, `Empty` propagation and infeasibility handling,
convergence capping, and the import of forward-inferred ranges.
