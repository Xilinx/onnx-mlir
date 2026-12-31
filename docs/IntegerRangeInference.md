<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved. -->

# Integer range inference for ONNX operations

ONNX-MLIR provides external models of MLIR's `InferIntRangeInterface` for
selected ONNX operations. These models describe bounds on integer results
from operand ranges, operation attributes, and tensor shapes. They can be
used by MLIR's forward integer range analysis or queried directly.

The models are centralized in
[IntRangeInterface.cpp](../src/Dialect/ONNX/IntRangeInterface.cpp).
They use the existing MLIR interface and leave generated ONNX operator
declarations unchanged.

## Registration

Include the registration header and register the extension with the
registry used by the analysis context:

```cpp
#include "src/Dialect/ONNX/IntRangeInterface.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "mlir/IR/MLIRContext.h"

mlir::DialectRegistry registry;
registry.insert<mlir::ONNXDialect>();
onnx_mlir::registerONNXIntRangeInterfaceExternalModels(registry);
mlir::MLIRContext context(registry);
```

The extension attaches the models when the ONNX dialect is loaded.
`registerDialects` in ONNX-MLIR's compiler registers it alongside the
TensorName models. Other clients must register it for their own contexts;
linking the library alone does not attach the interfaces.

## Range representation and inference

Each range describes all integer elements of one tensor. Its bounds use
the tensor's integer element width, with both signed and unsigned
interpretations tracked by MLIR's `ConstantIntRanges`. The rules use
unsigned semantics for explicitly unsigned integer types and boolean
values, and signed semantics for other ONNX integer types where the
operation distinguishes them.

The models implement both `inferResultRanges` and
`inferResultRangesFromOptional`. The optional form allows a model to use
only the operand ranges its rule needs. For example, Reshape forwards the
data range without requiring a range for the shape operand. TopK derives
integer index bounds from a static axis size even when its data tensor is
floating point.

An uninitialized relevant operand range delays the corresponding result.
A rule whose semantic prerequisites cannot be established returns a full
range for the result type. Non-integer results receive the maximum (width-0)
range for their type so dataflow analyses initialize every result lattice.
Inference records facts without rewriting the operation or selecting a new
dtype.

## Supported rules

| Operations | Inference |
| --- | --- |
| Constant | Integer bounds from dense or disposable elements, with splats read once. Scalar and list integer attributes are also handled. Unmaterialized `InitializerSource` operations are not read and retain full ranges until materialized; `DeferredFoldable` operations do not attach `InferIntRangeInterface` directly and are handled through `ForwardIntRangeAnalysis` when `skipOpsWithRegions` is false. |
| Identity, Reshape, Transpose, Squeeze, Unsqueeze, Flatten, Slice, Expand, Tile, Gather, GatherElements, GatherND, Split | Forward the data operand's range to each integer result. |
| Add, Sub, Mul | Use MLIR's arithmetic helpers, which account for the actual integer width. Sub also recognizes `x - (x / c) * c` for nonnegative `x` and a positive constant `c`. |
| Div | Signed truncating or unsigned division, according to the integer type. |
| Mod | Signed floor remainder, signed truncating remainder, or unsigned remainder, according to the type and `fmod` attribute. Floor remainder needs a divisor range with a known sign. |
| Min, Max | Combine operand bounds using the appropriate signed or unsigned comparison. |
| Concat, Where | Union the ranges of data operands; Where's condition does not contribute a numeric range. |
| ScatterElements | Union data and updates for `none`, `min`, and `max` reductions. Accumulating `add` and `mul` reductions retain a full range. |
| Equal, Less, LessOrEqual, Greater, GreaterOrEqual | Boolean bounds, independent of operand range availability. |
| Abs, Sign | Bound integer absolute values or signs. Abs retains a full range when signed `INT_MIN` is possible. |
| Cast | Integer extension, truncation, and boolean conversion. Conversions from floating point retain a full integer range. |
| Clip | Apply bounds from present minimum and maximum operands. |
| Pad | Forward input bounds for nonconstant modes; include the fill range, or zero for an absent fill, in constant mode. |
| TopK | Forward integer data bounds to values; bound indices by the static axis size. |
| ArgMax, ArgMin | Bound indices by the static axis size. |
| ReduceMin, ReduceMax | Forward data bounds when reduced dimensions are provably nonempty. |
| ReduceSum | Scale data bounds by the number of reduced elements. Reduced dimensions must be static; unreduced dimensions may be dynamic. An empty reduction yields zero, and possible dtype overflow retains a full range. |

These are forward transfer rules. Selection operations such as Slice and
Gather can preserve forward bounds while discarding the information
needed for backward inference.

Only the latest-opset unversioned ONNX operations are registered. Older
versioned operations (such as `ClipV6`/`V11`/`V12`, `PadV2`/`V11`/`V13`/`V18`,
`ReduceMaxV13`/`V18`, `ReduceMinV13`/`V18`, `ReduceSumV11`, `SplitV11`/`V13`,
`SqueezeV11`, and `UnsqueezeV11`) are not registered and retain full ranges
unless upgraded to the latest opset beforehand.

## Example

For TopK over a `tensor<2x7xf32>` along axis `-1`, the integer indices are
in `[0, 6]`, regardless of the floating-point values. Adding an integer
constant `1` gives bounds `[1, 7]`. This inference can proceed through
MLIR's `dataflow::IntegerRangeAnalysis` once its required
`dataflow::DeadCodeAnalysis` is loaded in the same solver.

The unit test `TestIntRangeInterface` exercises registration, direct
queries, optional operands, tensor constants, arithmetic overflow,
multi-result operations, reductions, and propagation through the MLIR
dataflow solver.

## Forward dataflow driver (`ForwardIntRangeAnalysis`)

[ForwardIntRangeAnalysis](../src/Dialect/ONNX/ForwardIntRangeAnalysis.hpp)
wraps MLIR's `SparseForwardDataFlowAnalysis` on plain
`ForwardIntRangeLattice` (`Lattice<IntegerValueRange>`) states at each value's
element bitwidth. Use `runForwardIntRangeAnalysis(root, options)` to run a
local `DataFlowSolver` (with `DeadCodeAnalysis` loaded automatically) and
`lookupForwardIntRange(solver, value)` to read inferred ranges.

Compared with upstream `mlir::dataflow::IntegerRangeAnalysis`:

- Plain `Lattice<IntegerValueRange>` avoids `IntegerValueRangeLattice::onUpdate`
  synthesizing `SplatElementsAttr` constants, which asserts static shapes and
  crashes on singleton bounds of dynamically shaped ONNX tensors.
- `options.lazyConstants` (enabled by default) skips `onnx.Constant` operations
  during traversal and evaluates them lazily on operand demand through
  `inferConstantIntRange`, optionally sharing a caller-owned
  `ConstantIntRangeCache` across passes and direct queries.
- `options.entryRanges` seeds element-width initial bounds on entry states
  (such as function block arguments), and `options.refinedRanges` intersects
  externally proven bounds (for example, from `BackwardIntRangeAnalysis`) with
  forward bounds while preserving forward bounds on contradictory intersections.
- `options.scopeOp`, `options.scopeBlock`, `options.skipOpsWithRegions`,
  `options.excludedOps`, and `options.excludeOp` bound which operations are
  analyzed and assign entry states to excluded or out-of-scope operations. When
  `options.skipOpsWithRegions` is true (default), region-bearing operations
  (including `RegionBranchOpInterface` operations such as
  `onnx.DeferredFoldable`) are treated as conservative boundaries without
  traversing their regions. When `options.skipOpsWithRegions` is false,
  `onnx.DeferredFoldable` bodies are analyzed (including under `scopeOp` or
  `scopeBlock` covering the enclosing `onnx.DeferredFoldable`), lazily
  initializing captured or yielded `onnx.Constant` values and intersecting
  `options.refinedRanges` on yielded results while keeping unmaterialized
  `onnx.InitializerSource` captures at full range.
- `options.enableQuotientRemainderRefinement` (enabled by default) recognizes
  non-local `x - (x / c) * c` and `x - c * (x / c)` patterns for nonnegative
  `x` and positive singleton `c`, including distinct SSA values (such as
  per-use `onnx.Cast` constants or seeded singleton arguments).

The unit test `TestForwardIntRangeAnalysis` exercises dynamic-shape singleton
bounds, invalid seed handling, lazy/eager constant caching, scoping and
exclusions, `skipOpsWithRegions` and `onnx.DeferredFoldable` handling,
bidirectional refinement with `BackwardIntRangeAnalysis`, and non-local
quotient-remainder refinement.

For propagating consumer integer bounds upstream to operands, see
[Backward integer range inference](BackwardIntegerRangeInference.md).
