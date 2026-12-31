<!--- SPDX-License-Identifier: Apache-2.0 -->
<!--- Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its affiliates -->

# Constant Propagation for ONNX operations

This document describes `--constprop-onnx` pass which is used to do
constant propagation for operations in the ONNX dialect.

[source
code](https://github.com/onnx/onnx-mlir/blob/main/src/Transform/ONNX/ConstProp.td).

## Deferred constant expressions

When deferred-expression formation is enabled, constant propagation captures
pure computations whose operands are constants or deferred constants. At least
one operand must be deferred. The captured computation must fold once deferred
operands, such as `InitializerSource`, are materialized.

### Normalizing deferred expressions

A pass that creates an eligible deferred computation captures it before
returning. Ordinary rewrites and folds treat existing deferred bodies as opaque.
Formation may inline or extend a body. The materializer evaluates the body
after its captures are available as constants.

When forming or extending a body, move eligible data movement before a
per-tensor `DequantizeLinear`. For example, with a scalar scale and zero point:

```text
Before:
  %weight = DeferredFoldable(%stored, %scale, %zero) {
  ^entry(%data, %s, %zp):
    %expressed = DequantizeLinear(%data, %s, %zp)
    %transposed = Transpose(%expressed, perm = [1, 0])
    Yield %transposed
  }

After:
  %weight = DeferredFoldable(%stored, %scale, %zero) {
  ^entry(%data, %s, %zp):
    %transposed = Transpose(%data, perm = [1, 0])
    %expressed = DequantizeLinear(%transposed, %s, %zp)
    Yield %expressed
  }
```

Transpose permutes the stored elements. The same scale and zero point apply to
every element, so the permutation preserves the expressed values. The consumer
can identify the dequantization by inspecting the returned value's immediate
producer. This also lets transformations reason about the stored element type
and its layout without loading the weights.

The same ordering can apply to Reshape and Slice. The data movement must
accept the stored element type
and the rewrite preserves the scale and zero point associated with every
element. Per-axis or blocked quantization can require reshaping, permuting or
slicing the parameters too. When the rewrite cannot establish equivalence,
keep the data movement on the expressed value.

Formation applies this rule independently of the ConstProp `enable-qdq`
option. The standalone formation pass follows the same policy when it creates
or extends a body.

### Querying deferred values

Choose the predicate according to what the caller needs:

| Question | Predicate |
| --- | --- |
| Can formation capture this operand or inline its deferred body? | `isConstantOrDeferredValue` checks the direct producer for `ConstantLike` or a deferred constant result. |
| Will this operand be available as a constant? | `isConstantFoldable` also recognizes explicit dequantization when all operands are available. |
| Can canonicalization move or combine this operand as a constant? | `isConstantFoldableExceptDequant` preserves the eager treatment of an explicit DQ. It excludes a deferred result when its yielded value is produced by dequantization. |
| Can a ConstProp algebraic pattern use this operand as a constant? | `IsDenseOrDeferredConstant` (`isCommutationConstant` in C++) applies the same deferred-result rule and accepts dense or disposable literals. |
| Can the fold read tensor elements now? | `IsFromDenseConstLike` requires a dense or disposable value. |

For example, a deferred body yielding `DequantizeLinear` can participate in a
larger deferred expression. For Concat grouping, its result must match the
explicit DQ: `Concat(x, DQ(w), c)` stays flat for a runtime input `x` and
literal `c`. If the same body also yields an arithmetic result, that result
remains eligible for grouping.

Pure quantization has no dequantization exception. With QuantizeLinear folding
disabled (the default for `--constprop-onnx`), an explicit `Q(constant)` can
remain on the left of a commutative operation. A deferred result yielding Q
is eligible to move to the right.

## Example
Given the following code:
```mlir
func @foo() -> tensor<1xf32> {
  %0 = "onnx.Constant"() {value = dense<[1.0]> : tensor<1xf32>} : () -> tensor<1xf32>
  %1 = "onnx.Constant"() {value = dense<[2.0]> : tensor<1xf32>} : () -> tensor<1xf32>
  %2 = "onnx.Add"(%0, %1) : (tensor<1xf32> , tensor<1xf32>) -> tensor<1xf32>
  %3 = "onnx.Constant"() {value = dense<[3.0]> : tensor<1xf32>} : () -> tensor<1xf32>
  %4 = "onnx.Add"(%2, %3) : (tensor<1xf32> , tensor<1xf32>) -> tensor<1xf32>
  "std.return"(%4) : (tensor<1xf32>) -> ()
}
```

If we call `onnx-mlir-op --constprop-onnx`, we will get:
```mlir
func @foo() -> tensor<1xf32> {
  %0 = "onnx.Constant"() {value = dense<[6.0]> : tensor<1xf32>} : () -> tensor<1xf32>
  "std.return"(%0) : (tensor<1xf32>) -> ()
}
```

## Remark

ONNXConstantOp uses MLIR DenseElementsAttr to store constant values. It is
important to note that, once a DenseElementsAttr is created, it is alive and
consumes memory until the end of compilation. In [Example](#example), all the
three DenseElementsAttrs in the three ONNXConstantOps exist until the end of
compilation. Especially, two intermediate DenseElementsAttrs in the two
ONNXConstantOps produced by folding the two ONNXAddOps also exist. For a
real world model, the number of intermediate DenseElementsAttrs will increase
quickly, which leads to a large memory footprint during compilation.

To avoid creating too many DenseElementsAttrs for intermediate ONNXConstantOps
during `--constprop-onnx`, we designed a mechanism that dynamically allocates and
deallocates buffers for intermediate ONNXConstantOps and only creates
DenseElementsAttr after constant propagation and other ONNX dialect passes,
just before lowering to Krnl (or any other target dialect).

This is accomplished with a custom attribute DisposableElementsAttr which
acts as a substitute for DenseElementsAttr for the common case of
non-complex scalar element types: bool and integer and floating point types.
DisposableElementsAttr implements the same ElementsAttr interface as
DenseElementsAttr and in most cases they are functionally identical and
the surrounding code doesn't need to distinguish. It just needs to use the
OnnxElementsAttrBuilder class and ElementsAttrHelper functions to
construct and access ElementsAttr instances to reap the the memory footprint
and performance benefits.

The deallocation of DisposableElementsAttr buffers happens between compiler
passes in DisposableGarbageCollector, which is run by the PassManager
between "module" passes (which are guaranteed to "stop the world" with no
other passes executing in parallel) as an "instrumentation".

DisposableElementsAttr offers other memory and speed benefits which are
outlined in the comments in the class source file and are
explained in the presentation from November 2022, linked from the
[meeting wiki page](https://github.com/onnx/onnx-mlir/wiki/Informal-meeting-agenda-and-notes#nov-29th).

### Floating-point precision across folds

A `DisposableElementsAttr` can retain a floating-point result in double
precision (`WideNum`) even when the tensor element type is `f32`. A subsequent
fold can use that extra precision. By default, `--scrub-disposable` converts
the remaining disposable attributes to `DenseElementsAttr`, rounding their
values to the declared element type, and closes the pool. While the pool is
closed, each new fold that uses the pool produces a dense result immediately.

For example, consider folding `(16777216 + 1) - 16777216` with `f32` tensors.
If the sum stays in double precision, the subtraction yields `1`. If the sum
is stored as a dense `f32` first, it rounds to `16777216` and the subtraction
yields `0`. Reopening the pool affects only new folds. It cannot recover
precision lost when an earlier result was rounded.

## Write rules for constant propagation

We use MLIR declarative rewriting rules (DRR) to write patterns for constant
propagation. The DRR definition used for defining patterns is shown below:
```
class Pattern<
   dag sourcePattern,
   list<dag> resultPatterns,
   list<dag> additionalConstraints = [],
   list<dag> supplementalPatterns = [],
   dag benefitsAdded = (addBenefit 0)
>;
```

More information about DRR can be found [here](https://mlir.llvm.org/docs/DeclarativeRewrites/).

Now, we go through a simple example that adds constant propagation for ONNXAddOp.

### Step 1: Write DRR patterns <a id="step1"></a>

We first add a pattern to
[ConstProp.td](https://github.com/onnx/onnx-mlir/blob/main/src/Transform/ONNX/ConstProp.td).

```mlir
// Constant Propagation for Add
def AddConstProp : Pat<
    // source pattern: From add(lhs, rhs).
    (ONNXAddOp:$addOp $lhs, $rhs),
    // result pattern: To c = lhs + rhs
    (CreateAddOfTwoConst $addOp, $lhs, $rhs),
    // Additional constraints: if both lhs and rhs are dense constants.
    [(IsFromDenseConstLike:$lhs), (IsFromDenseConstLike:$rhs)]>;
```

The above pattern will replace an ONNXAddOp whose inputs are constants
by a new constant by adding the inputs at compile time. To check if an
input is a constant, we use `IsFromDenseConstLike` which accepts any
op with the `ConstantLike` trait whose `fold()` returns a dense
`ElementsAttr` (`DenseElementsAttr` or onnx-mlir's `DisposableElementsAttr`).
Sparse constants are excluded since they cannot be propagated.

**Mixed-dialect constant inputs**: `--constprop-onnx` accepts constant
inputs from any dialect as long as the producer has the `ConstantLike`
MLIR op trait and folds to a dense `ElementsAttr`. This includes, for
example, `tosa.const` and `arith.constant` in addition to `onnx.Constant`.
The output of every rewrite is always `onnx.Constant`, regardless of the
input producer dialect.

In the result pattern, to produce a ONNXConstantOp, we will add `lhs`
and `rhs` at compile time, and emit an ONNXConstantOp. To minimize the
memory footprint, this ONNXConstantOp has a DisposableElementsAttr instead of a conventional DenseElementsAttr.

Function `CreateAddOfTwoConst` will do the addition at compile time and return
an ONNXConstantOp.

```
def CreateAddOfTwoConst :
   NativeCodeCall<"ConstPropElementwiseBinary<mlir::ONNXAddOp>($_builder, $0, $1, $2)">;
```

### Step 2: Prepare array buffers for inputs and result <a id="step2"></a>

Function `CreateAddOfTwoConst` in the pattern calls
`ConstPropElementwiseBinary` in [ConstProp.cpp](https://github.com/onnx/onnx-mlir/blob/main/src/Transform/ONNX/ConstProp.cpp) whose content is as follows.

```c++
template <typename ElementwiseBinaryOp>
Value ConstPropElementwiseBinary(PatternRewriter &rewriter,
    Value replacingValue, Value lhsValue, Value rhsValue) {
  ConstPropCounters::count("ElementwiseBinary", {lhsValue, rhsValue});
  Type replacingType = mlir::cast<ShapedType>(replacingValue.getType());

  // Get lhs and rhs ElementsAttr from the values' defining constant ops.
  ElementsAttr lhs = getConstValueElements(lhsValue);
  ElementsAttr rhs = getConstValueElements(rhsValue);

  Type operandsElemType = lhs.getElementType();
  assert(operandsElemType == rhs.getElementType() &&
         "all element-wise binary ops have matching operands element types");
  OnnxElementsAttrBuilder elementsBuilder(rewriter.getContext());
  ElementsAttr resultElements = elementsBuilder.combine(lhs, rhs, replacingType,
      combinerOfElementwiseBinaryOp<ElementwiseBinaryOp>(operandsElemType));

  // Construct and return a new ONNXConstantOp with the resultElements attribute.
  return createReplacingConstantOp(rewriter, replacingValue, resultElements)
      .getResult();
}
```
where `OnnxElementsAttrBuilder.combine(...)` broadcasts the lhs and rhs elements,
as needed, and constructs a new (Disposable) ElementsAttr whose elements are the
result of element-wise application of the binary function
`combinerOfElementwiseBinaryOp<ElementwiseBinaryOp>(operandsElemType)`
which maps the ElementwiseBinaryOp ONNX op to a c++ operator.

### TODO: Describe how to add OnnxElementsAttrBuilder builder methods for new ops

For more information about constant propagation, please see [ConstProp.td](https://github.com/onnx/onnx-mlir/blob/main/src/Transform/ONNX/ConstProp.td)
and
[ConstProp.cpp](https://github.com/onnx/onnx-mlir/blob/main/src/Transform/ONNX/ConstProp.cpp).
