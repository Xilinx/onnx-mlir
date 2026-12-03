<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved. -->

# Tensor names in ONNX-MLIR

ONNX tensor names identify graph inputs, initializers, and node outputs.
ONNX-MLIR can record those names in MLIR so that a reader can relate an SSA
value to a tensor in the original model. The `onnx_node_name` attribute and
[locations](LocationInfo.md) identify operations.

## Import and representation

The `--addResultNamesAttr` option records node output and initializer names
in `ResultNames`. The compiler also enables this option with
`--enable-xmc-passes`. The imported entry function records graph input and
output names in `onnx.name` attributes on its signature.

`ResultNames` is indexed by MLIR result number. Each entry holds a single
tensor name, optionally followed by transforms in application order. For
example, `ResultNames = ["left", "right"]` names the two results of an
operation. An empty string is an unnamed result entry. Import uses empty
strings for omitted outputs, including trailing results with no ONNX name.

A plain name describes the current value directly. A transform history
describes how to obtain the current value from the named tensor. For
example, `["x", ["Transpose", [2, 3], [1, 0], [3, 2]]]` describes the
transpose of the original tensor `x`. The three fields after
`"Transpose"` are the input shape, permutation, and output shape.

The transform tag determines the fields that follow it.

| Tag | Fields in order |
| --- | --- |
| `Reshape` | Input shape, output shape |
| `Transpose` | Input shape, permutation, output shape |
| `Pad` | Input shape, starts, ends, axes, constant value or `unit`, output shape |
| `Slice` | Input shape, starts, ends, axes, output shape |
| `Tile` | Input shape, repeat counts, output shape |
| `Quantize`, `Dequantize` | Shape, scalar scale attribute, scalar zero-point attribute |

## Preserving names during rewrites

The `TensorNameInference` op interface supplies the transform for an
operation. ONNX-MLIR attaches external models of this interface to Reshape,
Transpose, Pad, Slice, and Tile through a dialect registry extension.
Other dialects can attach implementations to their own ops. Inference
depends on the shapes and parameters each implementation supports.
The record reader recognizes both quantization tags in the table. The
Quantize writer currently emits the unrecognized tag `"Unknown"`, so a
Quantize record does not round-trip.

A rewrite can set result names on the operations it creates. Passes can
also use the `ResultNamesUpdater` listener. For example,
`--canonicalize-with-rn` uses it to transfer names on replacement and to
infer histories for unnamed operands of the replacement and values that
feed them. The updater keeps the existing name of a replacement value
with multiple users.

When a rewrite replaces a named result with an already named value,
today's single-history format can keep only one name. Some rewrites
append `["MultiUseConflict"]` to the producer's history, for example
`ResultNames = [["x", ["MultiUseConflict"]]]`. This tells the listener
to keep the producer's existing name even if the producer temporarily
has only one user. If both names describe the same value, a format
that supports aliases could keep both. See
[Equivalent results and fusion](#equivalent-results-and-fusion).

Inference carries the marker along with the source history. For example,
inferring the name of a Transpose result from a marked input appends the
Transpose record after `["MultiUseConflict"]`. Backward inference does the
same with an inverse transform. The marker carries no tensor transform,
but the listener still treats it as a reason to preserve the inferred
name if that value is later used as a replacement.

### Moving a Transpose through Relu

Run `onnx-mlir-opt --onnx-transpose-optimization` on this function.

```mlir
func.func @move_transpose(%x: tensor<2x3x4xf32>) -> tensor<3x4x2xf32> {
  %t = "onnx.Transpose"(%x) {perm = [1, 2, 0]}
    : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %y = "onnx.Relu"(%t) {ResultNames = ["y"]}
    : (tensor<3x4x2xf32>) -> tensor<3x4x2xf32>
  return %y : tensor<3x4x2xf32>
}
```

The rewrite creates a Relu in the input layout, then replaces the old
Relu result with the new Transpose result. In the replacement callback,
`ResultNamesUpdater` transfers `"y"` to the new Transpose and infers a
history for its unnamed input. The Relu result receives the inverse
permutation `[2, 0, 1]`, which describes how to obtain it from `y`.

```mlir
%0 = "onnx.Relu"(%arg0) {ResultNames = [["y", ["Transpose", [3, 4, 2], [2, 0, 1], [2, 3, 4]]]]}
  : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
%1 = "onnx.Transpose"(%0) {ResultNames = ["y"], perm = [1, 2, 0]}
  : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
return %1 : tensor<3x4x2xf32>
```

### Protecting a producer's name across rewrites

Consider two Reshapes where the inner result is also returned. Fusing the
Reshapes creates a second user of `%p` and leaves the inner Reshape in
place. The fusion marks `%p` before creating the new user.

```text
Before:
  %p = Relu(%x)                  // ResultNames = ["producer"]
  %inner = Reshape(%p, shape1)
  %out = Reshape(%inner, shape2)
  return %out, %inner

After:
  %p = Relu(%x)                  // ResultNames = [["producer", ["MultiUseConflict"]]]
  %inner = Reshape(%p, shape1)
  %out = Reshape(%p, shape2)
  return %out, %inner
```

Split decomposition creates a similar situation. A single
`Split(%p, [4, 2, 2])` becomes three Slices that all read `%p`, with
ranges `[0, 4)`, `[4, 6)`, and `[6, 8)`. Decomposition marks the
named producer so its name is protected if later rewrites reduce the
number of Slice users.

The marker matters when a later rewrite replaces a named op with the
producer's value. In this example, only a shape-preserving Reshape
remains. Canonicalization removes it and returns `%p` directly.

```text
%p = Relu(%x)                   // shape [2, 3]
%out = Reshape(%p, [2, 3])       // ResultNames = ["reshaped"]
return %out
```

If `%p` has only `ResultNames = ["producer"]`, the listener copies
`"reshaped"` onto `%p` because the Reshape is its only user. With
`ResultNames = [["producer", ["MultiUseConflict"]]]`, the listener
keeps `"producer"` through the same fold.

These mechanisms are used by selected passes. When changing a rewrite,
check the output names independently of the operations it produces. For
example, a lowering that replaces a named ONNX result with a newly created
value needs to carry the result's history if the new value still describes
that tensor. A temporary value introduced solely by the lowering may have
no original tensor name.

### Preserving names in dialect conversion

A conversion pattern can identify the new value that represents its
original result before calling `ConversionPatternRewriter::replaceOp`.
For example, a MatMul lowering can build a matrix product in an
implementation-specific layout and finish with a Transpose. Copy the
original `ResultNames` to the Transpose result when it restores the original
value and type. If another conversion replaces that result, it must carry
the history to its own corresponding endpoint.

Set the attribute through the conversion rewriter so the update participates
in rollback. A pattern may copy the history directly to a fresh endpoint
whose type and logical value match. Replacements that reuse a named value or
change its type or coordinate mapping need a rule for reconciling names or
recording the transform.

`ConversionConfig::listener` receives delayed notifications. The
conversion API does not guarantee the IR state visible to the callback.
`ResultNamesUpdater` relies on reading operands, uses, and attributes
during greedy replacement, so conversion patterns should transfer the
history while they have the original result and its replacement.

## Recovering missing names after rewrites

Run `onnx-mlir-opt --onnx-infer-tensornames` to try to fill gaps left by
a pass that does not maintain all `ResultNames` histories. This standalone
pass walks operation results and uses the same inference as the rewrite
listener. It needs a surviving name connected to the unnamed value by
supported transforms.

| State | IR encoding | Possible outcome of inference |
| --- | --- | --- |
| Unnamed | No `ResultNames` attribute, no entry for this result, or an empty string (`""`). | Inference records a name and history if it finds a supported path. Otherwise the result remains unnamed. |
| Named | A plain name such as `"x"` or a history such as `["x", transform, ...]`. | Inference retains the entry and can use it to infer names for neighboring values. |

An explicit empty string preserves the position of a later named result.
For example, `ResultNames = ["", "y"]` names result #1 and leaves result #0
unnamed.

The next two examples show how inference names an unnamed value from
either its defining operation or one of its consumers. Both searches use
`TensorNameInference` to relate operand zero to result zero. Inference tries
the consumer first, usually the value's only use. If it finds no name
that way, it tries the defining operation.

### Infer a name from the defining operation

Run the standalone pass on this function.

```mlir
func.func @forward(%a: tensor<2x3xf32> {onnx.name = "x"}) -> tensor<3x2xf32> {
  %v = "onnx.Transpose"(%a) {perm = [1, 0]}
    : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %v : tensor<3x2xf32>
}
```

The unnamed `%v` is the transpose of the named input `x`. The pass adds
`ResultNames = [["x", ["Transpose", [2, 3], [1, 0], [3, 2]]]]` to the
transpose. This is forward inference because the record applies the same
permutation as the operation.

### Infer a name from a consumer

Suppose a rewrite moves a transpose from before a Relu to after it
and transfers the original output name `y` to the replacement result.
The rewrite introduces a new Relu result `%tmp`. A listener that sees
the replacement can infer the history of `%tmp` at that point. If the
rewrite leaves it unnamed, run the standalone pass on the rewritten
function below.

```mlir
func.func @backward(%x: tensor<2x3x4xf32>) -> tensor<3x4x2xf32> {
  %tmp = "onnx.Relu"(%x) : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
  %v = "onnx.Transpose"(%tmp) {perm = [1, 2, 0], ResultNames = ["y"]}
    : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  return %v : tensor<3x4x2xf32>
}
```

The unnamed `%tmp` feeds the transpose whose result is named `y`. The pass
adds `ResultNames = [["y", ["Transpose", [3, 4, 2], [2, 0, 1], [2, 3, 4]]]]`
to Relu. The recorded permutation `[2, 0, 1]` undoes `[1, 2, 0]`, so the
record describes how to obtain `%tmp` from `y`. A name on the function
argument would still leave Relu between that name and `%tmp`. Relu does
not implement `TensorNameInference`. The transpose keeps its existing name.

## Current limitations and possible directions

### Missing names and validation

A missing entry and an empty string both leave the reason for a missing
name unspecified. The transform arrays are read by position, with limited
validation of malformed entries and of their relationship to the current
value's type.

A future format could distinguish a missing entry that inference may fill
from a case where a rewrite explicitly records uncertainty. It could also
validate the shape and type across transform boundaries. Changes to
serialized entries need examples of how current and updated readers handle
them.

### More than one correspondence

Operand zero and result zero are sufficient for the registered ONNX
transform models. A future interface extension could specify the operand
and result it describes when a concrete operation needs it. For example,
a static `Split` along axis 0 can map `tensor<8xf32>` to results of sizes 2
and 6. Their correspondences to operand zero are slices `[0, 2)` and
`[2, 8)`. ONNX-MLIR can already decompose such a split into two Slice
operations. Giving Split a per-result interface would allow inference to
describe those mappings before decomposition.

### Establishing a value correspondence

Which correspondences can an op interface describe, and which must a
rewrite supply? A replacement notification identifies the old and new
SSA results. For a rewrite that changes layout, the history also needs
the mapping between their coordinates.

For example, a MatMul lowering can produce an intermediate in a
different axis order, then transpose it back to the original order.

```text
Before
  %out = MatMul(%a, %b)          // ResultNames = ["product"]

After
  %tmp = LoweredMatMul(%a, %b)   // axes in implementation order
  %out = Transpose(%tmp, perm)   // ResultNames = ["product"]
```

The replacement identifies the final result that receives `"product"`.
The Transpose interface can relate the intermediate to that result using
the inverse permutation. If a fused op performs the same permutation
internally, its interface or the rewrite must describe the mapping
explicitly. Equal shapes alone cannot identify the axis order.

### What backward inference can recover

How should an interface distinguish a complete inverse, a partial
correspondence, and an unsupported inverse?

```text
%t = Transpose(%x, [1, 0])      // ResultNames = ["transposed"]
%s = Slice(%x, axis=0, [2, 4)) // ResultNames = ["sliced"]
```

If `%x` is unnamed, the inverse transpose reconstructs it completely from
`"transposed"`. The slice only establishes where `"sliced"` fits in
`%x`. Its elements say nothing about the rest of `%x`. A lossy cast can
discard information even when the input and output have the same shape.
Backward inference needs to know which of these relationships can
support a complete history.

### Equivalent results and fusion

The single-history representation can lose names when equivalent results are
coalesced. For example, two identical operations can have different names
in the original model:

```mlir
func.func @duplicate(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %a = "onnx.Relu"(%x) {ResultNames = ["left"]}
    : (tensor<2xf32>) -> tensor<2xf32>
  %b = "onnx.Relu"(%x) {ResultNames = ["right"]}
    : (tensor<2xf32>) -> tensor<2xf32>
  return %a, %b : tensor<2xf32>, tensor<2xf32>
}
```

`--onnx-cse` ignores `ResultNames` when comparing the operations. It
redirects the duplicate's uses to the surviving result and erases the
duplicate. The resulting function body is

```mlir
%0 = "onnx.Relu"(%arg0) {ResultNames = ["left"]}
  : (tensor<2xf32>) -> tensor<2xf32>
return %0, %0 : tensor<2xf32>, tensor<2xf32>
```

Both returns now use the same SSA value. The surviving op keeps its
original history, `"left"`. The duplicate's history, `"right"`, is
erased with the op, even if it carries a `MultiUseConflict` marker.
An alias-aware representation could keep both histories because CSE
has established that they describe the same SSA value.

Fusion needs a different decision. In this example

```text
%sum = Add(%x, %bias)  // output "sum"
%out = Relu(%sum)    // output "activated"
```

a fused Add–Relu result describes `"activated"`. A candidate rule is to
keep the closest original name that describes each surviving fusion output.
When the external output has no name, any name considered for it still needs
a correspondence to that value. Names of internal results such as `"sum"`
belong to those values if the values still exist. The CSE example is a reason to support multiple histories. The
fusion example is a reason to review their use at each rewrite site.

### Introducing aliases without breaking readers

How should consumers of a single history read an entry with several
equivalent histories? In the CSE example, the surviving value could
carry both `"left"` and `"right"`. A consumer that emits one name would
need a published selection rule. One possible rule is to keep the
surviving op's original history first and order the remaining histories
deterministically. The format must also specify how older readers
encountering an alias entry can handle it.

The no-op Reshape example gives a migration case for
`MultiUseConflict`. If the rewrite establishes that `"producer"` and
`"reshaped"` describe the same value, an alias-aware writer could retain
both. Whether the marker can be retired also depends on how existing
readers and rewrites preserve the producer's name.

### Aliases from constant folding

Constant propagation can already transfer the replaced result's name. For
example, folding an Add of two constants can give the replacement
constant the Add result's name.

Consider `Where(false, lhs, rhs)` with constant operands and `rhs` already
in the output shape. If the fold creates a new constant, the replacement
notification connects it to the Where result. The fold would also need to
identify `rhs` as the selected operand to carry that name forward. Keeping
both names on the new value requires alias support. If `rhs` is a scalar
broadcast across the output, its bare name does not describe the whole
result.

### Normalizing view histories

Equivalent views can be recorded as different histories. For example,
`Transpose(Transpose(x, [1, 0]), [1, 0])` describes the same tensor as
`x`. If rewrites repeatedly move a view and then undo it, appending both
steps each time can keep changing `ResultNames` after the computation has
returned to the same form. A shared history update could compose adjacent
views and remove identities when their coordinate mappings justify it.
Equal endpoint shapes alone do not establish an identity.

### Element-type conversions

Generic casts have no transform kind in the current history format. A
future cast record would need to specify the source and destination types
and any conversion attributes that affect the result. For example,
`f32 → bf16 → f32` can change values even though the first and last types
match. A record of that sequence can help a reader relate the values.
Removing the conversions from a history requires a separate proof.
