// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=true --recompose-onnx %s --split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=false --recompose-onnx %s --split-input-file | FileCheck %s

// Recompose the direct stabilized Softmax form.
func.func @stable(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @stable(
// CHECK: [[OUT:%.+]] = "onnx.Softmax"(%arg0) {axis = 1 : si64}
// CHECK-NEXT: return [[OUT]]

// -----

// Reject a shared exponential.
func.func @shared_exp(%x: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out, %exp : tensor<2x4xf32>, tensor<2x4xf32>
}

// CHECK-LABEL: func.func @shared_exp(
// CHECK: [[EXP:%.+]] = "onnx.Exp"
// CHECK: [[SUM:%.+]] = "onnx.ReduceSum"([[EXP]],
// CHECK: [[OUT:%.+]] = "onnx.Div"([[EXP]], [[SUM]])
// CHECK-NEXT: return [[OUT]], [[EXP]]

// -----

// Reject stabilization along a different axis.
func.func @different_axes(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %sum_axis = onnx.Constant dense<0> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %sum_axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<1x4xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @different_axes(
// CHECK: [[SUB:%.+]] = "onnx.Sub"(%arg0,
// CHECK: [[EXP:%.+]] = "onnx.Exp"([[SUB]])
// CHECK: [[SUM:%.+]] = "onnx.ReduceSum"([[EXP]],
// CHECK: [[OUT:%.+]] = "onnx.Div"([[EXP]], [[SUM]])
// CHECK-NEXT: return [[OUT]]

// -----

// Reject a numerator that is not the reduced exponential.
func.func @different_numerator(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%x, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @different_numerator(
// CHECK: "onnx.Div"
// CHECK-NEXT: return

// -----

// Reject a denominator reduction that removes its axis.
func.func @sum_without_keepdims(%x: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<1x4xf32>, tensor<1xi64>) -> tensor<1x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<1x4xf32>, tensor<1x1xf32>) -> tensor<1x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<1x4xf32>) -> tensor<1x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 0 : si64, noop_with_empty_axes = 0 : si64} : (tensor<1x4xf32>, tensor<1xi64>) -> tensor<1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<1x4xf32>, tensor<1xf32>) -> tensor<1x4xf32>
  return %out : tensor<1x4xf32>
}

// CHECK-LABEL: func.func @sum_without_keepdims(
// CHECK: "onnx.Div"
// CHECK-NEXT: return

// -----

// Recompose direct exponentials with a canonical axis.
func.func @direct(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %exp = "onnx.Exp"(%x) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @direct(
// CHECK: [[OUT:%.+]] = "onnx.Softmax"(%arg0) {axis = 1 : si64}
// CHECK-NEXT: return [[OUT]]

// -----

// Recompose the direct stabilized Softmax form.
func.func @stable_nonlast_f16(%x: tensor<2x4xf16>) -> tensor<2x4xf16> {
  %axis = onnx.Constant dense<0> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf16>, tensor<1xi64>) -> tensor<1x4xf16>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf16>, tensor<1x4xf16>) -> tensor<2x4xf16>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf16>) -> tensor<2x4xf16>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf16>, tensor<1xi64>) -> tensor<1x4xf16>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf16>, tensor<1x4xf16>) -> tensor<2x4xf16>
  return %out : tensor<2x4xf16>
}

// CHECK-LABEL: func.func @stable_nonlast_f16(
// CHECK: [[OUT:%.+]] = "onnx.Softmax"(%arg0) {axis = 0 : si64}
// CHECK-NEXT: return [[OUT]]

// -----

// Runtime reduction axes cannot be represented by a Softmax axis attribute.
func.func @dynamic_axes(%x: tensor<2x4xf32>, %axes: tensor<1xi64>) -> tensor<2x4xf32> {
  %exp = "onnx.Exp"(%x) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axes) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<?x?xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<?x?xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @dynamic_axes(
// CHECK: "onnx.Div"
// CHECK-NEXT: return

// -----

// Multiple reduction axes cannot be represented by one Softmax axis.
func.func @multiple_axes(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %axes = onnx.Constant dense<[0, 1]> : tensor<2xi64>
  %exp = "onnx.Exp"(%x) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axes) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<2xi64>) -> tensor<1x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<1x1xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @multiple_axes(
// CHECK: "onnx.Div"
// CHECK-NEXT: return

// -----

// Reject shared normalization statistics.
func.func @shared_statistics(%x: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x1xf32>, tensor<2x1xf32>) {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out, %sum, %max : tensor<2x4xf32>, tensor<2x1xf32>, tensor<2x1xf32>
}

// CHECK-LABEL: func.func @shared_statistics(
// CHECK: [[MAX:%.+]] = "onnx.ReduceMax"(%arg0,
// CHECK: [[EXP:%.+]] = "onnx.Exp"
// CHECK: [[SUM:%.+]] = "onnx.ReduceSum"([[EXP]],
// CHECK: [[OUT:%.+]] = "onnx.Div"([[EXP]], [[SUM]])
// CHECK-NEXT: return [[OUT]], [[SUM]], [[MAX]]

// -----

// Leave negative axes for the existing axis canonicalization.
func.func @negative_axis(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %axis = onnx.Constant dense<-1> : tensor<1xi64>
  %exp = "onnx.Exp"(%x) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @negative_axis(
// CHECK: "onnx.Div"
// CHECK-NEXT: return

// -----

func.func @shared_sum(%x: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x1xf32>) {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out, %sum : tensor<2x4xf32>, tensor<2x1xf32>
}

// CHECK-LABEL: func.func @shared_sum(
// CHECK: [[MAX:%.+]] = "onnx.ReduceMax"(%arg0,
// CHECK: [[SUB:%.+]] = "onnx.Sub"(%arg0, [[MAX]])
// CHECK: [[EXP:%.+]] = "onnx.Exp"([[SUB]])
// CHECK: [[SUM:%.+]] = "onnx.ReduceSum"([[EXP]],
// CHECK: [[OUT:%.+]] = "onnx.Div"([[EXP]], [[SUM]])
// CHECK-NEXT: return [[OUT]], [[SUM]]

// -----

func.func @shared_max(%x: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x1xf32>) {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out, %max : tensor<2x4xf32>, tensor<2x1xf32>
}

// CHECK-LABEL: func.func @shared_max(
// CHECK: [[MAX:%.+]] = "onnx.ReduceMax"(%arg0,
// CHECK: [[SUB:%.+]] = "onnx.Sub"(%arg0, [[MAX]])
// CHECK: [[EXP:%.+]] = "onnx.Exp"([[SUB]])
// CHECK: [[SUM:%.+]] = "onnx.ReduceSum"([[EXP]],
// CHECK: [[OUT:%.+]] = "onnx.Div"([[EXP]], [[SUM]])
// CHECK-NEXT: return [[OUT]], [[MAX]]

// -----

func.func @shared_sub(%x: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %axis = onnx.Constant dense<1> : tensor<1xi64>
  %max = "onnx.ReduceMax"(%x, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %sub = "onnx.Sub"(%x, %max) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %exp = "onnx.Exp"(%sub) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.ReduceSum"(%exp, %axis) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%exp, %sum) : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %out, %sub : tensor<2x4xf32>, tensor<2x4xf32>
}

// CHECK-LABEL: func.func @shared_sub(
// CHECK: [[MAX:%.+]] = "onnx.ReduceMax"(%arg0,
// CHECK: [[SUB:%.+]] = "onnx.Sub"(%arg0, [[MAX]])
// CHECK: [[EXP:%.+]] = "onnx.Exp"([[SUB]])
// CHECK: [[SUM:%.+]] = "onnx.ReduceSum"([[EXP]],
// CHECK: [[OUT:%.+]] = "onnx.Div"([[EXP]], [[SUM]])
// CHECK-NEXT: return [[OUT]], [[SUB]]
