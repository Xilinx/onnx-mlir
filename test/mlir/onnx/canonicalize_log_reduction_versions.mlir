// RUN: onnx-mlir-opt --shape-inference --canonicalize %s | FileCheck %s --check-prefixes=CHECK,CANON
// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefixes=CHECK,DECOMPOSE

func.func @reducelogsum_v18_dynamic(
    %input: tensor<2x3xf32>,
    %axes: tensor<?xi64>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumV18"(%input, %axes) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    noop_with_empty_axes = 0 : si64
  } : (tensor<2x3xf32>, tensor<?xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsum_v18_dynamic(
// CANON: "onnx.ReduceLogSum"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsum_v18_noop(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %result = "onnx.ReduceLogSumV18"(%input, %none) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    noop_with_empty_axes = 1 : si64
  } : (tensor<2x3xf32>, none) -> tensor<2x3xf32>
  return %result : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @reducelogsum_v18_noop(
// CANON: "onnx.ReduceLogSum"
// CANON-SAME: noop_with_empty_axes = 1 : si64
// CANON-SAME: -> tensor<2x3xf32>

func.func @reducelogsum_v13_axes(%input: tensor<2x3xf32>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    axes = [-1]
  } : (tensor<2x3xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsum_v13_axes(
// CANON: onnx.Constant {{.*}}dense<{{(-1|1)}}> : tensor<1xi64>
// CANON: "onnx.ReduceLogSum"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsum_v13_absent(%input: tensor<2x3xf32>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy"
  } : (tensor<2x3xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsum_v13_absent(
// CANON: "onnx.ReduceLogSum"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsum_v13_empty(%input: tensor<2x3xf32>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    axes = []
  } : (tensor<2x3xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsum_v13_empty(
// CANON: onnx.Constant {{.*}}dense<> : tensor<0xi64>
// CANON: "onnx.ReduceLogSum"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsum_integer_v18(%input: tensor<2x3xi32>) -> tensor<*xi32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %result = "onnx.ReduceLogSumV18"(%input, %none) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    noop_with_empty_axes = 0 : si64
  } : (tensor<2x3xi32>, none) -> tensor<*xi32>
  return %result : tensor<*xi32>
}

// CHECK-LABEL: func.func @reducelogsum_integer_v18(
// CANON: "onnx.ReduceLogSumV18"

func.func @reducelogsum_integer_v13(%input: tensor<2x3xi32>) -> tensor<*xi32> {
  %result = "onnx.ReduceLogSumV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    axes = [-1]
  } : (tensor<2x3xi32>) -> tensor<*xi32>
  return %result : tensor<*xi32>
}

// CHECK-LABEL: func.func @reducelogsum_integer_v13(
// CANON: "onnx.ReduceLogSumV18"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsumexp_v18_dynamic(
    %input: tensor<2x3xf32>,
    %axes: tensor<?xi64>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumExpV18"(%input, %axes) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    noop_with_empty_axes = 0 : si64
  } : (tensor<2x3xf32>, tensor<?xi64>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsumexp_v18_dynamic(
// CANON: "onnx.ReduceLogSumExp"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsumexp_v18_noop(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %result = "onnx.ReduceLogSumExpV18"(%input, %none) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    noop_with_empty_axes = 1 : si64
  } : (tensor<2x3xf32>, none) -> tensor<2x3xf32>
  return %result : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @reducelogsumexp_v18_noop(
// CANON: "onnx.ReduceLogSumExp"
// CANON-SAME: noop_with_empty_axes = 1 : si64
// CANON-SAME: -> tensor<2x3xf32>

func.func @reducelogsumexp_v13_axes(%input: tensor<2x3xf32>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumExpV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    axes = [-1]
  } : (tensor<2x3xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsumexp_v13_axes(
// CANON: onnx.Constant {{.*}}dense<{{(-1|1)}}> : tensor<1xi64>
// CANON: "onnx.ReduceLogSumExp"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsumexp_v13_absent(%input: tensor<2x3xf32>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumExpV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy"
  } : (tensor<2x3xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsumexp_v13_absent(
// CANON: "onnx.ReduceLogSumExp"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsumexp_v13_empty(%input: tensor<2x3xf32>) -> tensor<*xf32> {
  %result = "onnx.ReduceLogSumExpV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    axes = []
  } : (tensor<2x3xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// CHECK-LABEL: func.func @reducelogsumexp_v13_empty(
// CANON: onnx.Constant {{.*}}dense<> : tensor<0xi64>
// CANON: "onnx.ReduceLogSumExp"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsumexp_integer_v18(%input: tensor<2x3xi32>) -> tensor<*xi32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %result = "onnx.ReduceLogSumExpV18"(%input, %none) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    noop_with_empty_axes = 0 : si64
  } : (tensor<2x3xi32>, none) -> tensor<*xi32>
  return %result : tensor<*xi32>
}

// CHECK-LABEL: func.func @reducelogsumexp_integer_v18(
// CANON: "onnx.ReduceLogSumExpV18"

func.func @reducelogsumexp_integer_v13(%input: tensor<2x3xi32>) -> tensor<*xi32> {
  %result = "onnx.ReduceLogSumExpV13"(%input) {
    keepdims = 1 : si64,
    onnx_node_name = "legacy",
    axes = [-1]
  } : (tensor<2x3xi32>) -> tensor<*xi32>
  return %result : tensor<*xi32>
}

// CHECK-LABEL: func.func @reducelogsumexp_integer_v13(
// CANON: "onnx.ReduceLogSumExpV18"
// CANON-SAME: noop_with_empty_axes = 0 : si64
// CANON-SAME: onnx_node_name = "legacy"

func.func @reducelogsum_quantized(
    %input: tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>,
    %axes: tensor<1xi64>) -> tensor<2x1x!quant.uniform<i8:f32, 0.5:3>> {
  %result = "onnx.ReduceLogSumV18"(%input, %axes) {
    keepdims = 1 : si64,
    noop_with_empty_axes = 0 : si64
  } : (tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>,
         tensor<1xi64>) ->
      tensor<2x1x!quant.uniform<i8:f32, 0.5:3>>
  return %result : tensor<2x1x!quant.uniform<i8:f32, 0.5:3>>
}

// CHECK-LABEL: func.func @reducelogsum_quantized(
// CANON: "onnx.ReduceLogSum"
// CANON-SAME: !quant.uniform<i8:f32, 5.000000e-01:3>

func.func @reducelogsumexp_quantized(
    %input: tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>,
    %axes: tensor<1xi64>) -> tensor<2x1x!quant.uniform<i8:f32, 0.5:3>> {
  %result = "onnx.ReduceLogSumExpV18"(%input, %axes) {
    keepdims = 1 : si64,
    noop_with_empty_axes = 0 : si64
  } : (tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>,
         tensor<1xi64>) ->
      tensor<2x1x!quant.uniform<i8:f32, 0.5:3>>
  return %result : tensor<2x1x!quant.uniform<i8:f32, 0.5:3>>
}

// CHECK-LABEL: func.func @reducelogsumexp_quantized(
// CANON: "onnx.ReduceLogSumExp"
// CANON-SAME: !quant.uniform<i8:f32, 5.000000e-01:3>

func.func @legacy_float(%input: tensor<2x3xf32>) -> tensor<2x1xf32> {
  %result = "onnx.ReduceLogSumV13"(%input) {
    axes = [1],
    keepdims = 1 : si64
  } : (tensor<2x3xf32>) -> tensor<2x1xf32>
  return %result : tensor<2x1xf32>
}

// CHECK-LABEL: func.func @legacy_float(
// DECOMPOSE: "onnx.ReduceSum"
// DECOMPOSE: "onnx.Log"
// DECOMPOSE-NOT: "onnx.ReduceLogSumV

func.func @legacy_integer(%input: tensor<2x3xi32>) -> tensor<2x1xi32> {
  %result = "onnx.ReduceLogSumV13"(%input) {
    axes = [1],
    keepdims = 1 : si64
  } : (tensor<2x3xi32>) -> tensor<2x1xi32>
  return %result : tensor<2x1xi32>
}

// CHECK-LABEL: func.func @legacy_integer(
// DECOMPOSE: "onnx.ReduceLogSumV18"
// DECOMPOSE-NOT: "onnx.ReduceLogSum"
