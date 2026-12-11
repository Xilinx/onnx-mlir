// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt --decompose-onnx=enable-tensorscatter-decompose --shape-inference %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="enable-tensorscatter-decompose" %s | FileCheck %s --check-prefix=FOLD

func.func @tensor_scatter_prefix(%cache: tensor<2x3x5x4xf32>, %update: tensor<2x3x2x4xf32>) -> tensor<2x3x5x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y = "onnx.TensorScatter"(%cache, %update, %none) : (tensor<2x3x5x4xf32>, tensor<2x3x2x4xf32>, none) -> tensor<2x3x5x4xf32>
  onnx.Return %y : tensor<2x3x5x4xf32>
}

// OFF-LABEL:   func.func @tensor_scatter_prefix
// OFF:         "onnx.TensorScatter"
// CHECK-LABEL: func.func @tensor_scatter_prefix
// CHECK:       %[[TAIL:.*]] = "onnx.Slice"(%arg0,
// CHECK-SAME:  -> tensor<2x3x3x4xf32>
// CHECK:       "onnx.Concat"(%arg1, %[[TAIL]]) {axis = 2 : si64}

func.func @tensor_scatter_linear(%cache: tensor<2x3x5x4xf32>, %update: tensor<2x3x2x4xf32>, %starts: tensor<2xi64>) -> tensor<2x3x5x4xf32> {
  %y = "onnx.TensorScatter"(%cache, %update, %starts) : (tensor<2x3x5x4xf32>, tensor<2x3x2x4xf32>, tensor<2xi64>) -> tensor<2x3x5x4xf32>
  onnx.Return %y : tensor<2x3x5x4xf32>
}

// CHECK-LABEL: func.func @tensor_scatter_linear
// CHECK:       %[[STARTS:.*]] = "onnx.Reshape"(%arg2,
// CHECK-SAME:  -> tensor<2x1x1x1xi64>
// CHECK-NOT:   "onnx.Mod"
// CHECK:       %[[INDICES:.*]] = "onnx.Add"(%[[STARTS]],
// CHECK:       %[[EXPANDED:.*]] = "onnx.Expand"(%[[INDICES]],
// CHECK-SAME:  -> tensor<2x3x2x4xi64>
// CHECK:       "onnx.ScatterElements"(%arg0, %[[EXPANDED]], %arg1) {axis = 2 : si64, reduction = "none"}

func.func @tensor_scatter_circular(%cache: tensor<2x5x3xf32>, %update: tensor<2x2x3xf32>, %starts: tensor<2xi64>) -> tensor<2x5x3xf32> {
  %y = "onnx.TensorScatter"(%cache, %update, %starts) {axis = 1 : si64, mode = "circular"} : (tensor<2x5x3xf32>, tensor<2x2x3xf32>, tensor<2xi64>) -> tensor<2x5x3xf32>
  onnx.Return %y : tensor<2x5x3xf32>
}

// CHECK-LABEL: func.func @tensor_scatter_circular
// CHECK:       %[[MOD:.*]] = "onnx.Mod"
// CHECK-SAME:  {fmod = 0 : si64}
// CHECK:       %[[REMAINING:.*]] = "onnx.Sub"({{.*}}, %[[MOD]])
// CHECK:       %[[WRAPS:.*]] = "onnx.GreaterOrEqual"({{.*}}, %[[REMAINING]])
// CHECK:       %[[WRAPPED:.*]] = "onnx.Sub"
// CHECK:       %[[OFFSET:.*]] = "onnx.Where"(%[[WRAPS]], %[[WRAPPED]],
// CHECK:       %[[INDICES:.*]] = "onnx.Add"(%[[MOD]], %[[OFFSET]])
// CHECK:       %[[EXPANDED:.*]] = "onnx.Expand"(%[[INDICES]],
// CHECK:       "onnx.ScatterElements"(%arg0, %[[EXPANDED]], %arg1) {axis = 1 : si64, reduction = "none"}

func.func @tensor_scatter_circular_indices(%cache: tensor<2x5x2xf32>, %update: tensor<2x2x2xf32>) -> tensor<2x5x2xf32> {
  %starts = onnx.Constant dense<[-1, 9223372036854775806]> : tensor<2xi64>
  %y = "onnx.TensorScatter"(%cache, %update, %starts) {axis = 1 : si64, mode = "circular"} : (tensor<2x5x2xf32>, tensor<2x2x2xf32>, tensor<2xi64>) -> tensor<2x5x2xf32>
  onnx.Return %y : tensor<2x5x2xf32>
}

// FOLD-LABEL:  func.func @tensor_scatter_circular_indices
// FOLD:        %[[INDICES:.*]] = onnx.Constant dense<{{.*}}4, 4{{.*}}0, 0{{.*}}1, 1{{.*}}2, 2{{.*}}> : tensor<2x2x2xi64>
// FOLD:        "onnx.ScatterElements"(%arg0, %[[INDICES]], %arg1)

func.func @tensor_scatter_zero_starts(%cache: tensor<2x5x3xf32>, %update: tensor<2x2x3xf32>) -> tensor<2x5x3xf32> {
  %starts = onnx.Constant dense<0> : tensor<2xi64>
  %y = "onnx.TensorScatter"(%cache, %update, %starts) {axis = 1 : si64, mode = "circular"} : (tensor<2x5x3xf32>, tensor<2x2x3xf32>, tensor<2xi64>) -> tensor<2x5x3xf32>
  onnx.Return %y : tensor<2x5x3xf32>
}

// CHECK-LABEL: func.func @tensor_scatter_zero_starts
// CHECK:       %[[TAIL:.*]] = "onnx.Slice"(%arg0,
// CHECK:       %[[RESULT:.*]] = "onnx.Concat"(%arg1, %[[TAIL]]) {axis = 1 : si64}
// CHECK-NEXT:  onnx.Return %[[RESULT]]

func.func @tensor_scatter_i4_indexed(%cache: tensor<2x5xi4>, %update: tensor<2x2xi4>, %starts: tensor<2xi64>) -> tensor<2x5xi4> {
  %y = "onnx.TensorScatter"(%cache, %update, %starts) {axis = 1 : si64} : (tensor<2x5xi4>, tensor<2x2xi4>, tensor<2xi64>) -> tensor<2x5xi4>
  onnx.Return %y : tensor<2x5xi4>
}

// CHECK-LABEL: func.func @tensor_scatter_i4_indexed
// CHECK:       %[[RESULT:.*]] = "onnx.TensorScatter"(%arg0, %arg1, %arg2)
// CHECK-NEXT:  onnx.Return %[[RESULT]]

func.func @tensor_scatter_circular_prefix_values() -> tensor<1x4xi32> {
  %cache = onnx.Constant dense<[[10, 20, 30, 40]]> : tensor<1x4xi32>
  %update = onnx.Constant dense<[[90, 91]]> : tensor<1x2xi32>
  %starts = onnx.Constant dense<0> : tensor<1xi64>
  %y = "onnx.TensorScatter"(%cache, %update, %starts) {axis = 1 : si64, mode = "circular"} : (tensor<1x4xi32>, tensor<1x2xi32>, tensor<1xi64>) -> tensor<1x4xi32>
  onnx.Return %y : tensor<1x4xi32>
}

// FOLD-LABEL:  func.func @tensor_scatter_circular_prefix_values
// FOLD:        %[[RESULT:.*]] = onnx.Constant dense<{{\[\[90, 91, 30, 40\]\]}}> : tensor<1x4xi32>
// FOLD:        onnx.Return %[[RESULT]]
