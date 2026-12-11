// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt --decompose-onnx=enable-cumprod-decompose --shape-inference %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="enable-cumprod-decompose enable-scan-to-loop max-loop-unroll-count=16" %s | FileCheck %s --check-prefix=HYBRID --implicit-check-not='"onnx.Loop"' --implicit-check-not='"onnx.Scan"'

// The reverse exclusive scan emits the incoming product.
func.func @cumprod_reverse_exclusive() -> tensor<3xi32> {
  %x = onnx.Constant dense<[1, 2, 3]> : tensor<3xi32>
  %axis = onnx.Constant dense<0> : tensor<i64>
  %y = "onnx.CumProd"(%x, %axis) {exclusive = 1 : si64, reverse = 1 : si64} : (tensor<3xi32>, tensor<i64>) -> tensor<3xi32>
  onnx.Return %y : tensor<3xi32>
}
// OFF-LABEL:   func.func @cumprod_reverse_exclusive
// OFF:         "onnx.CumProd"
// CHECK-LABEL: func.func @cumprod_reverse_exclusive
// CHECK:       %[[REVERSED:.*]] = "onnx.Slice"
// CHECK:       %[[TAIL:.*]] = "onnx.Slice"(%[[REVERSED]], {{.*}} -> tensor<2xi32>
// CHECK:       %[[SCAN:.*]]:2 = "onnx.Scan"(%{{[^,]+}}, %[[TAIL]])
// CHECK:       ^bb0(%[[PRODUCT:[^:]+]]: tensor<i32>, %[[ELEMENT:[^:]+]]: tensor<i32>):
// CHECK:       %[[NEXT:.*]] = "onnx.Mul"(%[[PRODUCT]], %[[ELEMENT]])
// CHECK:       onnx.Yield %[[NEXT]], %[[PRODUCT]]
// CHECK:       %[[WITH_PREFIX:.*]] = "onnx.Concat"(%{{[^,]+}}, %[[SCAN]]#1)
// CHECK:       %[[RESULT:.*]] = "onnx.Slice"(%[[WITH_PREFIX]],
// CHECK:       onnx.Return %[[RESULT]]
// HYBRID-LABEL: func.func @cumprod_reverse_exclusive
// HYBRID: %[[PRODUCT:.*]] = onnx.Constant dense<[6, 3, 1]> : tensor<3xi32>
// HYBRID: onnx.Return %[[PRODUCT]]

// A nonleading axis is moved to the front and restored after the scan.
func.func @cumprod_constant_last_axis(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %axis = onnx.Constant dense<1> : tensor<i32>
  %y = "onnx.CumProd"(%x, %axis) : (tensor<2x3xf32>, tensor<i32>) -> tensor<2x3xf32>
  onnx.Return %y : tensor<2x3xf32>
}
// CHECK-LABEL: func.func @cumprod_constant_last_axis
// CHECK:       %[[TRANSPOSED:.*]] = "onnx.Transpose"(%arg0) {perm = [1, 0]}
// CHECK:       %[[FIRST:.*]] = "onnx.Slice"(%[[TRANSPOSED]],
// CHECK-SAME:  -> tensor<1x2xf32>
// CHECK:       %[[TAIL:.*]] = "onnx.Slice"(%[[TRANSPOSED]],
// CHECK-SAME:  -> tensor<2x2xf32>
// CHECK:       %[[SCAN:.*]]:2 = "onnx.Scan"(%{{[^,]+}}, %[[TAIL]])
// CHECK:       %[[NEXT:.*]] = "onnx.Mul"
// CHECK:       onnx.Yield %[[NEXT]], %[[NEXT]]
// CHECK:       %[[WITH_PREFIX:.*]] = "onnx.Concat"(%[[FIRST]], %[[SCAN]]#1)
// CHECK:       %[[RESULT:.*]] = "onnx.Transpose"(%[[WITH_PREFIX]]) {perm = [1, 0]}
// CHECK:       onnx.Return %[[RESULT]]

// A negative axis selects the same final dimension.
func.func @cumprod_negative_axis(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %axis = onnx.Constant dense<-1> : tensor<i32>
  %y = "onnx.CumProd"(%x, %axis) : (tensor<2x3xf32>, tensor<i32>) -> tensor<2x3xf32>
  onnx.Return %y : tensor<2x3xf32>
}
// CHECK-LABEL: func.func @cumprod_negative_axis
// CHECK:       %[[TRANSPOSED:.*]] = "onnx.Transpose"(%arg0) {perm = [1, 0]}
// CHECK:       %[[FIRST:.*]] = "onnx.Slice"(%[[TRANSPOSED]],
// CHECK-SAME:  -> tensor<1x2xf32>
// CHECK:       %[[TAIL:.*]] = "onnx.Slice"(%[[TRANSPOSED]],
// CHECK-SAME:  -> tensor<2x2xf32>
// CHECK:       %[[SCAN:.*]]:2 = "onnx.Scan"(%{{[^,]+}}, %[[TAIL]])
// CHECK:       %[[WITH_PREFIX:.*]] = "onnx.Concat"(%[[FIRST]], %[[SCAN]]#1)
// CHECK:       "onnx.Transpose"(%[[WITH_PREFIX]]) {perm = [1, 0]}

// An axis supplied at runtime prevents decomposition.
func.func @cumprod_runtime_axis(%x: tensor<2x3xf32>, %axis: tensor<i32>) -> tensor<2x3xf32> {
  %y = "onnx.CumProd"(%x, %axis) : (tensor<2x3xf32>, tensor<i32>) -> tensor<2x3xf32>
  onnx.Return %y : tensor<2x3xf32>
}
// CHECK-LABEL: func.func @cumprod_runtime_axis
// CHECK-NOT:   "onnx.Loop"
// CHECK:       %[[CUMPROD:.*]] = "onnx.CumProd"(%arg0, %arg1)
// CHECK-NEXT:  onnx.Return %[[CUMPROD]]

// A known trip count can be unrolled even when the input values are supplied at runtime.
func.func @cumprod_runtime_len5(%x: tensor<5xf32>) -> tensor<5xf32> {
  %axis = onnx.Constant dense<0> : tensor<i64>
  %y = "onnx.CumProd"(%x, %axis) : (tensor<5xf32>, tensor<i64>) -> tensor<5xf32>
  onnx.Return %y : tensor<5xf32>
}
// HYBRID-LABEL: func.func @cumprod_runtime_len5
// HYBRID:       "onnx.Mul"
// HYBRID:       %[[RESULT:.*]] = "onnx.Concat"
// HYBRID:       onnx.Return %[[RESULT]] : tensor<5xf32>

func.func @cumprod_empty(%x: tensor<2x0xf32>) -> tensor<2x0xf32> {
  %axis = onnx.Constant dense<0> : tensor<i64>
  %y = "onnx.CumProd"(%x, %axis) : (tensor<2x0xf32>, tensor<i64>) -> tensor<2x0xf32>
  onnx.Return %y : tensor<2x0xf32>
}
// CHECK-LABEL: func.func @cumprod_empty
// CHECK:       %[[EMPTY:.*]] = "onnx.CumProd"
// CHECK-NEXT:  onnx.Return %[[EMPTY]]

func.func @cumprod_inclusive_singleton(%x: tensor<1xf32>) -> tensor<1xf32> {
  %axis = onnx.Constant dense<0> : tensor<i64>
  %y = "onnx.CumProd"(%x, %axis) : (tensor<1xf32>, tensor<i64>) -> tensor<1xf32>
  onnx.Return %y : tensor<1xf32>
}
// CHECK-LABEL: func.func @cumprod_inclusive_singleton
// CHECK-SAME:  (%[[INPUT:[^:]+]]: tensor<1xf32>)
// CHECK-NEXT:  onnx.Return %[[INPUT]] : tensor<1xf32>
