// RUN: onnx-mlir-opt --onnx-hybrid-transform %s | FileCheck %s --check-prefixes=CHECK,FOLD
// RUN: onnx-mlir-opt --onnx-hybrid-transform=constant-propagation=false %s | FileCheck %s --check-prefixes=CHECK,UNFOLDED

func.func @bitcast_identity(%x: tensor<?xf32>) -> tensor<?xf32> {
  %y = "onnx.BitCast"(%x) {to = 1 : si64} : (tensor<?xf32>) -> tensor<?xf32>
  onnx.Return %y : tensor<?xf32>
}
// CHECK-LABEL: func.func @bitcast_identity
// CHECK-NOT:   "onnx.BitCast"
// CHECK:       onnx.Return %arg0

func.func @bitcast_integer(%x: tensor<2xi32>) -> tensor<2xui32> {
  %y = "onnx.BitCast"(%x) {to = 12 : si64} : (tensor<2xi32>) -> tensor<2xui32>
  onnx.Return %y : tensor<2xui32>
}
// CHECK-LABEL: func.func @bitcast_integer
// CHECK:       %[[BITS:.*]] = "onnx.BitCast"(%arg0)
// CHECK:       onnx.Return %[[BITS]]

func.func @bitcast_constant() -> tensor<2xi32> {
  %x = onnx.Constant dense<[0x80000000, 0x7FC00001]> : tensor<2xf32>
  %y = "onnx.BitCast"(%x) {to = 6 : si64} : (tensor<2xf32>) -> tensor<2xi32>
  onnx.Return %y : tensor<2xi32>
}
// CHECK-LABEL: func.func @bitcast_constant
// UNFOLDED:    %[[UNFOLDED:.*]] = "onnx.BitCast"
// UNFOLDED:    onnx.Return %[[UNFOLDED]]
// FOLD:        %[[PAYLOAD:.*]] = onnx.Constant dense<[-2147483648, 2143289345]> : tensor<2xi32>
// FOLD:        onnx.Return %[[PAYLOAD]]

func.func @bitcast_disposable_snan() -> tensor<1xi32> {
  %x = "onnx.Constant"() {value = #onnx.dense_disposable<0:"0x0100807F"> : tensor<1xf32>} : () -> tensor<1xf32>
  %y = "onnx.BitCast"(%x) {to = 6 : si64} : (tensor<1xf32>) -> tensor<1xi32>
  onnx.Return %y : tensor<1xi32>
}
// CHECK-LABEL: func.func @bitcast_disposable_snan
// UNFOLDED:    %[[SNAN:.*]] = "onnx.BitCast"
// UNFOLDED:    onnx.Return %[[SNAN]]
// FOLD:        %[[SNAN_BITS:.*]] = onnx.Constant dense<2139095041> : tensor<1xi32>
// FOLD:        onnx.Return %[[SNAN_BITS]]

func.func @bitcast_disposable_snan_splat() -> tensor<4xi32> {
  %x = "onnx.Constant"() {value = #onnx.dense_disposable<0:"0x0100807F"> : tensor<1xf32>} : () -> tensor<1xf32>
  %shape = onnx.Constant dense<4> : tensor<1xi64>
  %splat = "onnx.Expand"(%x, %shape) : (tensor<1xf32>, tensor<1xi64>) -> tensor<4xf32>
  %y = "onnx.BitCast"(%splat) {to = 6 : si64} : (tensor<4xf32>) -> tensor<4xi32>
  onnx.Return %y : tensor<4xi32>
}
// CHECK-LABEL: func.func @bitcast_disposable_snan_splat
// UNFOLDED:    %[[SPLAT:.*]] = "onnx.BitCast"
// UNFOLDED:    onnx.Return %[[SPLAT]]
// FOLD:        %[[SPLAT_BITS:.*]] = onnx.Constant dense<2139095041> : tensor<4xi32>
// FOLD:        onnx.Return %[[SPLAT_BITS]]

func.func @bitcast_runtime_float(%x: tensor<2xf32>) -> tensor<2xi32> {
  %y = "onnx.BitCast"(%x) {to = 6 : si64} : (tensor<2xf32>) -> tensor<2xi32>
  onnx.Return %y : tensor<2xi32>
}
// CHECK-LABEL: func.func @bitcast_runtime_float
// CHECK:       "onnx.BitCast"
