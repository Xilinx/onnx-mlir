// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt --decompose-onnx=enable-swiglu-decompose --shape-inference %s | FileCheck %s --check-prefixes=CHECK,INTERMEDIATE
// RUN: onnx-mlir-opt --onnx-hybrid-transform="enable-swiglu-decompose enable-swish-decompose" %s | FileCheck %s --check-prefixes=CHECK,EXPANDED

func.func @swiglu(%gate: tensor<2x3xf32>, %value: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %y = "onnx.SwiGLU"(%gate, %value) {alpha = 2.500000e-01 : f32} : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  onnx.Return %y : tensor<2x3xf32>
}
// OFF-LABEL:   func.func @swiglu
// OFF:         "onnx.SwiGLU"
// CHECK-LABEL:  func.func @swiglu
// CHECK-SAME:   ([[GATE:%.+]]: tensor<2x3xf32>, [[VALUE:%.+]]: tensor<2x3xf32>) -> tensor<2x3xf32> {
// INTERMEDIATE: [[SWISH:%.+]] = "onnx.Swish"([[GATE]]) {alpha = 2.500000e-01 : f32}
// EXPANDED:        [[ALPHA:%.+]] = onnx.Constant dense<2.500000e-01> : tensor<f32>
// EXPANDED:        [[SCALED:%.+]] = "onnx.Mul"([[GATE]], [[ALPHA]])
// EXPANDED:        [[SIGMOID:%.+]] = "onnx.Sigmoid"([[SCALED]])
// EXPANDED:        [[SWISH:%.+]] = "onnx.Mul"([[GATE]], [[SIGMOID]])
// CHECK:           [[RESULT:%.+]] = "onnx.Mul"([[SWISH]], [[VALUE]]) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK:           onnx.Return [[RESULT]] : tensor<2x3xf32>
