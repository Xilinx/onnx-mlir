// RUN: onnx-mlir-opt %s --canonicalize --constprop-onnx --recompose-onnx --split-input-file | FileCheck %s
// RUN: onnx-mlir-opt %s --unsafe-fp-math-optimizations=false --canonicalize --constprop-onnx --recompose-onnx --split-input-file | FileCheck %s

// Recompose distributed tanh GELU with a cubic multiplication chain.
func.func @distributed(%x: tensor<2x4xf32>, %other: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %scaled = "onnx.Mul"(%x, %c) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %square = "onnx.Mul"(%x, %scaled) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %cubic = "onnx.Mul"(%x, %square) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%x, %cubic) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %arg = "onnx.Mul"(%sum, %k) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %tanh = "onnx.Tanh"(%arg) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %activation = "onnx.Add"(%half_tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}
// CHECK-LABEL:  func.func @distributed
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<2x4xf32>, [[PARAM_1_:%.+]]: tensor<2x4xf32>) -> tensor<2x4xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Gelu"([[PARAM_0_]]) {approximate = "tanh"} : (tensor<2x4xf32>) -> tensor<2x4xf32>
// CHECK:           return [[VAR_0_]] : tensor<2x4xf32>
// CHECK:         }

// -----

// Reject distributed tanh GELU with a shared intermediate.
func.func @shared(%x: tensor<2x4xf32>, %other: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %scaled = "onnx.Mul"(%x, %c) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %square = "onnx.Mul"(%x, %scaled) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %cubic = "onnx.Mul"(%x, %square) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%x, %cubic) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %arg = "onnx.Mul"(%sum, %k) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %tanh = "onnx.Tanh"(%arg) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %activation = "onnx.Add"(%half_tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result, %tanh : tensor<2x4xf32>, tensor<2x4xf32>
}
// CHECK-LABEL: func.func @shared(
// CHECK-NOT: "onnx.Gelu"
// CHECK: [[TANH:%.+]] = "onnx.Tanh"
// CHECK: [[ACTIVATION:%.+]] = "onnx.Add"
// CHECK: [[OUT:%.+]] = "onnx.Mul"(%arg0, [[ACTIVATION]])
// CHECK-NOT: "onnx.Gelu"
// CHECK-NEXT: return [[OUT]], [[TANH]] : tensor<2x4xf32>, tensor<2x4xf32>

// -----

// Reject a polynomial that differs from GELU.
func.func @wrong_coefficient(%x: tensor<2x4xf32>, %other: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.04> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %scaled = "onnx.Mul"(%x, %c) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %square = "onnx.Mul"(%x, %scaled) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %cubic = "onnx.Mul"(%x, %square) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%x, %cubic) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %arg = "onnx.Mul"(%sum, %k) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %tanh = "onnx.Tanh"(%arg) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %activation = "onnx.Add"(%half_tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @wrong_coefficient(
// CHECK-NOT: "onnx.Gelu"
// CHECK: return

// -----

// Reject a polynomial that differs from GELU.
func.func @wrong_input(%x: tensor<2x4xf32>, %other: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %scaled = "onnx.Mul"(%x, %c) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %square = "onnx.Mul"(%other, %scaled) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %cubic = "onnx.Mul"(%x, %square) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%x, %cubic) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %arg = "onnx.Mul"(%sum, %k) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %tanh = "onnx.Tanh"(%arg) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %activation = "onnx.Add"(%half_tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @wrong_input(
// CHECK-NOT: "onnx.Gelu"
// CHECK: return
