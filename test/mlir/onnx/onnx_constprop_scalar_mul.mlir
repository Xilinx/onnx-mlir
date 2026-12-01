// RUN: onnx-mlir-opt %s --constprop-onnx --split-input-file | FileCheck %s

// Move a scalar coefficient to the outside of the multiplication chain.
func.func @left(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.5> : tensor<f32>
  %inner = "onnx.Mul"(%x, %c) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %outer = "onnx.Mul"(%inner, %y) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %outer : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @left(
// CHECK: [[C:%.+]] = onnx.Constant
// CHECK: [[PRODUCT:%.+]] = "onnx.Mul"(%arg0, %arg1)
// CHECK: [[OUTER:%.+]] = "onnx.Mul"([[PRODUCT]], [[C]])
// CHECK: return [[OUTER]]

// -----

// Move a scalar coefficient to the outside of the multiplication chain.
func.func @right(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.5> : tensor<f32>
  %inner = "onnx.Mul"(%x, %c) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %outer = "onnx.Mul"(%y, %inner) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %outer : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @right(
// CHECK: [[C:%.+]] = onnx.Constant
// CHECK: [[PRODUCT:%.+]] = "onnx.Mul"(%arg1, %arg0)
// CHECK: [[OUTER:%.+]] = "onnx.Mul"([[PRODUCT]], [[C]])
// CHECK: return [[OUTER]]

// -----

// Keep a shared inner multiplication.
func.func @shared(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %c = onnx.Constant dense<0.5> : tensor<f32>
  %inner = "onnx.Mul"(%x, %c) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %outer = "onnx.Mul"(%y, %inner) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %outer, %inner : tensor<2x4xf32>, tensor<2x4xf32>
}
// CHECK-LABEL: func.func @shared(
// CHECK: [[C:%.+]] = onnx.Constant
// CHECK: [[INNER:%.+]] = "onnx.Mul"(%arg0, [[C]])
// CHECK: [[OUTER:%.+]] = "onnx.Mul"(%arg1, [[INNER]])
// CHECK: return [[OUTER]], [[INNER]]
