// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --onnx-transpose-optimization %s | FileCheck %s

// Transpose pushing preserves operand order, axis controls and output
// producer identities while moving computation into the original frame.

// CHECK-LABEL: func.func @unary
// CHECK: "onnx.Sigmoid"(%arg0)
// CHECK-SAME: -> tensor<1x3x2x4xf32>
// CHECK: "onnx.Transpose"
// CHECK-SAME{LITERAL}: ResultNames = ["output"]
func.func @unary(%x: tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32> {
  %t = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["producer_view"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %y = "onnx.Sigmoid"(%t) {ResultNames = ["output"]} : (tensor<1x2x4x3xf32>) -> tensor<1x2x4x3xf32>
  return %y : tensor<1x2x4x3xf32>
}

// CHECK-LABEL: func.func @axis_unary
// CHECK: "onnx.LogSoftmax"(%arg0)
// CHECK-SAME: axis = 1 : si64
// CHECK-SAME: -> tensor<1x3x2x4xf32>
// CHECK: "onnx.Transpose"
// CHECK-SAME{LITERAL}: ResultNames = ["output"]
func.func @axis_unary(%x: tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32> {
  %t = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["producer_view"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %y = "onnx.LogSoftmax"(%t) {axis = 3 : si64, ResultNames = ["output"]} : (tensor<1x2x4x3xf32>) -> tensor<1x2x4x3xf32>
  return %y : tensor<1x2x4x3xf32>
}

// CHECK-LABEL: func.func @binary_noncommutative
// CHECK: "onnx.Sub"(%arg0, %arg1)
// CHECK-SAME: -> tensor<1x3x2x4xf32>
// CHECK: "onnx.Transpose"
// CHECK-SAME{LITERAL}: ResultNames = ["difference"]
func.func @binary_noncommutative(%x: tensor<1x3x2x4xf32>, %y: tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32> {
  %a = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["a"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %b = "onnx.Transpose"(%y) {perm = [0, 2, 3, 1], ResultNames = ["b"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %z = "onnx.Sub"(%a, %b) {ResultNames = ["difference"]} : (tensor<1x2x4x3xf32>, tensor<1x2x4x3xf32>) -> tensor<1x2x4x3xf32>
  return %z : tensor<1x2x4x3xf32>
}

// CHECK-LABEL: func.func @concat_order_and_shared_input
// CHECK: "onnx.Concat"(%arg0, %arg1, %arg1)
// CHECK-SAME: axis = 1 : si64
// CHECK-SAME: -> tensor<1x9x2x4xf32>
// CHECK: "onnx.Transpose"
// CHECK-SAME{LITERAL}: ResultNames = ["joined"]
func.func @concat_order_and_shared_input(%x: tensor<1x3x2x4xf32>, %y: tensor<1x3x2x4xf32>) -> tensor<1x2x4x9xf32> {
  %a = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["a"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %b = "onnx.Transpose"(%y) {perm = [0, 2, 3, 1], ResultNames = ["b"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %z = "onnx.Concat"(%a, %b, %b) {axis = 3 : si64, ResultNames = ["joined"]} : (tensor<1x2x4x3xf32>, tensor<1x2x4x3xf32>, tensor<1x2x4x3xf32>) -> tensor<1x2x4x9xf32>
  return %z : tensor<1x2x4x9xf32>
}

func.func private @consume_codes(tensor<1x2x4x3xi8>)

// CHECK-LABEL: func.func @storage_cast
// CHECK: quant.scast %arg0
// CHECK-SAME: to tensor<1x3x2x4xi8>
// CHECK: "onnx.Transpose"
// CHECK: call @consume_codes
func.func @storage_cast(%x: tensor<1x3x2x4x!quant.uniform<i8:f32, 0.125:0>>) {
  %t = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["codes_view"]} : (tensor<1x3x2x4x!quant.uniform<i8:f32, 0.125:0>>) -> tensor<1x2x4x3x!quant.uniform<i8:f32, 0.125:0>>
  %s = "quant.scast"(%t) : (tensor<1x2x4x3x!quant.uniform<i8:f32, 0.125:0>>) -> tensor<1x2x4x3xi8>
  "func.call"(%s) {callee = @consume_codes} : (tensor<1x2x4x3xi8>) -> ()
  return
}

// CHECK-LABEL: func.func @changed_axis_control
// CHECK: onnx.Constant dense<1> : tensor<1xi64>
// CHECK: "onnx.Squeeze"(%arg0,
// CHECK-SAME: -> tensor<1x2x4xf32>
func.func @changed_axis_control(%x: tensor<1x1x2x4xf32>) -> tensor<1x2x4xf32> {
  %t = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["view"]} : (tensor<1x1x2x4xf32>) -> tensor<1x2x4x1xf32>
  %axes = "onnx.Constant"() {value = dense<3> : tensor<1xi64>, ResultNames = ["axes"]} : () -> tensor<1xi64>
  %s = "onnx.Squeeze"(%t, %axes) {ResultNames = ["squeezed"]} : (tensor<1x2x4x1xf32>, tensor<1xi64>) -> tensor<1x2x4xf32>
  return %s : tensor<1x2x4xf32>
}

// CHECK-LABEL: func.func @constant_rank_promotion
// CHECK: "onnx.Sub"(%arg0,
// CHECK-SAME: -> tensor<1x3x2x4xf32>
// CHECK: "onnx.Transpose"
// CHECK-SAME{LITERAL}: ResultNames = ["difference"]
func.func @constant_rank_promotion(%x: tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32> {
  %t = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["view"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %c = "onnx.Constant"() {value = dense<[[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]], [[12.0, 13.0, 14.0], [15.0, 16.0, 17.0], [18.0, 19.0, 20.0], [21.0, 22.0, 23.0]]]> : tensor<2x4x3xf32>, ResultNames = ["constant"]} : () -> tensor<2x4x3xf32>
  %s = "onnx.Sub"(%t, %c) {ResultNames = ["difference"]} : (tensor<1x2x4x3xf32>, tensor<2x4x3xf32>) -> tensor<1x2x4x3xf32>
  return %s : tensor<1x2x4x3xf32>
}

// CHECK-LABEL: func.func @variadic_original_slots
// CHECK: "onnx.Max"(%arg0, %arg1,
// CHECK-SAME: -> tensor<1x3x2x4xf32>
// CHECK: "onnx.Transpose"
// CHECK-SAME{LITERAL}: ResultNames = ["maximum"]
func.func @variadic_original_slots(%x: tensor<1x3x2x4xf32>, %y: tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32> {
  %a = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1], ResultNames = ["a"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %b = "onnx.Transpose"(%y) {perm = [0, 2, 3, 1], ResultNames = ["b"]} : (tensor<1x3x2x4xf32>) -> tensor<1x2x4x3xf32>
  %c0 = "onnx.Constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
  %c1 = "onnx.Constant"() {value = dense<[0.0, 1.0, 2.0]> : tensor<3xf32>} : () -> tensor<3xf32>
  %m = "onnx.Max"(%c0, %a, %c1, %b) {ResultNames = ["maximum"]} : (tensor<f32>, tensor<1x2x4x3xf32>, tensor<3xf32>, tensor<1x2x4x3xf32>) -> tensor<1x2x4x3xf32>
  return %m : tensor<1x2x4x3xf32>
}
