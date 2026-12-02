// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt -onnx-cse %s | FileCheck %s

// Equal constants and consumers retain both original producer identities.
func.func @preannotated_collision(%v: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %a = "onnx.Constant"() {value = dense<1.0> : tensor<2x2xf32>, ResultNames = ["left"]} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {value = dense<1.0> : tensor<2x2xf32>, ResultNames = ["right"]} : () -> tensor<2x2xf32>
  %m0 = "onnx.MatMul"(%a, %v) {ResultNames = ["m0"]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %m1 = "onnx.MatMul"(%b, %v) {ResultNames = ["m1"]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  return %m0, %m1 : tensor<2x2xf32>, tensor<2x2xf32>
}
// CHECK-LABEL: func.func @preannotated_collision(
// CHECK: %[[C:[^ ]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[["left"], ["right"]]]
// CHECK-NOT: onnx.Constant
// CHECK: %[[M:[^ ]+]] = "onnx.MatMul"(%[[C]], %{{[^)]+}})
// CHECK-SAME{LITERAL}: ResultNames = [[["m0"], ["m1"]]]
// CHECK-NOT: "onnx.MatMul"
// CHECK: return
// CHECK-SAME: %[[M]], %[[M]]

// Constant and nonconstant CSE preserve aliases on the corresponding values.
func.func @nonconstant_producer(%x0: tensor<2x2xf32>, %x1: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %c0 = "onnx.Constant"() {value = dense<2.0> : tensor<2x2xf32>, ResultNames = ["C0"]} : () -> tensor<2x2xf32>
  %c1 = "onnx.Constant"() {value = dense<2.0> : tensor<2x2xf32>, ResultNames = ["C1"]} : () -> tensor<2x2xf32>
  %v0 = "onnx.Transpose"(%c0) {perm = [1, 0], ResultNames = ["V0"]} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v1 = "onnx.Transpose"(%c1) {perm = [1, 0], ResultNames = ["V1"]} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %m0 = "onnx.MatMul"(%x0, %v0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %m1 = "onnx.MatMul"(%x1, %v1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  return %m0, %m1 : tensor<2x2xf32>, tensor<2x2xf32>
}
// CHECK-LABEL: func.func @nonconstant_producer(
// CHECK: %[[C:[^ ]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[["C0"], ["C1"]]]
// CHECK-NOT: onnx.Constant
// CHECK: %[[V:[^ ]+]] = "onnx.Transpose"(%[[C]])
// CHECK-SAME{LITERAL}: ResultNames = [[["V0"], ["V1"]]]
// CHECK-NOT: "onnx.Transpose"
// CHECK: %[[M0:[^ ]+]] = "onnx.MatMul"(%{{[^,]+}}, %[[V]])
// CHECK: %[[M1:[^ ]+]] = "onnx.MatMul"(%{{[^,]+}}, %[[V]])
// CHECK: return %[[M0]], %[[M1]]

// Distinct values must not acquire each other's aliases through CSE.
func.func @distinct_producers() -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %a = onnx.Constant {ResultNames = ["one"]} dense<1.0> : tensor<2x2xf32>
  %b = onnx.Constant {ResultNames = ["two"]} dense<2.0> : tensor<2x2xf32>
  return %a, %b : tensor<2x2xf32>, tensor<2x2xf32>
}
// CHECK-LABEL: func.func @distinct_producers(
// CHECK: %[[ONE:[^ ]+]] = onnx.Constant {ResultNames = ["one"]} dense<1.000000e+00>
// CHECK: %[[TWO:[^ ]+]] = onnx.Constant {ResultNames = ["two"]} dense<2.000000e+00>
// CHECK: return %[[ONE]], %[[TWO]]
