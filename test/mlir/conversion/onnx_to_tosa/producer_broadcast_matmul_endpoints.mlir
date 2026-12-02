// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --convert-onnx-to-tosa %s | FileCheck %s

// Broadcasting requires a terminal transpose after the three-dimensional MatMul.
// Output identities belong to that returned endpoint, independently of the inputs.

func.func @broadcast_known_output(%lhs: tensor<3x1x5x6xf32> {onnx.name = "lhs"}, %rhs: tensor<1x4x6x7xf32> {onnx.name = "rhs"}) -> tensor<3x4x5x7xf32> {
  %result = "onnx.MatMul"(%lhs, %rhs) {ResultNames = ["broadcast_output"]} : (tensor<3x1x5x6xf32>, tensor<1x4x6x7xf32>) -> tensor<3x4x5x7xf32>
  return %result : tensor<3x4x5x7xf32>
}
// CHECK-LABEL: @broadcast_known_output(
// CHECK-SAME: %[[B0L:[^: ]+]]: tensor<3x1x5x6xf32> {onnx.name = "lhs"}, %[[B0R:[^: ]+]]: tensor<1x4x6x7xf32> {onnx.name = "rhs"}
// CHECK-DAG: %[[B0LR:[A-Za-z0-9_]+]] = tosa.reshape %[[B0L]] {{.*}}new_shape = array<i64: 1, 15, 6>
// CHECK-DAG: %[[B0RP:[A-Za-z0-9_]+]] = "tosa.const"() {{.*}}dense<[2, 0, 1, 3]> : tensor<4xi32>
// CHECK: %[[B0RT:[A-Za-z0-9_]+]] = tosa.transpose %[[B0R]], %[[B0RP]]
// CHECK-SAME: -> tensor<6x1x4x7xf32>
// CHECK: %[[B0RR:[A-Za-z0-9_]+]] = tosa.reshape %[[B0RT]] {{.*}}new_shape = array<i64: 1, 6, 28>
// CHECK: %[[B0MM:[A-Za-z0-9_]+]] = tosa.matmul %[[B0LR]], %[[B0RR]]
// CHECK-SAME: -> tensor<1x15x28xf32>
// CHECK: %[[B0OR:[A-Za-z0-9_]+]] = tosa.reshape %[[B0MM]] {{.*}}new_shape = array<i64: 3, 5, 4, 7>
// CHECK: %[[B0FP:[A-Za-z0-9_]+]] = "tosa.const"() {{.*}}dense<[0, 2, 1, 3]> : tensor<4xi32>
// CHECK: %[[B0OUT:[A-Za-z0-9_]+]] = tosa.transpose %[[B0OR]], %[[B0FP]]
// CHECK-SAME{LITERAL}: ResultNames = ["broadcast_output"]
// CHECK-SAME: -> tensor<3x4x5x7xf32>
// CHECK: return %[[B0OUT]] : tensor<3x4x5x7xf32>

func.func @broadcast_rich_output(%lhs: tensor<3x1x5x6xf32> {onnx.name = "lhs"}, %rhs: tensor<1x4x6x7xf32> {onnx.name = "rhs"}) -> tensor<3x4x5x7xf32> {
  %result = "onnx.MatMul"(%lhs, %rhs) {ResultNames = [[["broadcast_output"], ["broadcast_alias"]]]} : (tensor<3x1x5x6xf32>, tensor<1x4x6x7xf32>) -> tensor<3x4x5x7xf32>
  return %result : tensor<3x4x5x7xf32>
}
// CHECK-LABEL: @broadcast_rich_output(
// CHECK-SAME: %[[B1L:[^: ]+]]: tensor<3x1x5x6xf32> {onnx.name = "lhs"}, %[[B1R:[^: ]+]]: tensor<1x4x6x7xf32> {onnx.name = "rhs"}
// CHECK-DAG: %[[B1LR:[A-Za-z0-9_]+]] = tosa.reshape %[[B1L]] {{.*}}new_shape = array<i64: 1, 15, 6>
// CHECK-DAG: %[[B1RP:[A-Za-z0-9_]+]] = "tosa.const"() {{.*}}dense<[2, 0, 1, 3]> : tensor<4xi32>
// CHECK: %[[B1RT:[A-Za-z0-9_]+]] = tosa.transpose %[[B1R]], %[[B1RP]]
// CHECK-SAME: -> tensor<6x1x4x7xf32>
// CHECK: %[[B1RR:[A-Za-z0-9_]+]] = tosa.reshape %[[B1RT]] {{.*}}new_shape = array<i64: 1, 6, 28>
// CHECK: %[[B1MM:[A-Za-z0-9_]+]] = tosa.matmul %[[B1LR]], %[[B1RR]]
// CHECK-SAME: -> tensor<1x15x28xf32>
// CHECK: %[[B1OR:[A-Za-z0-9_]+]] = tosa.reshape %[[B1MM]] {{.*}}new_shape = array<i64: 3, 5, 4, 7>
// CHECK: %[[B1FP:[A-Za-z0-9_]+]] = "tosa.const"() {{.*}}dense<[0, 2, 1, 3]> : tensor<4xi32>
// CHECK: %[[B1OUT:[A-Za-z0-9_]+]] = tosa.transpose %[[B1OR]], %[[B1FP]]
// CHECK-SAME{LITERAL}: ResultNames = [[["broadcast_output"], ["broadcast_alias"]]]
// CHECK-SAME: -> tensor<3x4x5x7xf32>
// CHECK: return %[[B1OUT]] : tensor<3x4x5x7xf32>

func.func @broadcast_unknown_output(%lhs: tensor<3x1x5x6xf32> {onnx.name = "lhs"}, %rhs: tensor<1x4x6x7xf32> {onnx.name = "rhs"}) -> tensor<3x4x5x7xf32> {
  %result = "onnx.MatMul"(%lhs, %rhs) {ResultNames = [[""]]} : (tensor<3x1x5x6xf32>, tensor<1x4x6x7xf32>) -> tensor<3x4x5x7xf32>
  return %result : tensor<3x4x5x7xf32>
}
// CHECK-LABEL: @broadcast_unknown_output(
// CHECK-SAME: %[[B2L:[^: ]+]]: tensor<3x1x5x6xf32> {onnx.name = "lhs"}, %[[B2R:[^: ]+]]: tensor<1x4x6x7xf32> {onnx.name = "rhs"}
// CHECK-DAG: %[[B2LR:[A-Za-z0-9_]+]] = tosa.reshape %[[B2L]] {{.*}}new_shape = array<i64: 1, 15, 6>
// CHECK-DAG: %[[B2RP:[A-Za-z0-9_]+]] = "tosa.const"() {{.*}}dense<[2, 0, 1, 3]> : tensor<4xi32>
// CHECK: %[[B2RT:[A-Za-z0-9_]+]] = tosa.transpose %[[B2R]], %[[B2RP]]
// CHECK-SAME: -> tensor<6x1x4x7xf32>
// CHECK: %[[B2RR:[A-Za-z0-9_]+]] = tosa.reshape %[[B2RT]] {{.*}}new_shape = array<i64: 1, 6, 28>
// CHECK: %[[B2MM:[A-Za-z0-9_]+]] = tosa.matmul %[[B2LR]], %[[B2RR]]
// CHECK-SAME: -> tensor<1x15x28xf32>
// CHECK: %[[B2OR:[A-Za-z0-9_]+]] = tosa.reshape %[[B2MM]] {{.*}}new_shape = array<i64: 3, 5, 4, 7>
// CHECK: %[[B2FP:[A-Za-z0-9_]+]] = "tosa.const"() {{.*}}dense<[0, 2, 1, 3]> : tensor<4xi32>
// CHECK: %[[B2OUT:[A-Za-z0-9_]+]] = tosa.transpose %[[B2OR]], %[[B2FP]]
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK-SAME: -> tensor<3x4x5x7xf32>
// CHECK: return %[[B2OUT]] : tensor<3x4x5x7xf32>
