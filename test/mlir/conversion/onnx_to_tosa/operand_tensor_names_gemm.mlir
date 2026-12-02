// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --convert-onnx-to-tosa %s | FileCheck %s

func.func @gemm_views(%a: tensor<2x3xf32> {onnx.name = "matrix_a"}, %b: tensor<4x3xf32> {onnx.name = "matrix_b"}) -> tensor<2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %mm = "onnx.Gemm"(%a, %b, %none) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 1 : si64, ResultNames = ["gemm_output"]} : (tensor<2x3xf32>, tensor<4x3xf32>, none) -> tensor<2x4xf32>
  return %mm : tensor<2x4xf32>
}
// CHECK-LABEL: @gemm_views(
// CHECK-SAME: %[[GA:[^: ]+]]: tensor<2x3xf32>{{.*}}%[[GB:[^: ]+]]: tensor<4x3xf32>
// CHECK-DAG: %[[GAR:[A-Za-z0-9_]+]] = tosa.reshape %[[GA]] {{.*}}new_shape = array<i64: 1, 2, 3>
// CHECK-DAG: %[[GBR:[A-Za-z0-9_]+]] = tosa.reshape %[[GB]] {{.*}}new_shape = array<i64: 1, 4, 3>
// CHECK-DAG: %[[GP:[A-Za-z0-9_]+]] = "tosa.const"() {{.*}}dense<[0, 2, 1]> : tensor<3xi32>
// CHECK: %[[GBT:[A-Za-z0-9_]+]] = tosa.transpose %[[GBR]], %[[GP]]
// CHECK-SAME: -> tensor<1x3x4xf32>
// CHECK: %[[GMM:[A-Za-z0-9_]+]] = tosa.matmul %[[GAR]], %[[GBT]]
// CHECK-SAME: tensor<1x2x3xf32>, tensor<1x3x4xf32>
// CHECK-SAME: -> tensor<1x2x4xf32>
// CHECK: %[[GOUT:[A-Za-z0-9_]+]] = tosa.reshape %[[GMM]]
// CHECK-SAME{LITERAL}: ResultNames = ["gemm_output"]
// CHECK-SAME: new_shape = array<i64: 2, 4>
// CHECK-SAME: -> tensor<2x4xf32>
// CHECK: return %[[GOUT]] : tensor<2x4xf32>

func.func @gemm_scaled_a(%a: tensor<2x3xf32> {onnx.name = "matrix_a"}, %b: tensor<3x4xf32> {onnx.name = "matrix_b"}) -> tensor<2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %mm = "onnx.Gemm"(%a, %b, %none) {alpha = 2.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 0 : si64, ResultNames = ["scaled_output"]} : (tensor<2x3xf32>, tensor<3x4xf32>, none) -> tensor<2x4xf32>
  return %mm : tensor<2x4xf32>
}
// CHECK-LABEL: @gemm_scaled_a
// CHECK: tosa.mul
// CHECK-NOT: ResultNames = ["matrix_a"]
// CHECK: tosa.matmul
// CHECK: %[[SCALED_OUT:[A-Za-z0-9_]+]] = tosa.reshape
// CHECK-SAME{LITERAL}: ResultNames = ["scaled_output"]
// CHECK: return %[[SCALED_OUT]] : tensor<2x4xf32>

func.func @matmul_rank2_shared_rhs(%a0: tensor<2x3xf32>, %a1: tensor<2x3xf32>, %a2: tensor<2x3xf32>, %shared: tensor<3x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>) {
  %m0 = "onnx.MatMul"(%a0, %shared) {ResultNames = ["result0"]} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  %m1 = "onnx.MatMul"(%a1, %shared) {ResultNames = ["result1"]} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  %m2 = "onnx.MatMul"(%a2, %shared) {ResultNames = ["result2"]} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %m0, %m1, %m2 : tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>
}
// CHECK-LABEL: @matmul_rank2_shared_rhs
// CHECK: tosa.matmul {{.*}} : (tensor<1x2x3xf32>, tensor<1x3x4xf32>)
// CHECK: %[[R0:[A-Za-z0-9_]+]] = tosa.reshape
// CHECK-SAME{LITERAL}: ResultNames = ["result0"]
// CHECK: tosa.matmul {{.*}} : (tensor<1x2x3xf32>, tensor<1x3x4xf32>)
// CHECK: %[[R1:[A-Za-z0-9_]+]] = tosa.reshape
// CHECK-SAME{LITERAL}: ResultNames = ["result1"]
// CHECK: tosa.matmul {{.*}} : (tensor<1x2x3xf32>, tensor<1x3x4xf32>)
// CHECK: %[[R2:[A-Za-z0-9_]+]] = tosa.reshape
// CHECK-SAME{LITERAL}: ResultNames = ["result2"]
// CHECK-NOT: tosa.matmul
// CHECK: return %[[R0]], %[[R1]], %[[R2]]
