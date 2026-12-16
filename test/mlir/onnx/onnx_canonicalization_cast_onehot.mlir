// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates
// RUN: onnx-mlir-opt --canonicalize="test-convergence=true" %s | FileCheck %s

func.func @cast_onehot(%indices: tensor<2xi64>, %values: tensor<2xi64>) -> tensor<2x4xf32> {
  %depth = onnx.Constant dense<4> : tensor<i64>
  %hot = "onnx.OneHot"(%indices, %depth, %values) {axis = -1 : si64} : (tensor<2xi64>, tensor<i64>, tensor<2xi64>) -> tensor<2x4xi64>
  %out = onnx.Cast(%hot) {to = f32} : (tensor<2x4xi64>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @cast_onehot(
// CHECK-SAME: [[INDICES:%.*]]: tensor<2xi64>, [[VALUES:%.*]]: tensor<2xi64>
// CHECK: [[DEPTH:%.*]] = onnx.Constant dense<4> : tensor<i64>
// CHECK: [[CAST:%.*]] = onnx.Cast([[VALUES]]) {to = f32} : (tensor<2xi64>) -> tensor<2xf32>
// CHECK: [[HOT:%.*]] = "onnx.OneHot"([[INDICES]], [[DEPTH]], [[CAST]]) {axis = -1 : si64} {{.*}} -> tensor<2x4xf32>
// CHECK-NOT: onnx.Cast
// CHECK: return [[HOT]]

func.func @dynamic_depth(%indices: tensor<?x3xi64>, %depth: tensor<i64>, %values: tensor<2xf32>) -> tensor<?x?x3xi32> {
  %hot = "onnx.OneHot"(%indices, %depth, %values) {axis = 1 : si64} : (tensor<?x3xi64>, tensor<i64>, tensor<2xf32>) -> tensor<?x?x3xf32>
  %out = onnx.Cast(%hot) {to = i32} : (tensor<?x?x3xf32>) -> tensor<?x?x3xi32>
  return %out : tensor<?x?x3xi32>
}

// CHECK-LABEL: func.func @dynamic_depth(
// CHECK-SAME: [[INDICES:%.*]]: tensor<?x3xi64>, [[DEPTH:%.*]]: tensor<i64>, [[VALUES:%.*]]: tensor<2xf32>
// CHECK: [[CAST:%.*]] = onnx.Cast([[VALUES]]) {to = i32} : (tensor<2xf32>) -> tensor<2xi32>
// CHECK: [[HOT:%.*]] = "onnx.OneHot"([[INDICES]], [[DEPTH]], [[CAST]]) {axis = 1 : si64} {{.*}} -> tensor<?x?x3xi32>
// CHECK-NOT: onnx.Cast
// CHECK: return [[HOT]]

func.func @constant_values(%indices: tensor<i64>) -> tensor<4xf32> {
  %depth = onnx.Constant dense<4> : tensor<i64>
  %values = onnx.Constant dense<[2, 7]> : tensor<2xi64>
  %hot = "onnx.OneHot"(%indices, %depth, %values) {axis = 0 : si64} : (tensor<i64>, tensor<i64>, tensor<2xi64>) -> tensor<4xi64>
  %out = onnx.Cast(%hot) {to = f32} : (tensor<4xi64>) -> tensor<4xf32>
  return %out : tensor<4xf32>
}

// CHECK-LABEL: func.func @constant_values(
// CHECK: [[VALUES:%.*]] = onnx.Constant dense<[2, 7]> : tensor<2xi64>
// CHECK: [[CAST:%.*]] = onnx.Cast([[VALUES]]) {to = f32} : (tensor<2xi64>) -> tensor<2xf32>
// CHECK: [[HOT:%.*]] = "onnx.OneHot"({{.*}}, [[CAST]]) {axis = 0 : si64} {{.*}} -> tensor<4xf32>
// CHECK-NOT: onnx.Cast
// CHECK: return [[HOT]]

// Keep shared OneHot outputs to avoid duplicating the expansion.
func.func @shared_onehot(%indices: tensor<2xi64>, %values: tensor<2xi64>) -> (tensor<2x4xi64>, tensor<2x4xf32>) {
  %depth = onnx.Constant dense<4> : tensor<i64>
  %hot = "onnx.OneHot"(%indices, %depth, %values) {axis = -1 : si64} : (tensor<2xi64>, tensor<i64>, tensor<2xi64>) -> tensor<2x4xi64>
  %out = onnx.Cast(%hot) {to = f32} : (tensor<2x4xi64>) -> tensor<2x4xf32>
  return %hot, %out : tensor<2x4xi64>, tensor<2x4xf32>
}

// CHECK-LABEL: func.func @shared_onehot(
// CHECK: [[HOT:%.*]] = "onnx.OneHot"{{.*}} -> tensor<2x4xi64>
// CHECK: [[CAST:%.*]] = onnx.Cast([[HOT]]) {to = f32} {{.*}} -> tensor<2x4xf32>
// CHECK: return [[HOT]], [[CAST]]

// Cast supports float8, but OneHot cannot produce that element type.
func.func @unsupported_output_type(%indices: tensor<2xi64>, %values: tensor<2xf32>) -> tensor<2x4xf8E4M3FN> {
  %depth = onnx.Constant dense<4> : tensor<i64>
  %hot = "onnx.OneHot"(%indices, %depth, %values) {axis = -1 : si64} : (tensor<2xi64>, tensor<i64>, tensor<2xf32>) -> tensor<2x4xf32>
  %out = onnx.Cast(%hot) {to = f8E4M3FN} : (tensor<2x4xf32>) -> tensor<2x4xf8E4M3FN>
  return %out : tensor<2x4xf8E4M3FN>
}

// CHECK-LABEL: func.func @unsupported_output_type(
// CHECK: [[HOT:%.*]] = "onnx.OneHot"{{.*}} -> tensor<2x4xf32>
// CHECK: [[CAST:%.*]] = onnx.Cast([[HOT]]) {{.*}}to = f8E4M3FN{{.*}} -> tensor<2x4xf8E4M3FN>
// CHECK: return [[CAST]]
