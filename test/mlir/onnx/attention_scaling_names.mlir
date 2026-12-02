// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --canonicalize %s | FileCheck %s
// CHECK-LABEL: @scaled_query
// CHECK: "onnx.Div"{{.*}}ResultNames = {{\[\[}}""]]
// CHECK: "onnx.Div"{{.*}}ResultNames = {{\[\[}}""]]
// CHECK: "onnx.Gemm"{{.*}}ResultNames = {{\[\[}}""]]
// CHECK: "onnx.Reshape"{{.*}}ResultNames = {{\[\[}}""]]
// CHECK: "onnx.Transpose"{{.*}}ResultNames = {{\[\[}}""]]
// CHECK: "onnx.MatMul"{{.*}}ResultNames = {{\[\[\[}}"score_a"], ["score_b"]]]
  func.func @scaled_query(%x: tensor<3x2xf32>, %k: tensor<1x3x1xf32>) -> tensor<1x2x1xf32> {
    %weight = onnx.Constant dense<2.0> : tensor<2x2xf32>
    %bias = onnx.Constant dense<4.0> : tensor<2xf32>
    %q = "onnx.Gemm"(%x,%weight,%bias) {alpha=1.0:f32, beta=1.0:f32, transA=0:si64, transB=0:si64, ResultNames=["q_projection"]} : (tensor<3x2xf32>,tensor<2x2xf32>,tensor<2xf32>) -> tensor<3x2xf32>
    %shape = onnx.Constant dense<[1,3,2]> : tensor<3xi64>
    %qv = "onnx.Reshape"(%q,%shape) {ResultNames=["q_view"]} : (tensor<3x2xf32>,tensor<3xi64>) -> tensor<1x3x2xf32>
    %qt = "onnx.Transpose"(%qv) {perm=[0,2,1], ResultNames=["q_transpose"]} : (tensor<1x3x2xf32>) -> tensor<1x2x3xf32>
    %raw = "onnx.MatMul"(%qt,%k) {ResultNames=["raw_product"]} : (tensor<1x2x3xf32>,tensor<1x3x1xf32>) -> tensor<1x2x1xf32>
    %factor = onnx.Constant dense<2.0> : tensor<f32>
    %scaled = "onnx.Div"(%raw,%factor) {ResultNames=[[["score_a"], ["score_b"]]]} : (tensor<1x2x1xf32>,tensor<f32>) -> tensor<1x2x1xf32>
    return %scaled : tensor<1x2x1xf32>
  }

// CHECK-LABEL: @unit_scale
// CHECK: "onnx.Gemm"{{.*}}ResultNames = ["q_projection"]
// CHECK: "onnx.Reshape"{{.*}}ResultNames = ["q_view"]
// CHECK: "onnx.Transpose"{{.*}}ResultNames = ["q_transpose"]
// CHECK: "onnx.MatMul"{{.*}}ResultNames = ["raw_product"]
  func.func @unit_scale(%x: tensor<3x2xf32>, %k: tensor<1x3x1xf32>) -> tensor<1x2x1xf32> {
    %weight = onnx.Constant dense<2.0> : tensor<2x2xf32>
    %bias = onnx.Constant dense<4.0> : tensor<2xf32>
    %q = "onnx.Gemm"(%x,%weight,%bias) {alpha=1.0:f32, beta=1.0:f32, transA=0:si64, transB=0:si64, ResultNames=["q_projection"]} : (tensor<3x2xf32>,tensor<2x2xf32>,tensor<2xf32>) -> tensor<3x2xf32>
    %shape = onnx.Constant dense<[1,3,2]> : tensor<3xi64>
    %qv = "onnx.Reshape"(%q,%shape) {ResultNames=["q_view"]} : (tensor<3x2xf32>,tensor<3xi64>) -> tensor<1x3x2xf32>
    %qt = "onnx.Transpose"(%qv) {perm=[0,2,1], ResultNames=["q_transpose"]} : (tensor<1x3x2xf32>) -> tensor<1x2x3xf32>
    %raw = "onnx.MatMul"(%qt,%k) {ResultNames=["raw_product"]} : (tensor<1x2x3xf32>,tensor<1x3x1xf32>) -> tensor<1x2x1xf32>
    %factor = onnx.Constant dense<1.0> : tensor<f32>
    %scaled = "onnx.Div"(%raw,%factor) {ResultNames=[[["score_a"], ["score_b"]]]} : (tensor<1x2x1xf32>,tensor<f32>) -> tensor<1x2x1xf32>
    return %scaled : tensor<1x2x1xf32>
  }

// Use a rank-three RHS projection to keep MatMul + Add distinct from Gemm.
// The function also returns the original coefficient shared with its caller.
// CHECK-LABEL: @scaled_rhs
// CHECK-DAG: %[[W:.*]] = onnx.Constant {ResultNames = ["original_w"]}
// CHECK-DAG: %[[B:.*]] = onnx.Constant {ResultNames = ["original_b"]}
// CHECK: "onnx.MatMul"{{.*}}ResultNames = {{\[\[}}""]]
// CHECK: "onnx.Add"{{.*}}ResultNames = {{\[\[}}""]]
// CHECK: %[[M:.*]] = "onnx.MatMul"{{.*}}ResultNames = ["scaled"]
// CHECK: return %[[M]], %[[W]], %[[B]]
func.func @scaled_rhs(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2x2xf32>, tensor<2xf32>) {
  %w = "onnx.Constant"() {ResultNames=["original_w"], value=dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames=["original_b"], value=dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x,%w) {ResultNames=["projection"]} : (tensor<1x3x2xf32>,tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p,%b) {ResultNames=["key"]} : (tensor<1x3x2xf32>,tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs,%k) {ResultNames=["product"]} : (tensor<1x1x3xf32>,tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = onnx.Constant dense<0.5> : tensor<f32>
  %scaled = "onnx.Mul"(%raw,%factor) {ResultNames=["scaled"]} : (tensor<1x1x2xf32>,tensor<f32>) -> tensor<1x1x2xf32>
  return %scaled,%w,%b : tensor<1x1x2xf32>,tensor<2x2xf32>,tensor<2xf32>
}
