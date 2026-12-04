// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --shape-inference %s | FileCheck %s --check-prefix=INFER
// RUN: onnx-mlir-opt --simplify-shape-related-ops-onnx %s | FileCheck %s --check-prefix=SIMPLIFY

func.func @shape_inference_fold(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %p = "onnx.Relu"(%x) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %start = onnx.Constant dense<[0]> : tensor<1xi64>
  %end = onnx.Constant dense<[2]> : tensor<1xi64>
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %steps = onnx.Constant dense<[1]> : tensor<1xi64>
  %s = "onnx.Slice"(%p, %start, %end, %axes, %steps) {ResultNames = ["slice"]} : (tensor<2x3xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2x3xf32>
  return %s : tensor<2x3xf32>
}
// INFER-LABEL: func.func @shape_inference_fold
// INFER: %[[RESULT:.+]] = "onnx.Relu"{{.*}}ResultNames = ["slice"]
// INFER-NEXT: return %[[RESULT]]

func.func @shape(%arg0: tensor<?x3xf32>) -> tensor<2xi64> {
  %shape = "onnx.Shape"(%arg0) {ResultNames = ["input_shape"]} : (tensor<?x3xf32>) -> tensor<2xi64>
  return %shape : tensor<2xi64>
}
// SIMPLIFY-LABEL: func.func @shape
// SIMPLIFY: %[[RESULT:.+]] = "onnx.Concat"{{.*}}ResultNames = ["input_shape"]
// SIMPLIFY-NEXT: return %[[RESULT]]

func.func @nested_canonicalizer(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %p = "onnx.Relu"(%x) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Identity"(%p) {ResultNames = ["output"]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}
// SIMPLIFY-LABEL: func.func @nested_canonicalizer
// SIMPLIFY: %[[RESULT:.+]] = "onnx.Relu"{{.*}}ResultNames = ["output"]
// SIMPLIFY-NEXT: return %[[RESULT]]
