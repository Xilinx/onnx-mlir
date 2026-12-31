// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --onnx-hybrid-transform %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="max-num-rewrites-offset=1 max-num-rewrites-multiplier=0" %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="shape-inference=false canonicalization=false constant-propagation=false recomposition=false" %s -o %t
// RUN: FileCheck %s --check-prefix=DECOMPOSE < %t
// RUN: onnx-mlir-opt --onnx-hybrid-transform="constant-propagation=false" %t | FileCheck %s --check-prefix=INFER
// RUN: onnx-mlir-opt --shape-inference %t | FileCheck %s --check-prefix=INFER

// Formation exposes the foldable Neg to Add reassociation. The reassociated
// Add also belongs in the deferred expression.
func.func @reassociate(%input: tensor<2xf32>) -> tensor<2xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "/not/read.onnx", scope = []} : () -> tensor<2xf32>
  %neg = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %bias = onnx.Constant dense<2.0> : tensor<2xf32>
  %sum = "onnx.Add"(%neg, %input) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %out = "onnx.Add"(%sum, %bias) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// CHECK-LABEL: func.func @reassociate(
// CHECK-SAME: %[[INPUT:[^: ]+]]:
// CHECK: %[[EXPR:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[NEG:[^ ]+]] = "onnx.Neg"
// CHECK: %[[BIAS_SUM:[^ ]+]] = "onnx.Add"(%[[NEG]],
// CHECK: onnx.Yield %[[BIAS_SUM]]
// CHECK: %[[OUT:[^ ]+]] = "onnx.Add"(%[[INPUT]], %[[EXPR]])
// CHECK: return %[[OUT]]

// A pre-existing deferred body retains even Add of two literal constants.
func.func @preserve_body() -> tensor<2xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "/not/read.onnx", scope = []} : () -> tensor<2xf32>
  %out = "onnx.DeferredFoldable"(%source) ({
  ^bb0(%weight: tensor<2xf32>):
    %one = onnx.Constant dense<1.0> : tensor<2xf32>
    %two = onnx.Constant dense<2.0> : tensor<2xf32>
    %bias = "onnx.Add"(%one, %two) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %sum = "onnx.Add"(%weight, %bias) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    onnx.Yield %sum : tensor<2xf32>
  }) : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// CHECK-LABEL: func.func @preserve_body()
// CHECK: "onnx.DeferredFoldable"
// CHECK: %[[ONE:[^ ]+]] = onnx.Constant dense<1.000000e+00>
// CHECK: %[[TWO:[^ ]+]] = onnx.Constant dense<2.000000e+00>
// CHECK: %[[BIAS:[^ ]+]] = "onnx.Add"(%[[ONE]], %[[TWO]])
// CHECK: %[[SUM:[^ ]+]] = "onnx.Add"({{[^,]+}}, %[[BIAS]])
// CHECK: onnx.Yield %[[SUM]]

// Decomposition can capture an unranked Transpose. Shape inference must
// propagate its shape through the yield to the MatMul input.
func.func @infer_captured_transpose(%input: tensor<1x3xf32>) -> tensor<1x2xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "w", path = "/not/read.onnx", scope = []} : () -> tensor<2x3xf32>
  %rhs = "onnx.Transpose"(%w) {perm = [1, 0]} : (tensor<2x3xf32>) -> tensor<*xf32>
  %out = "onnx.MatMul"(%input, %rhs) : (tensor<1x3xf32>, tensor<*xf32>) -> tensor<1x2xf32>
  return %out : tensor<1x2xf32>
}

// DECOMPOSE-LABEL: func.func @infer_captured_transpose(
// DECOMPOSE: %[[W:[^ ]+]] = "onnx.InitializerSource"
// DECOMPOSE: %[[RHS:[^ ]+]] = "onnx.DeferredFoldable"(%[[W]])
// DECOMPOSE: "onnx.Transpose"
// DECOMPOSE: onnx.Yield {{.*}} : tensor<*xf32>
// DECOMPOSE: "onnx.MatMul"({{[^,]+}}, %[[RHS]])

// INFER-LABEL: func.func @infer_captured_transpose(
// INFER: %[[RHS:[^ ]+]] = "onnx.DeferredFoldable"
// INFER: "onnx.MatMul"({{[^,]+}}, %[[RHS]])
// INFER-SAME: tensor<3x2xf32>

// The shape is a captured literal. Inference needs its values, while the
// initializer supplying the data can remain unread.
func.func @infer_captured_reshape(%x: tensor<1x3xf32>) -> tensor<1x2xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "w", path = "/not/read.onnx", scope = []} : () -> tensor<6xf32>
  %shape = onnx.Constant dense<[3, 2]> : tensor<2xi64>
  %rhs = "onnx.Reshape"(%w, %shape) {allowzero = 0 : si64} : (tensor<6xf32>, tensor<2xi64>) -> tensor<*xf32>
  %out = "onnx.MatMul"(%x, %rhs) : (tensor<1x3xf32>, tensor<*xf32>) -> tensor<1x2xf32>
  return %out : tensor<1x2xf32>
}

// DECOMPOSE-LABEL: func.func @infer_captured_reshape(
// DECOMPOSE: %[[SHAPE:[^ ]+]] = onnx.Constant dense<[3, 2]>
// DECOMPOSE: "onnx.DeferredFoldable"({{[^,]+}}, %[[SHAPE]])
// DECOMPOSE: "onnx.Reshape"
// DECOMPOSE: onnx.Yield {{.*}} : tensor<*xf32>

// INFER-LABEL: func.func @infer_captured_reshape(
// INFER: %[[RHS:[^ ]+]] = "onnx.DeferredFoldable"
// INFER: "onnx.MatMul"({{[^,]+}}, %[[RHS]])
// INFER-SAME: tensor<3x2xf32>
