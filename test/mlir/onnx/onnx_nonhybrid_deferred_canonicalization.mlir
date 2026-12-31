// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --constprop-onnx --shape-inference --canonicalize-with-rn --qdq-canonicalize --canonicalize-elementwise-operand-ranks --xfe-onnx-opset-verifier="verify-equal-elementwise-operand-ranks=true" %s | FileCheck %s
// RUN: onnx-mlir-opt --canonicalize-with-rn %s | FileCheck %s --check-prefix=CANON

// The later canonicalizer leaves the Identity in the existing deferred body.
// Rank normalization adds a Reshape to the expression used by the runtime Add.
func.func @capture_rank_reshape(%input: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "/not/read.onnx", scope = []} : () -> tensor<4xf32>
  %identity = "onnx.Identity"(%source) : (tensor<4xf32>) -> tensor<4xf32>
  %negative = "onnx.Neg"(%identity) : (tensor<4xf32>) -> tensor<4xf32>
  %out = "onnx.Add"(%input, %negative) : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @capture_rank_reshape(
// CHECK-SAME: %[[INPUT:[^: ]+]]:
// CHECK: %[[EXPR:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[ID:[^ ]+]] = "onnx.Identity"
// CHECK: %[[NEG:[^ ]+]] = "onnx.Neg"(%[[ID]])
// CHECK: %[[RESHAPE:[^ ]+]] = "onnx.Reshape"(%[[NEG]],
// CHECK: onnx.Yield %[[RESHAPE]]
// CHECK-NOT: "onnx.Reshape"
// CHECK: %[[OUT:[^ ]+]] = "onnx.Add"(%[[INPUT]], %[[EXPR]])
// CHECK: return %[[OUT]]

// The rank pass rewrites the outer Add above and leaves the unequal ranks here.
func.func @preserve_inner_ranks() -> tensor<2x4xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "/not/read.onnx", scope = []} : () -> tensor<2x4xf32>
  %bias = onnx.Constant dense<1.0> : tensor<4xf32>
  %expr = "onnx.DeferredFoldable"(%source, %bias) ({
  ^bb0(%weight: tensor<2x4xf32>, %b: tensor<4xf32>):
    %sum = "onnx.Add"(%weight, %b) : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
    onnx.Yield %sum : tensor<2x4xf32>
  }) : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %expr : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @preserve_inner_ranks()
// CHECK: %[[EXPR:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: ^bb0(%[[WEIGHT:[^: ]+]]: tensor<2x4xf32>, %[[BIAS:[^: ]+]]: tensor<4xf32>):
// CHECK-NOT: "onnx.Reshape"
// CHECK: %[[SUM:[^ ]+]] = "onnx.Add"(%[[WEIGHT]], %[[BIAS]])
// CHECK: onnx.Yield %[[SUM]]
// CHECK: return %[[EXPR]]

func.func @preserve_inner_qdq() -> tensor<1x4xi8> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "/not/read.onnx", scope = []} : () -> tensor<1x4xi8>
  %expr = "onnx.DeferredFoldable"(%source) ({
  ^bb0(%weight: tensor<1x4xi8>):
    %scale = onnx.Constant dense<0.5> : tensor<f32>
    %zero = onnx.Constant dense<0> : tensor<i8>
    %dq = "onnx.DequantizeLinear"(%weight, %scale, %zero) {axis = 1 : si64} : (tensor<1x4xi8>, tensor<f32>, tensor<i8>) -> tensor<1x4xf32>
    %q = "onnx.QuantizeLinear"(%dq, %scale, %zero) {axis = 1 : si64} : (tensor<1x4xf32>, tensor<f32>, tensor<i8>) -> tensor<1x4xi8>
    onnx.Yield %q : tensor<1x4xi8>
  }) : (tensor<1x4xi8>) -> tensor<1x4xi8>
  return %expr : tensor<1x4xi8>
}

// CHECK-LABEL: func.func @preserve_inner_qdq()
// CHECK: "onnx.DeferredFoldable"
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK: %[[Q:[^ ]+]] = "onnx.QuantizeLinear"(%[[DQ]],
// CHECK: onnx.Yield %[[Q]]

// The canonicalizer rewrites Flatten to Reshape and captures the new operation.
func.func @capture_canonical_reshape() -> tensor<2x12xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "/not/read.onnx", scope = []} : () -> tensor<2x3x4xf32>
  %out = "onnx.Flatten"(%source) {axis = 1 : si64} : (tensor<2x3x4xf32>) -> tensor<2x12xf32>
  return %out : tensor<2x12xf32>
}

// CANON-LABEL: func.func @capture_canonical_reshape()
// CANON: %[[EXPR:[^ ]+]] = "onnx.DeferredFoldable"
// CANON: %[[RESHAPE:[^ ]+]] = "onnx.Reshape"
// CANON: onnx.Yield %[[RESHAPE]]
// CANON: return %[[EXPR]]
