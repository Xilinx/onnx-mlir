// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt %s --constprop-onnx="enable-qdq form-deferred-foldable-expressions" | FileCheck %s
// RUN: onnx-mlir-opt %s --constprop-onnx | FileCheck %s --check-prefixes=CHECK,SEPARATE
// RUN: onnx-mlir-opt %s --onnx-form-deferred-foldable-expressions --constprop-onnx | FileCheck %s
// RUN: onnx-mlir-opt %s --onnx-form-deferred-foldable-expressions --constprop-onnx="enable-qdq" | FileCheck %s
// RUN: onnx-mlir-opt %s --onnx-form-deferred-foldable-expressions | FileCheck %s --check-prefixes=CHECK,SEPARATE

// Start with a retained DQ and extend it with a Transpose. An outer algebraic
// rewrite must see the yielded DQ when deciding whether to commute Add.
func.func @transpose_deferred_dq(%runtime: tensor<2x1xf32>) -> tensor<2x1xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "w", path = "unused.onnx", scope = []} : () -> tensor<1x2xi8>
  %dq = "onnx.DeferredFoldable"(%w) ({
  ^bb0(%data: tensor<1x2xi8>):
    %scale = onnx.Constant dense<0.5> : tensor<f32>
    %zp = onnx.Constant dense<0> : tensor<i8>
    %d = "onnx.DequantizeLinear"(%data, %scale, %zp) : (tensor<1x2xi8>, tensor<f32>, tensor<i8>) -> tensor<1x2xf32>
    onnx.Yield %d : tensor<1x2xf32>
  }) : (tensor<1x2xi8>) -> tensor<1x2xf32>
  %t = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>
  %a = "onnx.Add"(%t, %runtime) : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x1xf32>
  return %a : tensor<2x1xf32>
}

// CHECK-LABEL: func.func @transpose_deferred_dq(
// CHECK-SAME: %[[RUNTIME:[^: ]+]]:
// CHECK: %[[W:.*]] = "onnx.DeferredFoldable"
// CHECK: %[[T:.*]] = "onnx.Transpose"{{.*}} -> tensor<2x1xi8>
// CHECK: %[[DQ:.*]] = "onnx.DequantizeLinear"(%[[T]],
// CHECK: onnx.Yield %[[DQ]]
// CHECK: "onnx.Add"(%[[W]], %[[RUNTIME]])

// Transposing the stored values remaps the quantization axis from 1 to 0.
func.func @transpose_per_axis_dq() -> tensor<2x1xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "w", path = "unused.onnx", scope = []} : () -> tensor<1x2xi8>
  %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32>
  %zp = onnx.Constant dense<0> : tensor<2xi8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zp) {axis = 1 : si64} : (tensor<1x2xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<1x2xf32>
  %t = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>
  return %t : tensor<2x1xf32>
}

// CHECK-LABEL: func.func @transpose_per_axis_dq(
// CHECK-DAG: %[[SCALE:[^ ]+]] = onnx.Constant dense<[5.000000e-01, 2.500000e-01]> : tensor<2xf32>
// CHECK-DAG: %[[ZERO:[^ ]+]] = onnx.Constant dense<0> : tensor<2xi8>
// CHECK-DAG: %[[WEIGHT:[^ ]+]] = "onnx.InitializerSource"
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"(%[[WEIGHT]], %[[SCALE]], %[[ZERO]])
// CHECK: ^bb0(%[[DATA:[^:]+]]: tensor<1x2xi8>, %[[S:[^:]+]]: tensor<2xf32>, %[[Z:[^:]+]]: tensor<2xi8>)
// CHECK: %[[T:[^ ]+]] = "onnx.Transpose"(%[[DATA]]) {perm = [1, 0]}
// CHECK-SAME: -> tensor<2x1xi8>
// CHECK: %[[D:[^ ]+]] = "onnx.DequantizeLinear"(%[[T]], %[[S]], %[[Z]])
// CHECK-SAME: axis = 0 : si64
// CHECK: onnx.Yield %[[D]] : tensor<2x1xf32>
// CHECK: return %[[RESULT]] : tensor<2x1xf32>

// Normalizing deferred DQ leaves ordinary dense QuantizeLinear folding off.
func.func @keep_dense_quantize() -> (tensor<1xf32>, tensor<1xi8>) {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unused.onnx", scope = []} : () -> tensor<1xf32>
  %neg = "onnx.Neg"(%source) : (tensor<1xf32>) -> tensor<1xf32>
  %literal = onnx.Constant dense<1.0> : tensor<1xf32>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %q = "onnx.QuantizeLinear"(%literal, %scale, %zero) {axis = 0 : si64} : (tensor<1xf32>, tensor<f32>, tensor<i8>) -> tensor<1xi8>
  return %neg, %q : tensor<1xf32>, tensor<1xi8>
}

// SEPARATE-LABEL: func.func @keep_dense_quantize()
// SEPARATE: %[[DEFERRED:[^ ]+]] = "onnx.DeferredFoldable"
// SEPARATE: %[[QUANTIZED:[^ ]+]] = "onnx.QuantizeLinear"
// SEPARATE: return %[[DEFERRED]], %[[QUANTIZED]]

// Body normalization neither moves a top-level DQ nor enables its folding.
func.func @keep_dense_dequantize_before_transpose() -> tensor<2x1xf32> {
  %codes = onnx.Constant dense<[[1, 2]]> : tensor<1x2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%codes, %scale, %zero) {axis = 1 : si64} : (tensor<1x2xi8>, tensor<f32>, tensor<i8>) -> tensor<1x2xf32>
  %out = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>
  return %out : tensor<2x1xf32>
}

// SEPARATE-LABEL: func.func @keep_dense_dequantize_before_transpose()
// SEPARATE: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// SEPARATE: %[[OUT:[^ ]+]] = "onnx.Transpose"(%[[DQ]])
// SEPARATE: return %[[OUT]]

// A pre-existing body stays opaque when the pass has no reason to extend it.
func.func @existing_body_stays_opaque() -> tensor<2x1xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "w", path = "unused.onnx", scope = []} : () -> tensor<1x2xi8>
  %value = "onnx.DeferredFoldable"(%w) ({
  ^bb0(%data: tensor<1x2xi8>):
    %scale = onnx.Constant dense<0.5> : tensor<f32>
    %zero = onnx.Constant dense<0> : tensor<i8>
    %dq = "onnx.DequantizeLinear"(%data, %scale, %zero) : (tensor<1x2xi8>, tensor<f32>, tensor<i8>) -> tensor<1x2xf32>
    %view = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>
    onnx.Yield %view : tensor<2x1xf32>
  }) : (tensor<1x2xi8>) -> tensor<2x1xf32>
  return %value : tensor<2x1xf32>
}

// CHECK-LABEL: func.func @existing_body_stays_opaque(
// CHECK: %[[VALUE:.*]] = "onnx.DeferredFoldable"
// CHECK: %[[DQ:.*]] = "onnx.DequantizeLinear"
// CHECK: %[[VIEW:.*]] = "onnx.Transpose"(%[[DQ]])
// CHECK: onnx.Yield %[[VIEW]]
// CHECK: return %[[VALUE]]
