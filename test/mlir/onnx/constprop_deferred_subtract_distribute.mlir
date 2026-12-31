// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --constprop-onnx %s | FileCheck %s

func.func @scale_after_subtract(%x: tensor<2xf32>) -> tensor<2xf32> {
  %bias = "onnx.InitializerSource"() {kind = "onnx_model", name = "bias", path = "unused.onnx", scope = []} : () -> tensor<2xf32>
  %scale = "onnx.InitializerSource"() {kind = "onnx_model", name = "scale", path = "unused.onnx", scope = []} : () -> tensor<f32>
  %diff = "onnx.Sub"(%x, %bias) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %y = "onnx.Mul"(%diff, %scale) : (tensor<2xf32>, tensor<f32>) -> tensor<2xf32>
  return %y : tensor<2xf32>
}

// CHECK-LABEL: func.func @scale_after_subtract
// CHECK-SAME: (%[[X:[^:]+]]:
// CHECK-DAG: %[[BIAS:[^ ]+]] = "onnx.InitializerSource"() {{.*}}name = "bias"
// CHECK-DAG: %[[SCALE:[^ ]+]] = "onnx.InitializerSource"() {{.*}}name = "scale"
// CHECK: %[[SCALED:[^ ]+]] = "onnx.Mul"(%[[X]], %[[SCALE]])
// CHECK: %[[OFFSET:[^ ]+]] = "onnx.DeferredFoldable"(%[[SCALE]], %[[BIAS]])
// CHECK: ^bb0(%[[S:[^:]+]]: tensor<f32>, %[[B:[^:]+]]: tensor<2xf32>):
// CHECK: %[[NEG:[^ ]+]] = "onnx.Neg"(%[[B]])
// CHECK: %[[OFFSET_VALUE:[^ ]+]] = "onnx.Mul"(%[[S]], %[[NEG]])
// CHECK: onnx.Yield %[[OFFSET_VALUE]]
// CHECK: %[[RESULT:[0-9]+]] = "onnx.Add"(%[[SCALED]], %[[OFFSET]])
// CHECK: return %[[RESULT]]
