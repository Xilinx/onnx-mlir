// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --convert-onnx-to-tosa %s | FileCheck %s

func.func @broadcast(%a: tensor<3x1x5x6xf32>, %b: tensor<1x4x6x7xf32>) -> tensor<3x4x5x7xf32> {
  %out = "onnx.MatMul"(%a, %b) {ResultNames = ["broadcast"]} : (tensor<3x1x5x6xf32>, tensor<1x4x6x7xf32>) -> tensor<3x4x5x7xf32>
  return %out : tensor<3x4x5x7xf32>
}
// CHECK-LABEL: func.func @broadcast
// CHECK-NOT: ResultNames
// CHECK: %[[OUT:.*]] = tosa.transpose {{.*}} {ResultNames = ["broadcast"]}
// CHECK-NEXT: return %[[OUT]] : tensor<3x4x5x7xf32>

func.func @rank_two(%a: tensor<5x6xf32>, %b: tensor<6x7xf32>) -> tensor<5x7xf32> {
  %out = "onnx.MatMul"(%a, %b) {ResultNames = ["product"]} : (tensor<5x6xf32>, tensor<6x7xf32>) -> tensor<5x7xf32>
  return %out : tensor<5x7xf32>
}
// CHECK-LABEL: func.func @rank_two
// CHECK-NOT: ResultNames
// CHECK: %[[OUT:.*]] = tosa.reshape {{.*}}ResultNames = ["product"]
// CHECK-NEXT: return %[[OUT]] : tensor<5x7xf32>
