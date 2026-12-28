// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --canonicalize %s | FileCheck %s
// RUN: onnx-mlir-opt --pass-pipeline='builtin.module(func.func(canonicalize{top-down=false}))' %s | FileCheck %s

func.func @fold_identity(%x: tensor<2xf32>) -> tensor<2xf32> {
  %p = "onnx.Relu"(%x) : (tensor<2xf32>) -> tensor<2xf32>
  %out = "onnx.Identity"(%p) {ResultNames = ["output"]} : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// CHECK-LABEL: func.func @fold_identity
// CHECK: %[[OUT:.*]] = "onnx.Relu"{{.*}}ResultNames = ["output"]
// CHECK-NEXT: return %[[OUT]]
