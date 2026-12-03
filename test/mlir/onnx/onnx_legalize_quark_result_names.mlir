// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --legalize-quark-quantized-ops %s | FileCheck %s --check-prefix=CAST

func.func @quark_cast(%x: tensor<2xbf16>) -> tensor<2xi1> {
  %wide = "onnx.Cast"(%x) {to = f32} : (tensor<2xbf16>) -> tensor<2xf32>
  %out = "onnx.Cast"(%wide) {ResultNames = ["mask"], to = i1} : (tensor<2xf32>) -> tensor<2xi1>
  return %out : tensor<2xi1>
}
// CAST-LABEL: func.func @quark_cast
// CAST: %[[MASK:.*]] = "onnx.Cast"(%arg0) {ResultNames = ["mask"], {{.*}}to = i1}
// CAST-NEXT: return %[[MASK]]
