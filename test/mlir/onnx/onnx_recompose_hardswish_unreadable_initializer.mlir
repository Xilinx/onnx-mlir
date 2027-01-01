// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: %python -c "import pathlib,sys; print(pathlib.Path(sys.argv[1]).read_text().replace('@DATA@', pathlib.Path(sys.argv[2]).resolve().as_posix()))" %s %t.missing > %t.mlir
// RUN: onnx-mlir-opt --recompose-onnx --verify-diagnostics %t.mlir | FileCheck %s --check-prefix=PROBE
// RUN: not onnx-mlir-opt --onnx-materialize-initializer-sources %t.mlir 2>&1 | FileCheck %s --check-prefix=REQUIRED

func.func @unreadable_coefficient(%x: tensor<8xf32>) -> tensor<8xf32> {
  %offset = "onnx.InitializerSource"() {kind = "external_data", name = "offset", length = 4 : i64, offset = 0 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %zero = onnx.Constant dense<0.0> : tensor<f32>
  %six = onnx.Constant dense<6.0> : tensor<f32>
  %shifted = "onnx.Add"(%x, %offset) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %clipped = "onnx.Clip"(%shifted, %zero, %six) : (tensor<8xf32>, tensor<f32>, tensor<f32>) -> tensor<8xf32>
  %scaled = "onnx.Div"(%clipped, %six) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %result = "onnx.Mul"(%x, %scaled) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %result : tensor<8xf32>
}

// PROBE-LABEL: func.func @unreadable_coefficient
// PROBE: %[[OFFSET:[^ ]+]] = "onnx.InitializerSource"
// PROBE: "onnx.Add"(%arg0, %[[OFFSET]])
// PROBE: %[[RESULT:[^ ]+]] = "onnx.Mul"
// PROBE: return %[[RESULT]]

// REQUIRED: error: cannot read initializer source
