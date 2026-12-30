// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt %s --constprop-onnx=enable-qdq --onnx-const-prop-max-tile-fold-size=16 | FileCheck %s --check-prefix=FOLD
// RUN: onnx-mlir-opt %s --constprop-onnx=enable-qdq --onnx-const-prop-max-tile-fold-size=15 | FileCheck %s --check-prefix=KEEP

// The fold size is measured on the 16 stored i8 elements.
func.func @tile_dequantized_constant() -> tensor<16xf32> {
  %codes = onnx.Constant dense<2> : tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %repeats = onnx.Constant dense<8> : tensor<1xi64>
  %dq = "onnx.DequantizeLinear"(%codes, %scale, %zero) : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %tile = "onnx.Tile"(%dq, %repeats) : (tensor<2xf32>, tensor<1xi64>) -> tensor<16xf32>
  return %tile : tensor<16xf32>
}

// FOLD-LABEL: func.func @tile_dequantized_constant
// FOLD: %[[CODES:[^ ]+]] = onnx.Constant dense<2> : tensor<16xi8>
// FOLD: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[CODES]],
// FOLD: return %[[DQ]]

// KEEP-LABEL: func.func @tile_dequantized_constant
// KEEP: %[[TILE:[^ ]+]] = "onnx.Tile"
// KEEP-SAME: (tensor<2xi8>, tensor<1xi64>) -> tensor<16xi8>
// KEEP: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[TILE]],
// KEEP: return %[[DQ]]
