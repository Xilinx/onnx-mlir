// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --split-group-conv %s | FileCheck %s --check-prefix=CONV

module {
  func.func @test_split_group_conv(%arg0: tensor<1x16x32x32xf32>) -> tensor<1x16x32x32xf32> {
    %input_scale = onnx.Constant dense<5.000000e-02> : tensor<f32>
    %input_zp = onnx.Constant dense<128> : tensor<ui8>

    %weight_quantized = onnx.Constant {value = dense<1> : tensor<16x4x3x3xui8>} : tensor<16x4x3x3x!quant.uniform<u8:f32, 0.019999999552965164>>

    %bias_quantized = onnx.Constant {value = dense<1> : tensor<16xi32>} : tensor<16x!quant.uniform<u32:f32, 0.0010000000474974513>>

    %output_scale = onnx.Constant dense<1.000000e-01> : tensor<f32>

    %quantized_input = "onnx.QuantizeLinear"(%arg0, %input_scale, %input_zp) {
      axis = 1 : si64,
      block_size = 0 : si64,
      output_dtype = 0 : si64,
      saturate = 1 : si64
    } : (tensor<1x16x32x32xf32>, tensor<f32>, tensor<ui8>) -> tensor<1x16x32x32x!quant.uniform<u8:f32, 0.05000000074505806:128>>

    %conv = "onnx.Conv"(%quantized_input, %weight_quantized, %bias_quantized) {
      ResultNames = ["convolved"],
      auto_pad = "NOTSET",
      group = 4 : si64,
      kernel_shape = [3, 3],
      pads = [1, 1, 1, 1],
      strides = [1, 1]
    } : (tensor<1x16x32x32x!quant.uniform<u8:f32, 0.05000000074505806:128>>,
         tensor<16x4x3x3x!quant.uniform<u8:f32, 0.019999999552965164>>,
         tensor<16x!quant.uniform<u32:f32, 0.0010000000474974513>>) ->
        tensor<1x16x32x32x!quant.uniform<u8:f32, 0.10000000149011612:128>>

    %output = "onnx.DequantizeLinear"(%conv, %output_scale, %input_zp) {
      axis = 1 : si64,
      block_size = 0 : si64
    } : (tensor<1x16x32x32x!quant.uniform<u8:f32, 0.10000000149011612:128>>,
         tensor<f32>, tensor<ui8>) -> tensor<1x16x32x32xf32>

    return %output : tensor<1x16x32x32xf32>
  }
}

// CONV-LABEL: func.func @test_split_group_conv
// CONV-NOT: ResultNames
// CONV: %[[COMBINED:.*]] = "onnx.Concat"{{.*}}ResultNames = ["convolved"]
// CONV: "onnx.DequantizeLinear"(%[[COMBINED]],
