// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt %s -split-input-file -verify-diagnostics

// -----

func.func @mod(%arg0: tensor<*xf32>, %arg1: tensor<*xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{fmod must be 1 when the input type is floating point}}
  %0 = "onnx.Mod"(%arg0, %arg1) {fmod = 0 : si64} : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @test_depth_to_space_default(%arg0 : tensor<1x256x8x16xf32>) -> tensor<1x16x32x64xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{The input tensor depth must be divisible by the (blocksize * blocksize)}}
  %0 = "onnx.DepthToSpace"(%arg0) {blocksize = 7 : si64} : (tensor<1x256x8x16xf32>) -> tensor<1x16x32x64xf32>
  "onnx.Return"(%0) : (tensor<1x16x32x64xf32>) -> ()
}

// -----

func.func @test_argmax_verifier_1(%arg0 : tensor<5x5x1x32xf32>) -> tensor<*xi64> {
  // expected-error @+1 {{onnx.ArgMax: 'axis' value is 4, accepted range is [-4, 3]}}
  %1 = "onnx.ArgMax"(%arg0) { axis = 4 : si64} : (tensor<5x5x1x32xf32>)  -> tensor<*xi64>
  "onnx.Return"(%1) : (tensor<*xi64>) -> ()
}

// -----

func.func @test_argmin_verifier_1(%arg0 : tensor<5x5x1x32xf32>) -> tensor<*xi64> {
  // expected-error @+1 {{onnx.ArgMin: 'axis' value is 4, accepted range is [-4, 3]}}
  %1 = "onnx.ArgMin"(%arg0) { axis = 4 : si64} : (tensor<5x5x1x32xf32>)  -> tensor<*xi64>
  "onnx.Return"(%1) : (tensor<*xi64>) -> ()
}

// -----

func.func @test_compress_verifier_1(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<5x5x1x32xi1>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.Compress: 'axis' value is 4, accepted range is [-4, 3]}}
  %1 = "onnx.Compress"(%arg0, %arg1) { axis = 4 : si64} : (tensor<5x5x1x32xf32>, tensor<5x5x1x32xi1>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_concat_verifier_1(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<5x5x3x32xf32>, %arg2 : tensor<5x5x5x32xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.Concat: 'axis' value is 4, accepted range is [-4, 3]}}
  %1 = "onnx.Concat"(%arg0, %arg1, %arg2) { axis = 4 : si64} : (tensor<5x5x1x32xf32>, tensor<5x5x3x32xf32>, tensor<5x5x5x32xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_concat_verifier_2(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<5x5x3x32xf32>, %arg2 : tensor<5x5x32xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.Concat: operand '<block argument> of type 'tensor<5x5x32xf32>' at index: 2' has rank 3, rank should be 4}}
  %1 = "onnx.Concat"(%arg0, %arg1, %arg2) {axis = 2 : si64} : (tensor<5x5x1x32xf32>, tensor<5x5x3x32xf32>, tensor<5x5x32xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_concat_verifier_3(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<5x5x3x32xf32>, %arg2 : tensor<5x5x5x32xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.Concat: operand '<block argument> of type 'tensor<5x5x3x32xf32>' at index: 1' has dimension at index 2 with value 3, value should be 1}}
  %1 = "onnx.Concat"(%arg0, %arg1, %arg2) {axis = 1 : si64} : (tensor<5x5x1x32xf32>, tensor<5x5x3x32xf32>, tensor<5x5x5x32xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_concat_from_sequence_verifier_1(%arg0 : !onnx.Seq<tensor<5x5x1x32xf32>>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ConcatFromSequence: 'axis' value is 4, accepted range is [-4, 3]}}
  %1 = "onnx.ConcatFromSequence"(%arg0) {axis = 4 : si64} : (!onnx.Seq<tensor<5x5x1x32xf32>>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_concat_from_sequence_verifier_2(%arg0 : !onnx.Seq<tensor<5x5x1x32xf32>>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ConcatFromSequence: 'axis' value is -6, accepted range is [-5, 4]}}
  %1 = "onnx.ConcatFromSequence"(%arg0) {axis = -6 : si64, new_axis = 1 : si64} : (!onnx.Seq<tensor<5x5x1x32xf32>>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_expand_verifier_static_mismatch(%arg0 : tensor<8xf32>) -> tensor<*xf32> {
  %shape = onnx.Constant dense<[16]> : tensor<1xi64>
  // expected-error @+1 {{onnx.Expand: input dimension 8 at index 0 is incompatible with target shape dimension 16 at index 0: two corresponding dimensions must have the same value, or one of them is equal to 1}}
  %0 = "onnx.Expand"(%arg0, %shape) : (tensor<8xf32>, tensor<1xi64>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_expand_verifier_negative_shape(%arg0 : tensor<8xf32>) -> tensor<*xf32> {
  %shape = onnx.Constant dense<[-1]> : tensor<1xi64>
  // expected-error @+1 {{onnx.Expand: shape dimension -1 at index 0 is negative}}
  %0 = "onnx.Expand"(%arg0, %shape) : (tensor<8xf32>, tensor<1xi64>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_expand_verifier_negative_shape_multidim(%arg0 : tensor<2x8xf32>) -> tensor<*xf32> {
  %shape = onnx.Constant dense<[3, -2]> : tensor<2xi64>
  // expected-error @+1 {{onnx.Expand: shape dimension -2 at index 1 is negative}}
  %0 = "onnx.Expand"(%arg0, %shape) : (tensor<2x8xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_expand_verifier_target_one_is_legal(%arg0 : tensor<2x1x6x5xf32>) -> tensor<2x3x6x5xf32> {
  %shape = onnx.Constant dense<[1, 3, 6, 1]> : tensor<4xi64>
  %0 = "onnx.Expand"(%arg0, %shape) : (tensor<2x1x6x5xf32>, tensor<4xi64>) -> tensor<2x3x6x5xf32>
  "onnx.Return"(%0) : (tensor<2x3x6x5xf32>) -> ()
}

// -----

func.func @test_dim_verifier_1(%arg0 : tensor<*xf32>) -> tensor<i64> {
  // expected-error @+1 {{input must have shape and rank}}
  %1 = "onnx.Dim"(%arg0) {axis = 0 : si64} : (tensor<*xf32>)  -> tensor<i64>
  "onnx.Return"(%1) : (tensor<i64>) -> ()
}

// -----

func.func @test_dim_verifier_2(%arg0 : tensor<5x5xf32>) -> tensor<i64> {
  // expected-error @+1 {{'onnx.Dim' op attribute "axis" value is -1, accepted range is [0, 1].}}
  %1 = "onnx.Dim"(%arg0) {axis = -1 : si64} : (tensor<5x5xf32>)  -> tensor<i64>
  "onnx.Return"(%1) : (tensor<i64>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_1(%arg0 : tensor<5x5x1xi32>, %arg1 : tensor<3xf32>, %arg2 : tensor<3xi32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.DequantizeLinear: 'axis' value is 3, accepted range is [-3, 2]}}
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %arg2) {axis = 3 : si64} : (tensor<5x5x1xi32>, tensor<3xf32>, tensor<3xi32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_2(%arg0 : tensor<5x5x1xi32>, %arg1 : tensor<?xf32>, %arg2 : tensor<3xi32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.DequantizeLinear' op x_scale and x_zero_point 1-D tensor length must match the input axis dim size}}
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %arg2) {} : (tensor<5x5x1xi32>, tensor<?xf32>, tensor<3xi32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// We should not get any error for scalar values with different ranks.
func.func @test_scalar_with_different_rank(%arg0 : tensor<5x5x1xi32>) -> tensor<5x5x1xf32> {
  %0 = "onnx.Constant"(){ value = dense<1> : tensor<i32>} : () -> tensor<i32>
  %1 = "onnx.Constant"(){ value = dense<2.0> : tensor<1xf32> } : () -> tensor<1xf32>
  %2 = "onnx.DequantizeLinear"(%arg0, %1, %0) {} : (tensor<5x5x1xi32>, tensor<1xf32>, tensor<i32>)  -> tensor<5x5x1xf32>
  "onnx.Return"(%2) : (tensor<5x5x1xf32>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_3(%arg0 : tensor<5x5x1xi32>, %arg1 : tensor<3xf32>, %arg2 : tensor<3xi32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.DequantizeLinear' op x_scale and x_zero_point 1-D tensor length must match the input axis dim size}}
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %arg2) {} : (tensor<5x5x1xi32>, tensor<3xf32>, tensor<3xi32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_4(%arg0 : tensor<5x5x1xi32>, %arg1 : tensor<5xf32>, %arg2 : tensor<3xi32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.DequantizeLinear' op x_zero_point must have the same shape as x_scale}}
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %arg2) {} : (tensor<5x5x1xi32>, tensor<5xf32>, tensor<3xi32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_5(%arg0 : tensor<5x5x1xi32>, %arg1 : tensor<5xf32>, %arg2 : tensor<1x5xi32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.DequantizeLinear' op x_zero_point must have the same shape as x_scale}}
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %arg2) {} : (tensor<5x5x1xi32>, tensor<5xf32>, tensor<1x5xi32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_6(%arg0 : tensor<5x5x1xi32>, %arg1 : tensor<1x5xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{'onnx.DequantizeLinear' op x_scale rank needs to be 0, 1 or match x rank}}
  %0 = "onnx.NoValue"() {value} : () -> none
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %0) {} : (tensor<5x5x1xi32>, tensor<1x5xf32>, none)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_7(%arg0 : tensor<5x5x1xi32>, %arg1 : tensor<5xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{'onnx.DequantizeLinear' op x_zero_point must be 0 for data type int32}}
  %0 = "onnx.Constant"(){ value = dense<1> : tensor<5xi32> } : () -> tensor<5xi32>
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %0) {} : (tensor<5x5x1xi32>, tensor<5xf32>, tensor<5xi32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_dequantize_linear_verifier_block_valid(%arg0 : tensor<5x5x1xi8>, %arg1 : tensor<5x5x1xf32>) -> tensor<*xf32> {
  // COM: Valid, no error expected
  %0 = "onnx.Constant"(){ value = dense<1> : tensor<5x5x1xi8> } : () -> tensor<5x5x1xi8>
  %1 = "onnx.DequantizeLinear"(%arg0, %arg1, %0) {axis = 1 : si64, block_size = 1 : si64} : (tensor<5x5x1xi8>, tensor<5x5x1xf32>, tensor<5x5x1xi8>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_constantofshape_verifier_1(%arg0: tensor<2x2xi64>) -> tensor<2x2xi64> {
   // expected-error @+1 {{'onnx.ConstantOfShape' op Input tensor must be a 1D tensor}}
   %1 = "onnx.ConstantOfShape"(%arg0) : (tensor<2x2xi64>) -> tensor<2x2xi64>
  "onnx.Return"(%1) : (tensor<2x2xi64>) -> ()
}

// -----

func.func @test_constantofshape_verifier_2(%arg0: tensor<2x2x2x2xi64>) -> tensor<2x2x2x2xi64> {
   // expected-error @+1 {{'onnx.ConstantOfShape' op Input tensor must be a 1D tensor}}
   %1 = "onnx.ConstantOfShape"(%arg0) : (tensor<2x2x2x2xi64>) -> tensor<2x2x2x2xi64>
  "onnx.Return"(%1) : (tensor<2x2x2x2xi64>) -> ()
}

// -----

func.func @test_constantofshape_verifier_4() -> tensor<2xi64> {
   // expected-error @+2 {{'onnx.ConstantOfShape' op All values of the input tensor must be >=0}}
   %0 = "onnx.Constant"(){ value = dense<[-1, -2]> : tensor<2xi64> } : () -> tensor<2xi64>
   %1 = "onnx.ConstantOfShape"(%0) : (tensor<2xi64>) -> tensor<2xi64>
  "onnx.Return"(%1) : (tensor<2xi64>) -> ()
}

// -----

func.func @test_constantofshape_elided() -> tensor<2xi64> {
   // Tests that we do not crash on elided elements
   %0 = onnx.Constant dense_resource<__elided__> : tensor<2xi64>
   %1 = "onnx.ConstantOfShape"(%0) : (tensor<2xi64>) -> tensor<2xi64>
  "onnx.Return"(%1) : (tensor<2xi64>) -> ()
}

// -----

func.func @test_flatten_verifier_1(%arg0 : tensor<5x5x1x32xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.Flatten: 'axis' value is 5, accepted range is [-4, 4]}}
  %1 = "onnx.Flatten"(%arg0) {axis = 5 : si64} : (tensor<5x5x1x32xf32>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_gather_verifier_1(%data: tensor<2x2xf32>, %indices: tensor<2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.Gather: 'axis' value is -3, accepted range is [-2, 1]}}
  %1 = "onnx.Gather"(%data, %indices) {axis = -3 : si64 } : (tensor<2x2xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_gatherElements_verifier_1(%data: tensor<2x2xf32>, %indices: tensor<2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherElements: operand '<block argument> of type 'tensor<2xi64>' at index: 1' has rank 1, rank should be 2}}
  %1 = "onnx.GatherElements"(%data, %indices) { } : (tensor<2x2xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_gatherElements_verifier_2(%data: tensor<2x2xf32>, %indices: tensor<2x2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherElements: 'axis' value is 2, accepted range is [-2, 1]}}
  %1 = "onnx.GatherElements"(%data, %indices) {axis = 2 : si64} : (tensor<2x2xf32>, tensor<2x2xi64>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_gatherElements_verifier_elided(%data: tensor<12x14x1024xf32>) -> tensor<12x14x14xf32> {
  // Tests that we do not crash on elided elements
  %indices = onnx.Constant dense_resource<__elided__> : tensor<12x14x14xi64>
  %1 = "onnx.GatherElements"(%data, %indices) {axis = -1 : si64} : (tensor<12x14x1024xf32>, tensor<12x14x14xi64>) -> tensor<12x14x14xf32>
  "onnx.Return"(%1) : (tensor<12x14x14xf32>) -> ()
}

// -----

func.func @test_hardmax_verifier_1(%arg0: tensor<2x2xf32>) -> tensor<*xf32> {
   // expected-error @+1 {{onnx.Hardmax: 'axis' value is 3, accepted range is [-2, 1]}}
   %1 = "onnx.Hardmax"(%arg0) {axis = 3: si64} : (tensor<2x2xf32>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Rank of 'data' has to be >=1
func.func @test_gather_elements_verifier_1(%arg0 : tensor<f32>, %arg1 : tensor<5xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherElements: operand '<block argument> of type 'tensor<f32>' at index: 0' has rank 0, rank should be > 0}}
  %1 = "onnx.GatherElements"(%arg0, %arg1) {axis = 4 : si64} : (tensor<f32>, tensor<5xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Rank of 'indices' must be equal to the rank of `data`.
func.func @test_gather_elements_verifier_2(%arg0 : tensor<5xf32>, %arg1 : tensor<5x3xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherElements: operand '<block argument> of type 'tensor<5x3xi64>' at index: 1' has rank 2, rank should be 1}}
  %1 = "onnx.GatherElements"(%arg0, %arg1) {axis = 4 : si64} : (tensor<5xf32>, tensor<5x3xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: 'axis' valid range is [-r, r-1], where r = rank(data).
func.func @test_gather_elements_verifier_3(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<5x5x1x32xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherElements: 'axis' value is 4, accepted range is [-4, 3]}}
  %1 = "onnx.GatherElements"(%arg0, %arg1) {axis = 4 : si64} : (tensor<5x5x1x32xf32>, tensor<5x5x1x32xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM:  All index values in 'indices' are expected to be within bounds [-s, s-1] along axis of size s.
func.func @test_gather_elements_verifier_4(%arg0 : tensor<3xf32>, %arg1 : tensor<3xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{onnx.GatherElements: 'indices' value is 3, accepted range is [-3, 2]}}
  %indices = "onnx.Constant"() {value = dense<[3]> : tensor<1xi64>} : () -> tensor<1xi64>
  %1 = "onnx.GatherElements"(%arg0, %indices) {axis = 0 : si64} : (tensor<3xf32>, tensor<1xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Rank of 'data' has to be >=1
func.func @test_gatherND_verifier_1(%arg0 : tensor<f32>, %arg1 : tensor<5xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherND: operand '<block argument> of type 'tensor<f32>' at index: 0' has rank 0, rank should be > 0}}
  %1 = "onnx.GatherND"(%arg0, %arg1) : (tensor<f32>, tensor<5xi64>)  -> tensor<*xf32>
}

// -----

// COM: Rank of 'indices' has to be >=1
func.func @test_gatherND_verifier_2(%arg0 : tensor<2xf32>, %arg1 : tensor<i64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherND: operand '<block argument> of type 'tensor<i64>' at index: 1' has rank 0, rank should be > 0}}
  %1 = "onnx.GatherND"(%arg0, %arg1) : (tensor<2xf32>, tensor<i64>)  -> tensor<*xf32>
}

// -----

// COM: The value batch_dims must be smaller than the minimum of rank(data) and rank(indices).
func.func @test_gatherND_verifier_3(%arg0 : tensor<1x2x3xf32>, %arg1 : tensor<2x2x2x2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherND: 'batch_dims' value is 3, accepted range is [0, 2]}}
  %1 = "onnx.GatherND"(%arg0, %arg1) {batch_dims = 3 : si64}: (tensor<1x2x3xf32>, tensor<2x2x2x2xi64>)  -> tensor<*xf32>
}

// -----

// COM: The first 'batchDims' dimensions of the shape of the 'indices' and 'data' tensors must be equal.
func.func @test_gatherND_verifier_4(%arg0 : tensor<2x2x3x4xf32>, %arg1 : tensor<2x3x2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherND: operand '<block argument> of type 'tensor<2x3x2xi64>' at index: 1' has dimension at index 1 with value 3, value should be 2}}
  %1 = "onnx.GatherND"(%arg0, %arg1) {batch_dims = 2 : si64} : (tensor<2x2x3x4xf32>, tensor<2x3x2xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: The last dimension of the 'indices' shape must be a value in the range [1, rank(data)-batch_dims].
func.func @test_gatherND_verifier_5(%arg0 : tensor<1x2x3x4xf32>, %arg1 : tensor<1x4xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.GatherND: operand '<block argument> of type 'tensor<1x4xi64>' at index: 1' has dimension at index 1 with value 4, value should be <= 3}}
  %1 = "onnx.GatherND"(%arg0, %arg1) {batch_dims = 1 : si64} : (tensor<1x2x3x4xf32>, tensor<1x4xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: All values in 'indices' are expected to satisfy the inequality:
// COM:   -data.shape[i] <= indices[...,i] <= (data.shape[i]-1)].
func.func @test_gatherND_verifier_6(%arg0 : tensor<3x4x4x4xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{onnx.GatherND: 'indices[0]' value is 3, accepted range is [-3, 2]}}
  %indices = "onnx.Constant"() {value = dense<[3,2,2]> : tensor<3xi64>} : () -> tensor<3x3x2xi64>
  %1 = "onnx.GatherND"(%arg0, %indices) : (tensor<3x4x4x4xf32>, tensor<3x3x2xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_gatherND_verifier_elided(%arg0 : tensor<3x4x4x4xf32>) -> tensor<*xf32> {
  // Test that we do not crash on elided elements
  %indices = onnx.Constant dense_resource<__elided__> : tensor<3x3x2xi64>
  %1 = "onnx.GatherND"(%arg0, %indices) : (tensor<3x4x4x4xf32>, tensor<3x3x2xi64>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_if_verifier_1(%arg0: tensor<i1>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.If' op then branch #results=2 differ from if #results=1}}
  %0 = "onnx.If"(%arg0) ({
    %1 = "onnx.Constant"() {value = dense<[2.000000e+00, 1.000000e+00]> : tensor<2xf32>} : () -> tensor<2xf32>
    %2 = "onnx.NoValue"() {value} : () -> none
    onnx.Yield %1, %2 : tensor<2xf32>, none
  }, {
    %1 = "onnx.Constant"() {value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>} : () -> tensor<2xf32>
    onnx.Yield %1 : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  onnx.Return %0 : tensor<2xf32>
}

// -----

func.func @test_if_verifier_2(%arg0: tensor<i1>) -> !onnx.Seq<tensor<*xf32>> {
  // expected-error @+1 {{'onnx.If' op else branch #results=2 differ from if #results=1}}
  %0 = "onnx.If"(%arg0) ({
    %1 = "onnx.SequenceEmpty"() : () -> !onnx.Seq<tensor<*xf32>>
    onnx.Yield %1 : !onnx.Seq<tensor<*xf32>>
  }, {
    %1 = "onnx.SequenceEmpty"() : () -> !onnx.Seq<tensor<*xf32>>
    %2 = "onnx.Constant"() {value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>} : () -> tensor<2xf32>
    onnx.Yield %1, %2 : !onnx.Seq<tensor<*xf32>>, tensor<2xf32>
  }) : (tensor<i1>) -> !onnx.Seq<tensor<*xf32>>
  onnx.Return %0 : !onnx.Seq<tensor<*xf32>>
}

// -----

func.func @test_if_verifier_3(%arg0: tensor<i1>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.If' op then branch disagrees on result type #1 of 1}}
  %0 = "onnx.If"(%arg0) ({
    %1 = "onnx.SequenceEmpty"() : () -> !onnx.Seq<tensor<*xf32>>
    onnx.Yield %1 : !onnx.Seq<tensor<*xf32>>
  }, {
    %1 = "onnx.Constant"() {value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>} : () -> tensor<2xf32>
    onnx.Yield %1 : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  onnx.Return %0 : tensor<2xf32>
}

// -----

func.func @test_if_verifier_4(%arg0: tensor<i1>) -> !onnx.Seq<tensor<*xf32>> {
  // expected-error @+1 {{'onnx.If' op else branch disagrees on result type #1 of 1}}
  %0 = "onnx.If"(%arg0) ({
    %1 = "onnx.SequenceEmpty"() : () -> !onnx.Seq<tensor<*xf32>>
    onnx.Yield %1 : !onnx.Seq<tensor<*xf32>>
  }, {
    %1 = "onnx.Constant"() {value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>} : () -> tensor<2xf32>
    onnx.Yield %1 : tensor<2xf32>
  }) : (tensor<i1>) -> !onnx.Seq<tensor<*xf32>>
  onnx.Return %0 : !onnx.Seq<tensor<*xf32>>
}

// -----

func.func @test_onehotencoder_verifier_1(%arg0: tensor<2x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.OneHotEncoder' op input is a tensor of float, int32, or double, but no cats_int64s attribute}}
  %1 = "onnx.OneHotEncoder"(%arg0) { cats_string = ["a","b","c"]} : (tensor<2x2xf32>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_onehotencoder_verifier_2(%arg0: tensor<2x2x!onnx.String>) -> tensor<*x!onnx.String> {
  // expected-error @+1 {{'onnx.OneHotEncoder' op input is not a tensor of float, int32, or double, but no cats_strings attribute}}
  %1 = "onnx.OneHotEncoder"(%arg0) { cats_int64s = [1,2,3]} : (tensor<2x2x!onnx.String>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_scatterelements_verifier_1(%arg0: tensor<2xf32>, %arg1: tensor<2x2xi64>, %arg2: tensor<2x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterElements: operand '<block argument> of type 'tensor<2x2xi64>' at index: 1' has rank 2, rank should be 1}}
  %1 = "onnx.ScatterElements"(%arg0, %arg1, %arg2) {axis = 0 : si64} : (tensor<2xf32>, tensor<2x2xi64>, tensor<2x2xf32>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_scatterelements_verifier_2(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xi64>, %arg2: tensor<2x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterElements: 'axis' value is -3, accepted range is [-2, 1]}}
  %1 = "onnx.ScatterElements"(%arg0, %arg1, %arg2) {axis = -3 : si64} : (tensor<2x2xf32>, tensor<2x2xi64>, tensor<2x2xf32>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_shape_to_dim_positive_axis_verifier(%arg0: tensor<?x256x?xi64>) -> tensor<2xi64> {
  // expected-error @+1 {{'onnx.Shape' op Start: 2 is after End: 0}}
  %0 = "onnx.Shape"(%arg0) {end = 0 : si64, start = -1 : si64} : (tensor<?x256x?xi64>) -> tensor<2xi64>
  onnx.Return %0 : tensor<2xi64>
}

// -----

func.func @test_logsoftmax_verifier_1(%arg0: tensor<2x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.LogSoftmax: 'axis' value is 3, accepted range is [-2, 1]}}
  %1 = "onnx.LogSoftmax"(%arg0) {axis = 3 : si64} : (tensor<2x2xf32>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_pow_verifier_1(%arg0: tensor<1x2x3x4xf32>, %arg1: tensor<f32>) -> tensor<*xf32> {
  %0 = "onnx.Pow"(%arg0, %arg1) : (tensor<1x2x3x4xf32>, tensor<f32>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_scatter_elements_verifier_1(%arg0 : tensor<f32>, %arg1 : tensor<5xi64>, %arg2 : tensor<5xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterElements: operand '<block argument> of type 'tensor<f32>' at index: 0' has rank 0, rank should be > 0}}
  %1 = "onnx.ScatterElements"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<f32>, tensor<5xi64>, tensor<5xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_scatter_elements_verifier_2(%arg0 : tensor<5xf32>, %arg1 : tensor<5x3xi64>, %arg2 : tensor<5xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterElements: operand '<block argument> of type 'tensor<5x3xi64>' at index: 1' has rank 2, rank should be 1}}
  %1 = "onnx.ScatterElements"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<5xf32>, tensor<5x3xi64>, tensor<5xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_scatterelements_verifier_3(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<5x5x1x32xi64>, %arg2 : tensor<5x5x1x32xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterElements: 'axis' value is 4, accepted range is [-4, 3]}}
  %1 = "onnx.ScatterElements"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<5x5x1x32xf32>, tensor<5x5x1x32xi64>, tensor<5x5x1x32xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_scatterelements_verifier_4(%arg0 : tensor<3xf32>, %arg1 : tensor<3xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{onnx.ScatterElements: 'indices' value is 3, accepted range is [-3, 2]}}
  %indices = "onnx.Constant"() {value = dense<[3]> : tensor<1xi64>} : () -> tensor<1xi64>
  %1 = "onnx.ScatterElements"(%arg0, %indices, %arg1) {axis = 0 : si64} : (tensor<3xf32>, tensor<1xi64>, tensor<3xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Rank of 'data' has to be >=1
func.func @test_scatterND_verifier_1(%arg0 : tensor<f32>, %arg1 : tensor<5xi64>, %arg2 : tensor<5xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterND: operand '<block argument> of type 'tensor<f32>' at index: 0' has rank 0, rank should be > 0}}
  %1 = "onnx.ScatterND"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<f32>, tensor<5xi64>, tensor<5xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Rank of 'indices' has to be >=1
func.func @test_scatterND_verifier_2(%arg0 : tensor<2xf32>, %arg1 : tensor<i64>, %arg2 : tensor<5xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterND: operand '<block argument> of type 'tensor<i64>' at index: 1' has rank 0, rank should be > 0}}
  %1 = "onnx.ScatterND"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<2xf32>, tensor<i64>, tensor<5xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Rank of 'updates' has to rank(data) + rank(indices) + indices.shape[-1] -1
func.func @test_scatterND_verifier_3(%arg0 : tensor<2x3xf32>, %arg1 : tensor<1xi64>, %arg2 : tensor<2x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterND: operand '<block argument> of type 'tensor<2x2xf32>' at index: 2' has rank 2, rank should be 1}}
  %1 = "onnx.ScatterND"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<2x3xf32>, tensor<1xi64>, tensor<2x2xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: The last dimension of 'indices' shape can be a value at most equal to rank(data).
func.func @test_scatterND_verifier_4(%arg0 : tensor<1x2x3x4xf32>, %arg1 : tensor<2x5xi64>, %arg2 : tensor<f32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterND: operand '<block argument> of type 'tensor<2x5xi64>' at index: 1' has dimension at index 1 with value 5, value should be <= 4}}
  %1 = "onnx.ScatterND"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<1x2x3x4xf32>, tensor<2x5xi64>, tensor<f32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Let q = rank(indices). The first (q-1) dimensions of updates.shape must match the first (q-1) dimensions of indices.shape.
func.func @test_scatterND_verifier_5(%arg0 : tensor<1x2x3x4xf32>, %arg1 : tensor<2x2xi64>, %arg2 : tensor<1x2x3xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterND: operand '<block argument> of type 'tensor<1x2x3xf32>' at index: 2' has dimension at index 0 with value 1, value should be 2}}
  %1 = "onnx.ScatterND"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<1x2x3x4xf32>, tensor<2x2xi64>, tensor<1x2x3xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

// COM: Let r = rank(data), q = rank(indices), and k = indices.shape[-1] --> updates.shape[q:] must match data.shape[k:r-1].
func.func @test_scatterND_verifier_5(%arg0 : tensor<1x2x3x4xf32>, %arg1 : tensor<2x2xi64>, %arg2 : tensor<2x3x3xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{onnx.ScatterND: operand '<block argument> of type 'tensor<2x3x3xf32>' at index: 2' has dimension at index 2 with value 3, value should be 4}}
  %1 = "onnx.ScatterND"(%arg0, %arg1, %arg2) {axis = 4 : si64} : (tensor<1x2x3x4xf32>, tensor<2x2xi64>, tensor<2x3x3xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_sequence_empty() -> none {
  // expected-error @+1 {{SequenceEmpty getDtype() does not match the output type}}
  %1 = "onnx.SequenceEmpty"() : () -> !onnx.Seq<tensor<*xi32>>
  %2 = "onnx.NoValue"() {value} : () -> none
  onnx.Return %2 : none
}

// -----

func.func @test_split_verifier_1(%arg0: tensor<2x2xi64>, %arg1: tensor<2xi64>) -> tensor<*xi64> {
  // expected-error @+1 {{onnx.Split: 'axis' value is 2, accepted range is [-2, 1]}}
  %1 = "onnx.Split"(%arg0, %arg1) {axis = 2 : si64} : (tensor<2x2xi64>, tensor<2xi64>) -> tensor<*xi64>
  "onnx.Return"(%1) : (tensor<*xi64>) -> ()
}

// -----

func.func @test_splitToSequence_verifier_1(%arg0: tensor<2x2xi64>, %arg1: tensor<2xi64>) -> !onnx.Seq<tensor<*xi64>> {
  // expected-error @+1 {{onnx.SplitToSequence: 'axis' value is -3, accepted range is [-2, 1]}}
  %1 = "onnx.SplitToSequence"(%arg0, %arg1) {axis = -3 : si64} : (tensor<2x2xi64>, tensor<2xi64>) -> !onnx.Seq<tensor<*xi64>>
  "onnx.Return"(%1) : (!onnx.Seq<tensor<*xi64>>) -> ()
}

// -----

func.func @test_splitToSequence_verifier_2(%arg0: tensor<2x2xf32>) -> !onnx.Seq<tensor<2xf32>> {
  // expected-error @+2 {{onnx.SplitToSequence: 'keepdims' value is 2, accepted range is [0, 1]}}
  %cst = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.SplitToSequence"(%arg0, %cst) {keepdims = 2 : si64} : (tensor<2x2xf32>, none) -> !onnx.Seq<tensor<2xf32>>
  "onnx.Return"(%0) : (!onnx.Seq<tensor<2xf32>>) -> ()
}

// -----

func.func @test_splitToSequence_verifier_3(%arg0: tensor<2x2xf32>, %arg1: tensor<1x2xi64>) -> !onnx.Seq<tensor<*xf32>> {
  // expected-error @+1 {{'onnx.SplitToSequence' op : split has rank 2 > 1}}
  %0 = "onnx.SplitToSequence"(%arg0, %arg1) : (tensor<2x2xf32>, tensor<1x2xi64>) -> !onnx.Seq<tensor<*xf32>>
  "onnx.Return"(%0) : (!onnx.Seq<tensor<*xf32>>) -> ()
}

// -----

func.func @test_splitToSequence_verifier_4(%arg0: tensor<2x2xf32>) -> !onnx.Seq<tensor<*xf32>> {
  // expected-error @+2 {{'onnx.SplitToSequence' op : split scalar -1 <= 0}}
  %0 = "onnx.Constant"(){value = dense<-1> : tensor<i64>} : () -> tensor<i64>
  %1 = "onnx.SplitToSequence"(%arg0, %0) : (tensor<2x2xf32>, tensor<i64>) -> !onnx.Seq<tensor<*xf32>>
  "onnx.Return"(%1) : (!onnx.Seq<tensor<*xf32>>) -> ()
}

// -----

func.func @test_splitToSequence_verifier_5(%arg0: tensor<2x2xf32>) -> !onnx.Seq<tensor<*xf32>> {
  // expected-error @+2 {{'onnx.SplitToSequence' op : split tensor has entry -1 < 0}}
  %0 = "onnx.Constant"(){value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
  %1 = "onnx.SplitToSequence"(%arg0, %0) : (tensor<2x2xf32>, tensor<1xi64>) -> !onnx.Seq<tensor<*xf32>>
  "onnx.Return"(%1) : (!onnx.Seq<tensor<*xf32>>) -> ()
}

// -----

func.func @test_splitToSequence_verifier_6(%arg0: tensor<2x2xf32>) -> !onnx.Seq<tensor<*xf32>> {
  // expected-error @+2 {{'onnx.SplitToSequence' op : split tensor entries sum to 1 != axis dimension size 2}}
  %0 = "onnx.Constant"(){value = dense<[0, 1]> : tensor<2xi64>} : () -> tensor<2xi64>
  %1 = "onnx.SplitToSequence"(%arg0, %0) : (tensor<2x2xf32>, tensor<2xi64>) -> !onnx.Seq<tensor<*xf32>>
  "onnx.Return"(%1) : (!onnx.Seq<tensor<*xf32>>) -> ()
}

// -----

func.func @test_splitToSequence_verifier_elided(%arg0: tensor<2x2xf32>) -> !onnx.Seq<tensor<*xf32>> {
  // Tests that we do not crash on elided elements
  %0 = onnx.Constant dense_resource<__elided__> : tensor<i64>
  %1 = "onnx.SplitToSequence"(%arg0, %0) : (tensor<2x2xf32>, tensor<i64>) -> !onnx.Seq<tensor<*xf32>>
  "onnx.Return"(%1) : (!onnx.Seq<tensor<*xf32>>) -> ()
}

// -----

func.func @test_topK_verifier_1(%arg0: tensor<3x4xi64>, %arg1: tensor<1xi64>) -> (tensor<*xf32>, tensor<*xi64>) {
  // expected-error @+1 {{onnx.TopK: 'axis' value is 2, accepted range is [-2, 1]}}
  %1, %2 = "onnx.TopK"(%arg0, %arg1) {axis = 2 : si64, largest = 1 : si64, sorted = 1 : si64} : (tensor<3x4xi64>, tensor<1xi64>) -> (tensor<*xf32>, tensor<*xi64>)
  "onnx.Return"(%1,%2) : (tensor<*xf32>, tensor<*xi64>) -> ()
}

// -----

func.func @test_topK_verifier_2(%arg0: tensor<3x4xi64>, %arg1: tensor<1x1xi64>) -> (tensor<*xf32>, tensor<*xi64>) {
  // expected-error @+1 {{onnx.TopK: operand '<block argument> of type 'tensor<1x1xi64>' at index: 1' has rank 2, rank should be < 2}}
  %1, %2 = "onnx.TopK"(%arg0, %arg1) {axis = 1 : si64, largest = 1 : si64, sorted = 1 : si64} : (tensor<3x4xi64>, tensor<1x1xi64>) -> (tensor<*xf32>, tensor<*xi64>)
  "onnx.Return"(%1,%2) : (tensor<*xf32>, tensor<*xi64>) -> ()
}

// -----

func.func @test_unique_verifier_1(%arg0: tensor<3x4xi64>) -> (tensor<*xf32>, tensor<*xi64>, tensor<*xi64>, tensor<*xi64>) {
  // expected-error @+1 {{onnx.Unique: 'axis' value is 2, accepted range is [-2, 1]}}
  %1,%2,%3,%4 = "onnx.Unique"(%arg0) {axis = 2 : si64, sorted = 1 : si64} : (tensor<3x4xi64>) -> (tensor<*xf32>, tensor<*xi64>, tensor<*xi64>, tensor<*xi64>)
  "onnx.Return"(%1,%2,%3,%4) : (tensor<*xf32>, tensor<*xi64>, tensor<*xi64>, tensor<*xi64>) -> ()
}

// -----

func.func @test_unique_verifier_2(%arg0: tensor<3x4xi64>) -> (tensor<*xf32>, tensor<*xi64>, tensor<*xi64>, tensor<*xi64>) {
  // expected-error @+1 {{onnx.Unique: 'sorted' value is 2, accepted range is [0, 1]}}
  %1,%2,%3,%4 = "onnx.Unique"(%arg0) {axis = 0 : si64, sorted = 2 : si64} : (tensor<3x4xi64>) -> (tensor<*xf32>, tensor<*xi64>, tensor<*xi64>, tensor<*xi64>)
  "onnx.Return"(%1,%2,%3,%4) : (tensor<*xf32>, tensor<*xi64>, tensor<*xi64>, tensor<*xi64>) -> ()
}

// -----

func.func @test_prelu_verifier_1(%arg0: tensor<f32>, %arg1: tensor<1x2x3x4xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{Slope tensor has a wrong shape}}
  %0 = "onnx.PRelu"(%arg0, %arg1) : (tensor<f32>, tensor<1x2x3x4xf32>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()

}

// -----

func.func @test_matmulinteger_wrong_A(%arg0: tensor<5x16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<16xui8>, %arg3: tensor<1xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: operand '<block argument> of type 'tensor<5x16x32xui8>' at index: 0' has rank 3, rank should be 2}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<5x16x32xui8>, tensor<5x32x64xui8>, tensor<16xui8>, tensor<1xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_matmulinteger_wrong_A_zeropoint(%arg0: tensor<5x16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<5x16xui8>, %arg3: tensor<1xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: 'A' has rank 3, 'aZeroPoint' has rank 2. The two inputs must have the same rank}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<5x16x32xui8>, tensor<5x32x64xui8>, tensor<5x16xui8>, tensor<1xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_matmulinteger_wrong_A_broadcast_last_dim(%arg0: tensor<5x16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<5x16x2xui8>, %arg3: tensor<1xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: operand '<block argument> of type 'tensor<5x16x2xui8>' at index: 2' has dimension at index 2 with value 2, value should be 1}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<5x16x32xui8>, tensor<5x32x64xui8>, tensor<5x16x2xui8>, tensor<1xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_matmulinteger_wrong_A_broadcast(%arg0: tensor<5x16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<5x1x1xui8>, %arg3: tensor<1xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: 'A' dimension at index 1 has value 16, 'aZeroPoint' dimension at index 1 has value 1. The two dimensions must have the same value}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<5x16x32xui8>, tensor<5x32x64xui8>, tensor<5x1x1xui8>, tensor<1xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_matmulinteger_wrong_B(%arg0: tensor<16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<16xui8>, %arg3: tensor<32xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: operand '<block argument> of type 'tensor<5x32x64xui8>' at index: 1' has rank 3, rank should be 2}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<16x32xui8>, tensor<5x32x64xui8>, tensor<16xui8>, tensor<32xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_matmulinteger_wrong_B_zeropoint(%arg0: tensor<16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<16xui8>, %arg3: tensor<5x32xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: 'B' has rank 3, 'bZeroPoint' has rank 2. The two inputs must have the same rank}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<16x32xui8>, tensor<5x32x64xui8>, tensor<16xui8>, tensor<5x32xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_matmulinteger_wrong_B_broadcast_last_dim(%arg0: tensor<16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<16xui8>, %arg3: tensor<5x2x64xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: operand '<block argument> of type 'tensor<5x2x64xui8>' at index: 3' has dimension at index 1 with value 2, value should be 1}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<16x32xui8>, tensor<5x32x64xui8>, tensor<16xui8>, tensor<5x2x64xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_matmulinteger_wrong_B_broadcast(%arg0: tensor<16x32xui8>, %arg1: tensor<5x32x64xui8>, %arg2: tensor<16xui8>, %arg3: tensor<5x1x2xui8>) -> tensor<5x16x64xi32> {
  // expected-error @+1 {{onnx.MatMulInteger: 'B' dimension at index 2 has value 64, 'bZeroPoint' dimension at index 2 has value 2. The two dimensions must have the same value}}
  %0 = "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (tensor<16x32xui8>, tensor<5x32x64xui8>, tensor<16xui8>, tensor<5x1x2xui8>) -> tensor<5x16x64xi32>
  onnx.Return %0 : tensor<5x16x64xi32>
}

// -----

func.func @test_grid_sample_diff_ranks(%arg0: tensor<1x3x1152x1344xf32>, %arg1: tensor<1x1152x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op Input(=4) and grid(=3) have different dim sizes.}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "linear", padding_mode = "border"} : (tensor<1x3x1152x1344xf32>, tensor<1x1152x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_diff_batch(%arg0: tensor<1x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op Input and grid must have the same batch value.}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "linear", padding_mode = "border"} : (tensor<1x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_align_corners(%arg0: tensor<2x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op align_corners needs to be 0 or 1}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 2 : si64, mode = "linear", padding_mode = "border"} : (tensor<2x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_mode(%arg0: tensor<2x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op mode needs to be linear, nearest or cubic}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "sampling", padding_mode = "border"} : (tensor<2x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_padding(%arg0: tensor<2x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op padding_mode needs to be zeros, border or reflection}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "cubic", padding_mode = "bottom"} : (tensor<2x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_wrong_dim_grid(%arg0: tensor<1x1x4x4xf32>, %arg1: tensor<1x6x6x3xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op Grid last dim must have been '2' instead of '3'.}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "linear", padding_mode = "border"} : (tensor<1x1x4x4xf32>, tensor<1x6x6x3xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_diff_ranks(%arg0: tensor<1x3x1152x1344xf32>, %arg1: tensor<1x1152x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op Input(=4) and grid(=3) have different dim sizes.}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "linear", padding_mode = "border"} : (tensor<1x3x1152x1344xf32>, tensor<1x1152x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_diff_batch(%arg0: tensor<1x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op Input and grid must have the same batch value.}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "linear", padding_mode = "border"} : (tensor<1x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_align_corners(%arg0: tensor<2x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op align_corners needs to be 0 or 1}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 2 : si64, mode = "linear", padding_mode = "border"} : (tensor<2x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_mode(%arg0: tensor<2x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op mode needs to be linear, nearest or cubic}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "sampling", padding_mode = "border"} : (tensor<2x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_padding(%arg0: tensor<2x1x4x4xf32>, %arg1: tensor<2x6x6x2xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op padding_mode needs to be zeros, border or reflection}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "cubic", padding_mode = "bottom"} : (tensor<2x1x4x4xf32>, tensor<2x6x6x2xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_grid_sample_wrong_dim_grid(%arg0: tensor<1x1x4x4xf32>, %arg1: tensor<1x6x6x3xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.GridSample' op Grid last dim must have been '2' instead of '3'.}}
  %0 = "onnx.GridSample"(%arg0, %arg1) {align_corners = 1 : si64, mode = "linear", padding_mode = "border"} : (tensor<1x1x4x4xf32>, tensor<1x6x6x3xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_bernoulli_wrong_dtype(%arg0 : tensor<8x8xf16>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.Bernoulli' op result element type f32 does not match the expected type f16}}
  %1 = "onnx.Bernoulli"(%arg0) {dtype = 10 : si64, seed = 2.0 : f32} : (tensor<8x8xf16>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----
func.func @test_cast_wrong_dtype(%arg0 : tensor<8x8xf16>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.Cast' op element type does not match the 'to' attribute}}
  %1 = "onnx.Cast"(%arg0) {to = f16} : (tensor<8x8xf16>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----
func.func @test_cast_like_wrong_dtype(%arg0 : tensor<8x8xf16>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.CastLike' op element type does not match the 'target types' operands element type}}
  %1 = "onnx.CastLike"(%arg0, %arg0) : (tensor<8x8xf16>, tensor<8x8xf16>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----
func.func @test_eyelike_wrong_dtype(%arg0 : tensor<8x8xi32>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.EyeLike' op result element type f32 does not match the expected type f16}}
  %1 = "onnx.EyeLike"(%arg0) {dtype = 10 : si64} : (tensor<8x8xi32>) -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----
func.func @test_random_normal_wrong_dtype() -> tensor<*xf16> {
  // expected-error @+1 {{'onnx.RandomNormal' op result element type f16 does not match the dtype f32}}
  %0 = "onnx.RandomNormal"() {shape = [3, 4, 5], dtype = 1 : si64, mean = 0.0 :f32, scale = 1.0 : f32, seed = 2.0 : f32} : () -> tensor<*xf16>
  "onnx.Return"(%0) : (tensor<*xf16 >) -> ()
}

// -----
func.func @test_random_normal_like_wrong_dtype(%arg0: tensor<1x1x28x28xf32>) -> tensor<*xf16> {
  // expected-error @+1 {{'onnx.RandomNormalLike' op result element type f16 does not match the expected type f32}}
  %0 = "onnx.RandomNormalLike"(%arg0) {dtype = 1 : si64, mean = 0.0 :f32, scale = 1.0 : f32, seed = 2.0 : f32} : (tensor<1x1x28x28xf32>) -> tensor<*xf16>
  "onnx.Return"(%0) : (tensor<*xf16>) -> ()
}

// -----
func.func @test_random_uniform_wrong_dtype() -> tensor<*xf16> {
  // expected-error @+1 {{'onnx.RandomUniform' op result element type f16 does not match the dtype f32}}
  %0 = "onnx.RandomUniform"() {shape = [3, 4, 5], dtype = 1 : si64, high = 1.000000e+00 : f32, low = 0.000000e+00 : f32, seed = 2.000000e+00 : f32} : () -> tensor<*xf16>
  "onnx.Return"(%0) : (tensor<*xf16 >) -> ()
}

// -----
func.func @test_random_normal_like_wrong_dtype(%arg0: tensor<1x1x28x28xf32>) -> tensor<*xf16> {
  // expected-error @+1 {{'onnx.RandomUniformLike' op result element type f16 does not match the expected type f32}}
  %0 = "onnx.RandomUniformLike"(%arg0) {dtype = 1 : si64, high = 1.000000e+00 : f32, low = 0.000000e+00 : f32, seed = 2.000000e+00 : f32} : (tensor<1x1x28x28xf32>) -> tensor<*xf16>
  "onnx.Return"(%0) : (tensor<*xf16>) -> ()}

// -----

func.func @test_rotary_embedding_missing_num_heads(%data: tensor<1x128x3072xf32>, %cos_cache: tensor<1x128x48xf32>, %sin_cache: tensor<1x128x48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{'onnx.RotaryEmbedding' op attribute 'num_heads' must be provided when input is a 3D tensor.}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) : (tensor<1x128x3072xf32>, tensor<1x128x48xf32>, tensor<1x128x48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_rotary_embedding_bad_dtype(%data: tensor<1x128x3072xi64>, %cos_cache: tensor<1x128x48xi64>, %sin_cache: tensor<1x128x48xi64>) -> tensor<*xi64> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{'onnx.RotaryEmbedding' op operand #0 must be tensor of 32-bit float values or tensor of 16-bit float values or tensor of bfloat16 type values}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) : (tensor<1x128x3072xi64>, tensor<1x128x48xi64>, tensor<1x128x48xi64>, none) -> tensor<*xi64>
  return %0 : tensor<*xi64>
}

// -----

func.func @test_rotary_embedding_4d_odd_head_size(%data: tensor<1x32x128x95xf32>, %cos_cache: tensor<1x128x48xf32>, %sin_cache: tensor<1x128x48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.RotaryEmbedding: operand '<block argument> of type 'tensor<1x32x128x95xf32>' at index: 0' has dimension at index 3 with value 95, value should be even}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) {num_heads = 32: si64} : (tensor<1x32x128x95xf32>, tensor<1x128x48xf32>, tensor<1x128x48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_rotary_embedding_3d_odd_head_size(%data: tensor<1x128x3040xf32>, %cos_cache: tensor<1x128x48xf32>, %sin_cache: tensor<1x128x48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.RotaryEmbedding: operand '<block argument> of type 'tensor<1x128x3040xf32>' at index: 0' has dimension at index 2 with value 3040, value should be divisible by 32 * 2}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) {num_heads = 32: si64} : (tensor<1x128x3040xf32>, tensor<1x128x48xf32>, tensor<1x128x48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_rotary_embedding_bad_embedding_dim(%data: tensor<1x32x128x96xf32>, %cos_cache: tensor<1x128x48xf32>, %sin_cache: tensor<1x128x48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.RotaryEmbedding: operand '<block argument> of type 'tensor<1x128x48xf32>' at index: 1' has dimension at index 2 with value 48, value should be 50}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) {num_heads = 32: si64, rotary_embedding_dim = 100: si64} : (tensor<1x32x128x96xf32>, tensor<1x128x48xf32>, tensor<1x128x48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_rotary_embedding_bad_input_rank(%data: tensor<1x2x32x128x96xf32>, %cos_cache: tensor<1x128x48xf32>, %sin_cache: tensor<1x128x48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.RotaryEmbedding: operand '<block argument> of type 'tensor<1x2x32x128x96xf32>' at index: 0' has rank 5, rank should be 3 or 4}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) {num_heads = 32: si64} : (tensor<1x2x32x128x96xf32>, tensor<1x128x48xf32>, tensor<1x128x48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_rotary_embedding_bad_caches_rank(%data: tensor<1x32x128x96xf32>, %cos_cache: tensor<48xf32>, %sin_cache: tensor<48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.RotaryEmbedding: operand '<block argument> of type 'tensor<48xf32>' at index: 1' has rank 1, rank should be 2 or 3}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) {num_heads = 32: si64} : (tensor<1x32x128x96xf32>, tensor<48xf32>, tensor<48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_rotary_embedding_bad_num_heads(%data: tensor<1x128x3072xf32>, %cos_cache: tensor<1x128x48xf32>, %sin_cache: tensor<1x128x48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.RotaryEmbedding: operand '<block argument> of type 'tensor<1x128x3072xf32>' at index: 0' has dimension at index 2 with value 3072, value should be divisible by 31}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) {num_heads = 31: si64} : (tensor<1x128x3072xf32>, tensor<1x128x48xf32>, tensor<1x128x48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @test_rotary_embedding_2d_caches_no_num_heads(%data: tensor<1x128x3072xf32>, %cos_cache: tensor<4096x48xf32>, %sin_cache: tensor<4096x48xf32>) -> tensor<*xf32> {
  %pos_ids = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{'onnx.RotaryEmbedding' op input 'position_ids' must be provided when cos and sin caches are 2D}}
  %0 = "onnx.RotaryEmbedding"(%data, %cos_cache, %sin_cache, %pos_ids) {num_heads = 32: si64} : (tensor<1x128x3072xf32>, tensor<4096x48xf32>, tensor<4096x48xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----
func.func @test_attention_bad_q_rank(%q: tensor<1x2x32x128x96xf32>, %k: tensor<1x16x128x96xf32>, %v: tensor<1x16x128x48xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.Attention: operand '<block argument> of type 'tensor<1x2x32x128x96xf32>' at index: 0' has rank 5, rank should be 3 or 4}}
  %out, %present_k, %present_v, %qk_out = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) : (tensor<1x2x32x128x96xf32>, tensor<1x16x128x96xf32>, tensor<1x16x128x48xf32>, none, none, none, none) -> (tensor<*xf32>, none, none, none)
  return %out : tensor<*xf32>
}

// -----

func.func @test_attention_missing_q_num_heads(%q: tensor<1x128x3072xf32>, %k: tensor<1x128x1536xf32>, %v: tensor<1x128x768xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{'onnx.Attention' op attribute 'q_num_heads' must be provided when input 'q' is a 3D tensor.}}
  %out, %present_k, %present_v, %qk_out = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {kv_num_heads = 16: si64} : (tensor<1x128x3072xf32>, tensor<1x128x1536xf32>, tensor<1x128x768xf32>, none, none, none, none) -> (tensor<*xf32>, none, none, none)
  return %out : tensor<*xf32>
}

// -----

func.func @test_attention_missing_kv_num_heads(%q: tensor<1x128x3072xf32>, %k: tensor<1x128x1536xf32>, %v: tensor<1x128x768xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{'onnx.Attention' op attribute 'kv_num_heads' must be provided when inputs 'k' or 'v' are 3D tensors.}}
  %out, %present_k, %present_v, %qk_out = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {q_num_heads = 32: si64} : (tensor<1x128x3072xf32>, tensor<1x128x1536xf32>, tensor<1x128x768xf32>, none, none, none, none) -> (tensor<*xf32>, none, none, none)
  return %out : tensor<*xf32>
}

// -----

func.func @test_attention_bad_q_num_heads(%q: tensor<1x128x3072xf32>, %k: tensor<1x128x1536xf32>, %v: tensor<1x128x768xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.Attention: operand '<block argument> of type 'tensor<1x128x3072xf32>' at index: 0' has dimension at index 2 with value 3072, value should be divisible by 31}}
  %out, %present_k, %present_v, %qk_out = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {q_num_heads = 31: si64, kv_num_heads = 16: si64} : (tensor<1x128x3072xf32>, tensor<1x128x1536xf32>, tensor<1x128x768xf32>, none, none, none, none) -> (tensor<*xf32>, none, none, none)
  return %out : tensor<*xf32>
}

// -----

func.func @test_attention_bad_kv_num_heads(%q: tensor<1x128x3072xf32>, %k: tensor<1x128x1536xf32>, %v: tensor<1x128x768xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{onnx.Attention: operand '<block argument> of type 'tensor<1x128x1536xf32>' at index: 1' has dimension at index 2 with value 1536, value should be divisible by 15}}
  %out, %present_k, %present_v, %qk_out = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {q_num_heads = 32: si64, kv_num_heads = 15: si64} : (tensor<1x128x3072xf32>, tensor<1x128x1536xf32>, tensor<1x128x768xf32>, none, none, none, none) -> (tensor<*xf32>, none, none, none)
  return %out : tensor<*xf32>
}


// -----

func.func @test_attention_left_window(%q: tensor<2x4x3x8xf32>, %k: tensor<2x4x5x8xf32>, %v: tensor<2x4x5x6xf32>, %lengths: tensor<2xi64>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{window sizes must be -1 or nonnegative}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {left_window_size = -2 : si64} : (tensor<2x4x3x8xf32>, tensor<2x4x5x8xf32>, tensor<2x4x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_right_window(%q: tensor<2x4x3x8xf32>, %k: tensor<2x4x5x8xf32>, %v: tensor<2x4x5x6xf32>, %lengths: tensor<2xi64>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{window sizes must be -1 or nonnegative}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {right_window_size = -2 : si64} : (tensor<2x4x3x8xf32>, tensor<2x4x5x8xf32>, tensor<2x4x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_length_rank(%q: tensor<2x4x3x8xf32>, %k: tensor<2x4x5x8xf32>, %v: tensor<2x4x5x6xf32>, %lengths: tensor<2x1xi64>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{input 'nonpad_kv_seqlen' must have rank 1}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %lengths) {} : (tensor<2x4x3x8xf32>, tensor<2x4x5x8xf32>, tensor<2x4x5x6xf32>, none, none, none, tensor<2x1xi64>) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_length_batch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x4x5x8xf32>, %v: tensor<2x4x5x6xf32>, %lengths: tensor<3xi64>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{input 'nonpad_kv_seqlen' must match the batch size}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %lengths) {} : (tensor<2x4x3x8xf32>, tensor<2x4x5x8xf32>, tensor<2x4x5x6xf32>, none, none, none, tensor<3xi64>) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_length_cache(%q: tensor<2x4x3x8xf32>, %k: tensor<2x4x5x8xf32>, %v: tensor<2x4x5x6xf32>, %lengths: tensor<2xi64>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{input 'nonpad_kv_seqlen' cannot be used with past or present key/value caches}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %k, %v, %lengths) {} : (tensor<2x4x3x8xf32>, tensor<2x4x5x8xf32>, tensor<2x4x5x6xf32>, none, tensor<2x4x5x8xf32>, tensor<2x4x5x6xf32>, tensor<2xi64>) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}


// -----

func.func @test_attention_past_key_only(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<2x2x7x8xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{inputs 'past_key' and 'past_value' must be used together}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<2x2x7x8xf32>, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_past_value_only(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_v: tensor<2x2x7x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{inputs 'past_key' and 'past_value' must be used together}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, none, tensor<2x2x7x6xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_present_key_only(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{outputs 'present_key' and 'present_value' must be used together}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, tensor<2x2x5x8xf32>, none, none)
  return
}

// -----

func.func @test_attention_present_value_only(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{outputs 'present_key' and 'present_value' must be used together}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, tensor<2x2x5x6xf32>, none)
  return
}

// -----

func.func @test_attention_lengths_with_present(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %lengths: tensor<2xi64>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{input 'nonpad_kv_seqlen' cannot be used with past or present key/value caches}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %lengths)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, none, none, tensor<2xi64>) -> (tensor<2x4x3x6xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none)
  return
}

// -----

func.func @test_attention_past_key_rank(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<2x7x16xf32>, %past_v: tensor<2x2x7x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past key/value caches must have rank 4}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<2x7x16xf32>, tensor<2x2x7x6xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_past_value_rank(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<2x2x7x8xf32>, %past_v: tensor<2x7x12xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past key/value caches must have rank 4}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<2x2x7x8xf32>, tensor<2x7x12xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_past_lengths_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<2x2x7x8xf32>, %past_v: tensor<2x2x6x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past key/value sequence lengths must match}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<2x2x7x8xf32>, tensor<2x2x6x6xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_past_batch_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<3x2x7x8xf32>, %past_v: tensor<2x2x7x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past cache batch size, head count, and head size must match the current key/value}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<3x2x7x8xf32>, tensor<2x2x7x6xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_past_heads_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<2x1x7x8xf32>, %past_v: tensor<2x2x7x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past cache batch size, head count, and head size must match the current key/value}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<2x1x7x8xf32>, tensor<2x2x7x6xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_past_head_size_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<2x2x7x9xf32>, %past_v: tensor<2x2x7x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past cache batch size, head count, and head size must match the current key/value}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<2x2x7x9xf32>, tensor<2x2x7x6xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_past_value_head_size_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %past_k: tensor<2x2x7x8xf32>, %past_v: tensor<2x2x7x8xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past cache batch size, head count, and head size must match the current key/value}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %past_k, %past_v, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, tensor<2x2x7x8xf32>, tensor<2x2x7x8xf32>, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_kv_lengths_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x6x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{K and V sequence lengths must match}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x6x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_kv_heads_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x1x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{K and V head counts must match}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x1x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_qk_head_sizes_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x9xf32>, %v: tensor<2x2x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{Q and K head sizes must match}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x9xf32>, tensor<2x2x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_qk_batch_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<3x2x5x8xf32>, %v: tensor<2x2x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{Q, K, and V batch sizes must match}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<3x2x5x8xf32>, tensor<2x2x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_qv_batch_mismatch(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<3x2x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{Q, K, and V batch sizes must match}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<3x2x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_gqa_head_ratio(%q: tensor<2x3x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{query head count must be a positive multiple of KV head count}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x3x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_zero_kv_heads_4d(%q: tensor<2x4x3x8xf32>, %k: tensor<2x0x5x8xf32>, %v: tensor<2x0x5x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{query head count must be a positive multiple of KV head count}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none)  : (tensor<2x4x3x8xf32>, tensor<2x0x5x8xf32>, tensor<2x0x5x6xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_zero_q_heads(%q: tensor<2x3x32xf32>, %k: tensor<2x5x16xf32>, %v: tensor<2x5x12xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{q_num_heads and kv_num_heads must be positive}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {q_num_heads = 0 : si64, kv_num_heads = 2 : si64} : (tensor<2x3x32xf32>, tensor<2x5x16xf32>, tensor<2x5x12xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_negative_kv_heads(%q: tensor<2x3x32xf32>, %k: tensor<2x5x16xf32>, %v: tensor<2x5x12xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{q_num_heads and kv_num_heads must be positive}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {q_num_heads = 4 : si64, kv_num_heads = -1 : si64} : (tensor<2x3x32xf32>, tensor<2x5x16xf32>, tensor<2x5x12xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_dynamic_batch_bad_hidden_size(%q: tensor<?x3x33xf32>, %k: tensor<?x5x16xf32>, %v: tensor<?x5x12xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{value should be divisible by 4}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %none) {q_num_heads = 4 : si64, kv_num_heads = 2 : si64} : (tensor<?x3x33xf32>, tensor<?x5x16xf32>, tensor<?x5x12xf32>, none, none, none, none) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_attention_scalar_lengths(%q: tensor<2x4x3x8xf32>, %k: tensor<2x2x5x8xf32>, %v: tensor<2x2x5x6xf32>, %lengths: tensor<i64>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{input 'nonpad_kv_seqlen' must have rank 1}}
  %y, %pk, %pv, %scores = "onnx.Attention"(%q, %k, %v, %none, %none, %none, %lengths)  : (tensor<2x4x3x8xf32>, tensor<2x2x5x8xf32>, tensor<2x2x5x6xf32>, none, none, none, tensor<i64>) -> (tensor<2x4x3x6xf32>, none, none, none)
  return
}

// -----

func.func @test_bfp_quant_dequant_wrong_method(%arg0: tensor<16x32xf32>) -> tensor<16x32xf32> {
  // expected-error @+1 {{'onnx.AMDQuarkBFPQuantizeDequantizeOp' op invalid bfp_method attribute value: from_bfp. Supported values are 'to_bfp' and 'to_bfp_prime'.}}
  %0 = "onnx.AMDQuarkBFPQuantizeDequantizeOp"(%arg0) { bfp_method = "from_bfp"}  : (tensor<16x32xf32>) -> tensor<16x32xf32>
  return %0 : tensor<16x32xf32>
}

// -----

func.func @test_bfp_quant_dequant_wrong_rounding_mode(%arg0: tensor<16x32xf32>) -> tensor<16x32xf32> {
  // expected-error @+1 {{'onnx.AMDQuarkBFPQuantizeDequantizeOp' op invalid rounding_mode attribute value: 4. Supported values are 0 for rounding half away from zero, 1 for rounding half upward and 2 for rounding half to even.}}
  %0 = "onnx.AMDQuarkBFPQuantizeDequantizeOp"(%arg0) { rounding_mode = 4: si64 }  : (tensor<16x32xf32>) -> tensor<16x32xf32>
  return %0 : tensor<16x32xf32>
}

// -----

func.func @test_bfp_quant_dequant_axis_positive_out_of_range(%arg0: tensor<16x32xf32>) -> tensor<16x32xf32> {
  // expected-error @+1 {{'onnx.AMDQuarkBFPQuantizeDequantizeOp' op axis attribute value 2 is out of range [-2, 2)}}
  %0 = "onnx.AMDQuarkBFPQuantizeDequantizeOp"(%arg0) { axis = 2: si64 }  : (tensor<16x32xf32>) -> tensor<16x32xf32>
  return %0 : tensor<16x32xf32>
}

// -----

func.func @test_bfp_quant_dequant_axis_negative_out_of_range(%arg0: tensor<16x32xf32>) -> tensor<16x32xf32> {
  // expected-error @+1 {{'onnx.AMDQuarkBFPQuantizeDequantizeOp' op axis attribute value -3 is out of range [-2, 2)}}
  %0 = "onnx.AMDQuarkBFPQuantizeDequantizeOp"(%arg0) { axis = -3: si64 }  : (tensor<16x32xf32>) -> tensor<16x32xf32>
  return %0 : tensor<16x32xf32>
}

// -----

// COM: Unsigned index tensors use [0, s-1] bounds instead of [-s, s-1].
func.func @test_gather_elements_verifier_ui16_oob(%arg0 : tensor<3xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{onnx.GatherElements: 'indices' value is 3, accepted range is [0, 2]}}
  %indices = "onnx.Constant"() {value = dense<[3]> : tensor<1xui16>} : () -> tensor<1xui16>
  %1 = "onnx.GatherElements"(%arg0, %indices) {axis = 0 : si64} : (tensor<3xf32>, tensor<1xui16>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_gatherND_verifier_ui16_oob(%arg0 : tensor<3x4x4x4xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{onnx.GatherND: 'indices[0]' value is 3, accepted range is [0, 2]}}
  %indices = "onnx.Constant"() {value = dense<[[3, 0], [0, 1], [1, 2]]> : tensor<3x2xui16>} : () -> tensor<3x2xui16>
  %1 = "onnx.GatherND"(%arg0, %indices) : (tensor<3x4x4x4xf32>, tensor<3x2xui16>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_scatterelements_verifier_ui16_oob(%arg0 : tensor<3xf32>, %arg1 : tensor<3xf32>) -> tensor<*xf32> {
  // expected-error @+2 {{onnx.ScatterElements: 'indices' value is 3, accepted range is [0, 2]}}
  %indices = "onnx.Constant"() {value = dense<[3]> : tensor<1xui16>} : () -> tensor<1xui16>
  %1 = "onnx.ScatterElements"(%arg0, %indices, %arg1) {axis = 0 : si64} : (tensor<3xf32>, tensor<1xui16>, tensor<3xf32>)  -> tensor<*xf32>
  "onnx.Return"(%1) : (tensor<*xf32>) -> ()
}

// -----

func.func @test_argmax_verifier_ui16_axis_dim_oob(%arg0 : tensor<2x70000xf32>) -> tensor<2xui16> {
  // expected-error @+1 {{onnx.ArgMax: 'reduced' value is 69999, accepted range is [0, 65535]}}
  %1 = "onnx.ArgMax"(%arg0) {axis = 1 : si64, keepdims = 0 : si64} : (tensor<2x70000xf32>) -> tensor<2xui16>
  "onnx.Return"(%1) : (tensor<2xui16>) -> ()
}

// -----

func.func @test_argmin_verifier_ui16_axis_dim_oob(%arg0 : tensor<2x70000xf32>) -> tensor<2xui16> {
  // expected-error @+1 {{onnx.ArgMin: 'reduced' value is 69999, accepted range is [0, 65535]}}
  %1 = "onnx.ArgMin"(%arg0) {axis = 1 : si64, keepdims = 0 : si64} : (tensor<2x70000xf32>) -> tensor<2xui16>
  "onnx.Return"(%1) : (tensor<2xui16>) -> ()
}

// -----

// Tile: repeats must be 1-D
func.func @test_tile_repeats_not_1d(%arg0 : tensor<2x3xf32>, %arg1 : tensor<2x3xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.Tile' op repeats must be a 1D tensor}}
  %0 = "onnx.Tile"(%arg0, %arg1) : (tensor<2x3xf32>, tensor<2x3xi64>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

// Tile: repeats length must match input rank
func.func @test_tile_repeats_length_mismatch(%arg0 : tensor<2x3xf32>, %arg1 : tensor<3xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{'onnx.Tile' op repeats length must equal input rank}}
  %0 = "onnx.Tile"(%arg0, %arg1) : (tensor<2x3xf32>, tensor<3xi64>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

// Tile: output rank must equal input rank
func.func @test_tile_output_rank_mismatch(%arg0 : tensor<2x3xf32>, %arg1 : tensor<2xi64>) -> tensor<6x6x6xf32> {
  // expected-error @+1 {{'onnx.Tile' op output rank must equal input rank}}
  %0 = "onnx.Tile"(%arg0, %arg1) : (tensor<2x3xf32>, tensor<2xi64>) -> tensor<6x6x6xf32>
  "onnx.Return"(%0) : (tensor<6x6x6xf32>) -> ()
}

// -----

// Tile: output dimension mismatch
func.func @test_tile_output_dim_mismatch(%arg0 : tensor<2x3xf32>) -> tensor<4x7xf32> {
  %repeats = onnx.Constant dense<[2, 2]> : tensor<2xi64>
  // expected-error @+1 {{'onnx.Tile' op output dimension 1 must be 3 * 2, got 7}}
  %0 = "onnx.Tile"(%arg0, %repeats) : (tensor<2x3xf32>, tensor<2xi64>) -> tensor<4x7xf32>
  "onnx.Return"(%0) : (tensor<4x7xf32>) -> ()
}

// -----

// Floating-point and unsigned 64-bit indices remain outside the index contract.

func.func @gather_invalid_f32(%data: tensor<4xf32>, %indices: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.Gather' op operand #1 must be}}
  %result = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xf32>) -> tensor<2xf32>
  "onnx.Return"(%result) : (tensor<2xf32>) -> ()
}

// -----

func.func @gather_nd_invalid_f32(%data: tensor<4xf32>, %indices: tensor<2x1xf32>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.GatherND' op operand #1 must be}}
  %result = "onnx.GatherND"(%data, %indices) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xf32>) -> tensor<2xf32>
  "onnx.Return"(%result) : (tensor<2xf32>) -> ()
}

// -----

func.func @gather_elements_invalid_f32(%data: tensor<4xf32>, %indices: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.GatherElements' op operand #1 must be}}
  %result = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xf32>) -> tensor<2xf32>
  "onnx.Return"(%result) : (tensor<2xf32>) -> ()
}

// -----

func.func @scatter_invalid_f32(%data: tensor<4xf32>, %indices: tensor<2xf32>, %updates: tensor<2xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'onnx.Scatter' op operand #1 must be}}
  %result = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
  "onnx.Return"(%result) : (tensor<4xf32>) -> ()
}

// -----

func.func @scatter_nd_invalid_f32(%data: tensor<4xf32>, %indices: tensor<2x1xf32>, %updates: tensor<2xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'onnx.ScatterND' op operand #1 must be}}
  %result = "onnx.ScatterND"(%data, %indices, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xf32>, tensor<2xf32>) -> tensor<4xf32>
  "onnx.Return"(%result) : (tensor<4xf32>) -> ()
}

// -----

func.func @scatter_elements_invalid_f32(%data: tensor<4xf32>, %indices: tensor<2xf32>, %updates: tensor<2xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'onnx.ScatterElements' op operand #1 must be}}
  %result = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
  "onnx.Return"(%result) : (tensor<4xf32>) -> ()
}

// -----

func.func @gather_invalid_ui64(%data: tensor<4xf32>, %indices: tensor<2xui64>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.Gather' op operand #1 must be}}
  %result = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui64>) -> tensor<2xf32>
  "onnx.Return"(%result) : (tensor<2xf32>) -> ()
}

// -----

func.func @gather_nd_invalid_ui64(%data: tensor<4xf32>, %indices: tensor<2x1xui64>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.GatherND' op operand #1 must be}}
  %result = "onnx.GatherND"(%data, %indices) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xui64>) -> tensor<2xf32>
  "onnx.Return"(%result) : (tensor<2xf32>) -> ()
}

// -----

func.func @gather_elements_invalid_ui64(%data: tensor<4xf32>, %indices: tensor<2xui64>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.GatherElements' op operand #1 must be}}
  %result = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui64>) -> tensor<2xf32>
  "onnx.Return"(%result) : (tensor<2xf32>) -> ()
}

// -----

func.func @scatter_invalid_ui64(%data: tensor<4xf32>, %indices: tensor<2xui64>, %updates: tensor<2xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'onnx.Scatter' op operand #1 must be}}
  %result = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui64>, tensor<2xf32>) -> tensor<4xf32>
  "onnx.Return"(%result) : (tensor<4xf32>) -> ()
}

// -----

func.func @scatter_nd_invalid_ui64(%data: tensor<4xf32>, %indices: tensor<2x1xui64>, %updates: tensor<2xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'onnx.ScatterND' op operand #1 must be}}
  %result = "onnx.ScatterND"(%data, %indices, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xui64>, tensor<2xf32>) -> tensor<4xf32>
  "onnx.Return"(%result) : (tensor<4xf32>) -> ()
}

// -----

func.func @scatter_elements_invalid_ui64(%data: tensor<4xf32>, %indices: tensor<2xui64>, %updates: tensor<2xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'onnx.ScatterElements' op operand #1 must be}}
  %result = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xui64>, tensor<2xf32>) -> tensor<4xf32>
  "onnx.Return"(%result) : (tensor<4xf32>) -> ()
}

// -----

// Reject rounding modes outside the ONNX E8M0 conversion modes.
func.func @cast_invalid_round_mode(%input: tensor<4xf32>, %target: tensor<1xf8E8M0FNU>) -> tensor<4xf8E8M0FNU> {
  // expected-error@+1 {{round_mode must be 'up', 'down', or 'nearest'}}
  %result = "onnx.Cast"(%input) {round_mode = "invalid", to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %result : tensor<4xf8E8M0FNU>
}

// -----

// Reject rounding modes outside the ONNX E8M0 conversion modes.
func.func @castlike_invalid_round_mode(%input: tensor<4xf32>, %target: tensor<1xf8E8M0FNU>) -> tensor<4xf8E8M0FNU> {
  // expected-error@+1 {{round_mode must be 'up', 'down', or 'nearest'}}
  %result = "onnx.CastLike"(%input, %target) {round_mode = "invalid"} : (tensor<4xf32>, tensor<1xf8E8M0FNU>) -> tensor<4xf8E8M0FNU>
  return %result : tensor<4xf8E8M0FNU>
}

// -----

// CastLike 25 does not include Cast 28's FP6 type support.
func.func @castlike_fp6_target(%input: tensor<4xf32>, %target: tensor<1xf6E2M3FN>) -> tensor<4xf6E2M3FN> {
  // expected-error@+1 {{'onnx.CastLike' op operand #1 must be}}
  %result = "onnx.CastLike"(%input, %target) : (tensor<4xf32>, tensor<1xf6E2M3FN>) -> tensor<4xf6E2M3FN>
  return %result : tensor<4xf6E2M3FN>
}
