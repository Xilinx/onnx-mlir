// Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt -onnx-cse %s -split-input-file | FileCheck %s

// COM: Test ONNX CSE pass with ONNX operations to remove common sub-expressions.
func.func @test_cse(%arg0: tensor<*xf32>) -> tensor<*xf32> {
  %0 = "onnx.Log"(%arg0) : (tensor<*xf32>) -> tensor<*xf32>
  %1 = "onnx.Tanh"(%0) : (tensor<*xf32>) -> tensor<*xf32>
  %2 = "onnx.Tanh"(%0) : (tensor<*xf32>) -> tensor<*xf32>
  %3 = "onnx.Add"(%0, %1) : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
  onnx.Return %3 : tensor<*xf32>
  // CHECK-LABEL: test_cse
  // CHECK-NEXT: "onnx.Log"
  // CHECK-COUNT-1: "onnx.Tanh"
  // CHECK-NEXT: "onnx.Add"
}

// -----

func.func @test_cse_noattrs() -> (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) {
  %0 = onnx.Constant dense<0> : tensor<i8>
  %1 = onnx.Constant dense<127> : tensor<64xi8>
  %2 = onnx.Constant dense<0.00787401571> : tensor<f32>
  %3 = "onnx.DequantizeLinear"(%1, %2, %0) {axis = 1 : si64, block_size = 0 : si64, onnx_node_name = "a"} : (tensor<64xi8>, tensor<f32>, tensor<i8>) -> tensor<64xf32>
  %4 = "onnx.DequantizeLinear"(%1, %2, %0) {axis = 1 : si64, block_size = 0 : si64, onnx_node_name = "b"} : (tensor<64xi8>, tensor<f32>, tensor<i8>) -> tensor<64xf32>
  %5 = "onnx.DequantizeLinear"(%1, %2, %0) {axis = 1 : si64, block_size = 0 : si64, onnx_node_name = "c"} : (tensor<64xi8>, tensor<f32>, tensor<i8>) -> tensor<64xf32>
  return %3, %4, %5 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>

  // CHECK-LABEL: test_cse_noattrs
  // CHECK-COUNT-1: [[DQ:%[0-9]+]] = "onnx.DequantizeLinear"
  // CHECK-NEXT: return [[DQ]], [[DQ]], [[DQ]]
}

// -----

func.func @diff_attrs(%arg0: tensor<f32>) -> tensor<f32> {
  %0 = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %1 = onnx.Constant dense<2.000000e+00> : tensor<f32>
  %2 = "onnx.LeakyRelu"(%arg0) {alpha = 1.000000e-01 : f32} : (tensor<f32>) -> tensor<f32>
  %3 = "onnx.LeakyRelu"(%arg0) {alpha = 2.000000e-01 : f32} : (tensor<f32>) -> tensor<f32>
  %4 = "onnx.Add"(%2, %0) {ResultNames = ["add1_out"], onnx_node_name = "add1"} : (tensor<f32>, tensor<f32>) -> tensor<f32>
  %5 = "onnx.Add"(%3, %1) {ResultNames = ["add2_out"], onnx_node_name = "add2"} : (tensor<f32>, tensor<f32>) -> tensor<f32>
  %6 = "onnx.Add"(%4, %5) {ResultNames = ["final_add_out"], onnx_node_name = "final_add"} : (tensor<f32>, tensor<f32>) -> tensor<f32>
  return %6 : tensor<f32>

  // CHECK-LABEL: @diff_attrs
  // CHECK-COUNT-2: onnx.Constant
  // CHECK-COUNT-2: "onnx.LeakyRelu"
  // CHECK-COUNT-3: "onnx.Add"
}

// -----

func.func @different_captures(%cond: tensor<i1>, %a: tensor<2xf32>, %b: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %first = "onnx.If"(%cond) ({
    onnx.Yield %a : tensor<2xf32>
  }, {
    onnx.Yield %a : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  %second = "onnx.If"(%cond) ({
    onnx.Yield %b : tensor<2xf32>
  }, {
    onnx.Yield %b : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  return %first, %second : tensor<2xf32>, tensor<2xf32>
}

// CHECK-LABEL: func.func @different_captures
// CHECK-SAME: (%[[COND:[^:]+]]: tensor<i1>, %[[A:[^:]+]]: tensor<2xf32>, %[[B:[^:]+]]: tensor<2xf32>)
// CHECK: %[[FIRST:[^ ]+]] = "onnx.If"(%[[COND]])
// CHECK-NEXT: onnx.Yield %[[A]] : tensor<2xf32>
// CHECK: %[[SECOND:[^ ]+]] = "onnx.If"(%[[COND]])
// CHECK-NEXT: onnx.Yield %[[B]] : tensor<2xf32>
// CHECK: return %[[FIRST]], %[[SECOND]] : tensor<2xf32>, tensor<2xf32>

// -----

func.func @equivalent_regions(%cond: tensor<i1>, %a: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %first = "onnx.If"(%cond) ({
    onnx.Yield %a : tensor<2xf32>
  }, {
    onnx.Yield %a : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  %second = "onnx.If"(%cond) ({
    onnx.Yield %a : tensor<2xf32>
  }, {
    onnx.Yield %a : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  return %first, %second : tensor<2xf32>, tensor<2xf32>
}

// CHECK-LABEL: func.func @equivalent_regions
// CHECK: %[[SAME:[^ ]+]] = "onnx.If"
// CHECK-NOT: "onnx.If"
// CHECK: return %[[SAME]], %[[SAME]] : tensor<2xf32>, tensor<2xf32>

// -----

func.func @different_region_attributes(%cond: tensor<i1>, %a: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %first = "onnx.If"(%cond) ({
    %x = "onnx.LeakyRelu"(%a) {alpha = 0.1 : f32} : (tensor<2xf32>) -> tensor<2xf32>
    onnx.Yield %x : tensor<2xf32>
  }, {
    onnx.Yield %a : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  %second = "onnx.If"(%cond) ({
    %x = "onnx.LeakyRelu"(%a) {alpha = 0.2 : f32} : (tensor<2xf32>) -> tensor<2xf32>
    onnx.Yield %x : tensor<2xf32>
  }, {
    onnx.Yield %a : tensor<2xf32>
  }) : (tensor<i1>) -> tensor<2xf32>
  return %first, %second : tensor<2xf32>, tensor<2xf32>
}

// CHECK-LABEL: func.func @different_region_attributes
// CHECK: %[[ATTR_FIRST:[^ ]+]] = "onnx.If"
// CHECK: %[[ATTR_SECOND:[^ ]+]] = "onnx.If"
// CHECK: return %[[ATTR_FIRST]], %[[ATTR_SECOND]] : tensor<2xf32>, tensor<2xf32>
