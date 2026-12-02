// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --constprop-onnx %s | FileCheck %s

module {
func.func @all_false() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[["original_indices", ["IntegerCast", [3], i64, i32]]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}
func.func @own_endpoint() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[["original_indices", ["IntegerCast", [3], i64, i32]]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) {ResultNames=["where_output"]} : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}
func.func @branch_veto() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[[""]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}
func.func @branch_alias() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[["selected_branch", ["IntegerCast", [3], i64, i32]]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}
func.func @all_true() -> tensor<3xi32> {
 %cond = onnx.Constant dense<true> : tensor<3xi1>
 %lhs = onnx.Constant {ResultNames=["true_branch"]} dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[["original_indices", ["IntegerCast", [3], i64, i32]]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}

func.func @mixed_condition() -> tensor<3xi32> {
 %cond = onnx.Constant dense<[false,true,false]> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[["original_indices", ["IntegerCast", [3], i64, i32]]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}

func.func @broadcast_branch() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=["scalar_branch"]} dense<3> : tensor<i32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) : (tensor<3xi1>,tensor<3xi32>,tensor<i32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}

func.func @malformed_branch() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames="malformed"} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}

func.func @own_endpoint_branch_veto() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[[""]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) {ResultNames=["where_output"]} : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}

func.func @own_result_veto() -> tensor<3xi32> {
 %cond = onnx.Constant dense<false> : tensor<3xi1>
 %lhs = onnx.Constant dense<[8,11,15]> : tensor<3xi32>
 %rhs = onnx.Constant {ResultNames=[["original_indices", ["IntegerCast", [3], i64, i32]]]} dense<[0,3,7]> : tensor<3xi32>
 %w = "onnx.Where"(%cond,%lhs,%rhs) {ResultNames=[[""]]} : (tensor<3xi1>,tensor<3xi32>,tensor<3xi32>) -> tensor<3xi32>
 return %w : tensor<3xi32>
}
}

// CHECK-LABEL: func.func @all_false(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [["original_indices", ["IntegerCast", [3], i64, i32]]]
// CHECK-SAME{LITERAL}: dense<[0, 3, 7]> : tensor<3xi32>
// CHECK: return

// CHECK-LABEL: func.func @own_endpoint(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = ["where_output"]
// CHECK-SAME{LITERAL}: dense<[0, 3, 7]> : tensor<3xi32>
// CHECK: return

// CHECK-LABEL: func.func @branch_veto(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK-SAME{LITERAL}: dense<[0, 3, 7]> : tensor<3xi32>
// CHECK: return

// CHECK-LABEL: func.func @branch_alias(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [["selected_branch", ["IntegerCast", [3], i64, i32]]]
// CHECK-SAME{LITERAL}: dense<[0, 3, 7]> : tensor<3xi32>
// CHECK: return

// CHECK-LABEL: func.func @all_true(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = ["true_branch"]
// CHECK-SAME{LITERAL}: dense<[8, 11, 15]> : tensor<3xi32>
// CHECK: return

// CHECK-LABEL: func.func @mixed_condition(
// CHECK: onnx.Constant dense<[0, 11, 7]> : tensor<3xi32>
// CHECK-NOT: ResultNames
// CHECK: return

// CHECK-LABEL: func.func @broadcast_branch(
// CHECK: onnx.Constant dense<3> : tensor<3xi32>
// CHECK-NOT: ResultNames
// CHECK: return

// CHECK-LABEL: func.func @malformed_branch(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK-SAME{LITERAL}: dense<[0, 3, 7]> : tensor<3xi32>
// CHECK: return

// CHECK-LABEL: func.func @own_endpoint_branch_veto(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = ["where_output"]
// CHECK-SAME{LITERAL}: dense<[0, 3, 7]> : tensor<3xi32>
// CHECK: return

// CHECK-LABEL: func.func @own_result_veto(
// CHECK: onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK-SAME{LITERAL}: dense<[0, 3, 7]> : tensor<3xi32>
// CHECK: return
