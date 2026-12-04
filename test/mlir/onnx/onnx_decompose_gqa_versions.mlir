// RUN: onnx-mlir-opt --decompose-onnx="enable-groupqueryattention-decompose=true" %s -split-input-file | FileCheck %s

// The 1.31 seven-input form still decomposes to Attention.
func.func @legacy(%q: tensor<1x1x8xf32>, %k: tensor<1x1x4xf32>, %v: tensor<1x1x4xf32>, %pk: tensor<1x1x4x4xf32>, %pv: tensor<1x1x4x4xf32>, %seq: tensor<1xi32>, %total: tensor<i32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %out:3 = "onnx.Custom"(%q, %k, %v, %pk, %pv, %seq, %total) {domain_name = "com.microsoft", function_name = "GroupQueryAttention", num_heads = 2 : si64, kv_num_heads = 1 : si64} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>, tensor<1xi32>, tensor<i32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>)
  return %out#0, %out#1, %out#2 : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
}
// CHECK-LABEL:  func.func @legacy
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x1x8xf32>, [[PARAM_1_:%.+]]: tensor<1x1x4xf32>, [[PARAM_2_:%.+]]: tensor<1x1x4xf32>, [[PARAM_3_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_4_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_5_:%.+]]: tensor<1xi32>, [[PARAM_6_:%.+]]: tensor<i32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0xFF800000> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<[1, 1, 1, 5]> : tensor<4xi64>
// CHECK-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<5> : tensor<1xi64>
// CHECK-DAG:       [[VAR_4_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_5_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_6_:%.+]] = onnx.Constant dense<1> : tensor<4xi64>
// CHECK-DAG:       [[VAR_7_:%.+]] = "onnx.Cast"([[PARAM_5_]]) {saturate = 1 : si64, to = i64} : (tensor<1xi32>) -> tensor<1xi64>
// CHECK:           [[VAR_8_:%.+]] = "onnx.Reshape"([[VAR_7_]], [[VAR_6_]]) {allowzero = 0 : si64} : (tensor<1xi64>, tensor<4xi64>) -> tensor<1x1x1x1xi64>
// CHECK-DAG:       [[VAR_9_:%.+]] = "onnx.Add"([[VAR_8_]], [[VAR_5_]]) : (tensor<1x1x1x1xi64>, tensor<1xi64>) -> tensor<1x1x1x1xi64>
// CHECK-DAG:       [[VAR_10_:%.+]] = "onnx.Range"([[VAR_4_]], [[VAR_3_]], [[VAR_5_]]) : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<5xi64>
// CHECK:           [[VAR_11_:%.+]] = "onnx.Reshape"([[VAR_10_]], [[VAR_2_]]) {allowzero = 0 : si64} : (tensor<5xi64>, tensor<4xi64>) -> tensor<1x1x1x5xi64>
// CHECK-DAG:       [[VAR_12_:%.+]] = "onnx.Less"([[VAR_11_]], [[VAR_9_]]) : (tensor<1x1x1x5xi64>, tensor<1x1x1x1xi64>) -> tensor<1x1x1x5xi1>
// CHECK-DAG:       [[VAR_13_:%.+]] = "onnx.Range"([[VAR_4_]], [[VAR_5_]], [[VAR_5_]]) : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK:           [[VAR_14_:%.+]] = "onnx.Add"([[VAR_13_]], [[VAR_3_]]) : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK:           [[VAR_15_:%.+]] = "onnx.Reshape"([[VAR_14_]], [[VAR_6_]]) {allowzero = 0 : si64} : (tensor<1xi64>, tensor<4xi64>) -> tensor<1x1x1x1xi64>
// CHECK:           [[VAR_16_:%.+]] = "onnx.Less"([[VAR_11_]], [[VAR_15_]]) : (tensor<1x1x1x5xi64>, tensor<1x1x1x1xi64>) -> tensor<1x1x1x5xi1>
// CHECK:           [[VAR_17_:%.+]] = "onnx.And"([[VAR_12_]], [[VAR_16_]]) : (tensor<1x1x1x5xi1>, tensor<1x1x1x5xi1>) -> tensor<1x1x1x5xi1>
// CHECK:           [[VAR_18_:%.+]] = "onnx.Where"([[VAR_17_]], [[VAR_1_]], [[VAR_0_]]) : (tensor<1x1x1x5xi1>, tensor<f32>, tensor<f32>) -> tensor<1x1x1x5xf32>
// CHECK:           [[VAR_Y_:%.+]], [[VAR_present_key_:%.+]], [[VAR_present_value_:%.+]], [[VAR_qk_matmul_output_:%.+]] = "onnx.Attention"([[PARAM_0_]], [[PARAM_1_]], [[PARAM_2_]], [[VAR_18_]], [[PARAM_3_]], [[PARAM_4_]]) {is_causal = 0 : si64, kv_num_heads = 1 : si64, q_num_heads = 2 : si64, qk_matmul_output_mode = 0 : si64, softcap = 0.000000e+00 : f32} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x1x5xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>, none)
// CHECK:           return [[VAR_Y_]], [[VAR_present_key_]], [[VAR_present_value_]] : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
// CHECK:         }

// -----

// The 1.32 form with an omitted query length and separate epsilon attributes still decomposes.
func.func @v132_none(%q: tensor<1x1x8xf32>, %k: tensor<1x1x4xf32>, %v: tensor<1x1x4xf32>, %pk: tensor<1x1x4x4xf32>, %pv: tensor<1x1x4x4xf32>, %seq: tensor<1xi32>, %total: tensor<i32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %out:3 = "onnx.Custom"(%q, %k, %v, %pk, %pv, %seq, %total, %none, %none, %none, %none, %none, %none, %none, %none, %none, %none) {domain_name = "com.microsoft", function_name = "GroupQueryAttention", num_heads = 2 : si64, kv_num_heads = 1 : si64, q_norm_epsilon = 1.0e-6 : f32, k_norm_epsilon = 2.0e-6 : f32} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>, tensor<1xi32>, tensor<i32>, none, none, none, none, none, none, none, none, none, none) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>)
  return %out#0, %out#1, %out#2 : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
}
// CHECK-LABEL:  func.func @v132_none
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x1x8xf32>, [[PARAM_1_:%.+]]: tensor<1x1x4xf32>, [[PARAM_2_:%.+]]: tensor<1x1x4xf32>, [[PARAM_3_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_4_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_5_:%.+]]: tensor<1xi32>, [[PARAM_6_:%.+]]: tensor<i32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0xFF800000> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_2_:%.+]] = onnx.Constant dense<[1, 1, 1, 5]> : tensor<4xi64>
// CHECK-DAG:       [[VAR_3_:%.+]] = onnx.Constant dense<5> : tensor<1xi64>
// CHECK-DAG:       [[VAR_4_:%.+]] = onnx.Constant dense<0> : tensor<1xi64>
// CHECK-DAG:       [[VAR_5_:%.+]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK-DAG:       [[VAR_6_:%.+]] = onnx.Constant dense<1> : tensor<4xi64>
// CHECK-DAG:       [[VAR_7_:%.+]] = "onnx.Cast"([[PARAM_5_]]) {saturate = 1 : si64, to = i64} : (tensor<1xi32>) -> tensor<1xi64>
// CHECK:           [[VAR_8_:%.+]] = "onnx.Reshape"([[VAR_7_]], [[VAR_6_]]) {allowzero = 0 : si64} : (tensor<1xi64>, tensor<4xi64>) -> tensor<1x1x1x1xi64>
// CHECK-DAG:       [[VAR_9_:%.+]] = "onnx.Add"([[VAR_8_]], [[VAR_5_]]) : (tensor<1x1x1x1xi64>, tensor<1xi64>) -> tensor<1x1x1x1xi64>
// CHECK-DAG:       [[VAR_10_:%.+]] = "onnx.Range"([[VAR_4_]], [[VAR_3_]], [[VAR_5_]]) : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<5xi64>
// CHECK:           [[VAR_11_:%.+]] = "onnx.Reshape"([[VAR_10_]], [[VAR_2_]]) {allowzero = 0 : si64} : (tensor<5xi64>, tensor<4xi64>) -> tensor<1x1x1x5xi64>
// CHECK-DAG:       [[VAR_12_:%.+]] = "onnx.Less"([[VAR_11_]], [[VAR_9_]]) : (tensor<1x1x1x5xi64>, tensor<1x1x1x1xi64>) -> tensor<1x1x1x5xi1>
// CHECK-DAG:       [[VAR_13_:%.+]] = "onnx.Range"([[VAR_4_]], [[VAR_5_]], [[VAR_5_]]) : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK:           [[VAR_14_:%.+]] = "onnx.Add"([[VAR_13_]], [[VAR_3_]]) : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
// CHECK:           [[VAR_15_:%.+]] = "onnx.Reshape"([[VAR_14_]], [[VAR_6_]]) {allowzero = 0 : si64} : (tensor<1xi64>, tensor<4xi64>) -> tensor<1x1x1x1xi64>
// CHECK:           [[VAR_16_:%.+]] = "onnx.Less"([[VAR_11_]], [[VAR_15_]]) : (tensor<1x1x1x5xi64>, tensor<1x1x1x1xi64>) -> tensor<1x1x1x5xi1>
// CHECK:           [[VAR_17_:%.+]] = "onnx.And"([[VAR_12_]], [[VAR_16_]]) : (tensor<1x1x1x5xi1>, tensor<1x1x1x5xi1>) -> tensor<1x1x1x5xi1>
// CHECK:           [[VAR_18_:%.+]] = "onnx.Where"([[VAR_17_]], [[VAR_1_]], [[VAR_0_]]) : (tensor<1x1x1x5xi1>, tensor<f32>, tensor<f32>) -> tensor<1x1x1x5xf32>
// CHECK:           [[VAR_Y_:%.+]], [[VAR_present_key_:%.+]], [[VAR_present_value_:%.+]], [[VAR_qk_matmul_output_:%.+]] = "onnx.Attention"([[PARAM_0_]], [[PARAM_1_]], [[PARAM_2_]], [[VAR_18_]], [[PARAM_3_]], [[PARAM_4_]]) {is_causal = 0 : si64, kv_num_heads = 1 : si64, q_num_heads = 2 : si64, qk_matmul_output_mode = 0 : si64, softcap = 0.000000e+00 : f32} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x1x5xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>, none)
// CHECK:           return [[VAR_Y_]], [[VAR_present_key_]], [[VAR_present_value_]] : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
// CHECK:         }

// -----

// A supplied query length preserves the custom op for right-padded chunk execution.
func.func @v132_query(%q: tensor<1x1x8xf32>, %k: tensor<1x1x4xf32>, %v: tensor<1x1x4xf32>, %pk: tensor<1x1x4x4xf32>, %pv: tensor<1x1x4x4xf32>, %seq: tensor<1xi32>, %total: tensor<i32>, %lengths: tensor<1xi32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %out:3 = "onnx.Custom"(%q, %k, %v, %pk, %pv, %seq, %total, %none, %none, %none, %none, %none, %none, %none, %none, %none, %lengths) {domain_name = "com.microsoft", function_name = "GroupQueryAttention", num_heads = 2 : si64, kv_num_heads = 1 : si64} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>, tensor<1xi32>, tensor<i32>, none, none, none, none, none, none, none, none, none, tensor<1xi32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>)
  return %out#0, %out#1, %out#2 : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
}
// CHECK-LABEL:  func.func @v132_query
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x1x8xf32>, [[PARAM_1_:%.+]]: tensor<1x1x4xf32>, [[PARAM_2_:%.+]]: tensor<1x1x4xf32>, [[PARAM_3_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_4_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_5_:%.+]]: tensor<1xi32>, [[PARAM_6_:%.+]]: tensor<i32>, [[PARAM_7_:%.+]]: tensor<1xi32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
// CHECK:           [[VAR_0_:%.+]] = "onnx.NoValue"() {value} : () -> none
// CHECK:           [[VAR_1_:%.+]]:3 = "onnx.Custom"([[PARAM_0_]], [[PARAM_1_]], [[PARAM_2_]], [[PARAM_3_]], [[PARAM_4_]], [[PARAM_5_]], [[PARAM_6_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[PARAM_7_]]) {domain_name = "com.microsoft", function_name = "GroupQueryAttention", kv_num_heads = 1 : si64, num_heads = 2 : si64} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>, tensor<1xi32>, tensor<i32>, none, none, none, none, none, none, none, none, none, tensor<1xi32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>)
// CHECK:           return [[VAR_1_]]#0, [[VAR_1_]]#1, [[VAR_1_]]#2 : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
// CHECK:         }

// -----

// Q/K normalization weights and separate epsilon attributes remain on the custom op.
func.func @v132_norm(%q: tensor<1x1x8xf32>, %k: tensor<1x1x4xf32>, %v: tensor<1x1x4xf32>, %pk: tensor<1x1x4x4xf32>, %pv: tensor<1x1x4x4xf32>, %seq: tensor<1xi32>, %total: tensor<i32>, %norm: tensor<4xf32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %out:3 = "onnx.Custom"(%q, %k, %v, %pk, %pv, %seq, %total, %none, %none, %none, %none, %none, %none, %none, %norm, %norm) {domain_name = "com.microsoft", function_name = "GroupQueryAttention", num_heads = 2 : si64, kv_num_heads = 1 : si64, q_norm_epsilon = 1.0e-6 : f32, k_norm_epsilon = 2.0e-6 : f32} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>, tensor<1xi32>, tensor<i32>, none, none, none, none, none, none, none, tensor<4xf32>, tensor<4xf32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>)
  return %out#0, %out#1, %out#2 : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
}
// CHECK-LABEL:  func.func @v132_norm
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x1x8xf32>, [[PARAM_1_:%.+]]: tensor<1x1x4xf32>, [[PARAM_2_:%.+]]: tensor<1x1x4xf32>, [[PARAM_3_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_4_:%.+]]: tensor<1x1x4x4xf32>, [[PARAM_5_:%.+]]: tensor<1xi32>, [[PARAM_6_:%.+]]: tensor<i32>, [[PARAM_7_:%.+]]: tensor<4xf32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>) {
// CHECK:           [[VAR_0_:%.+]] = "onnx.NoValue"() {value} : () -> none
// CHECK:           [[VAR_1_:%.+]]:3 = "onnx.Custom"([[PARAM_0_]], [[PARAM_1_]], [[PARAM_2_]], [[PARAM_3_]], [[PARAM_4_]], [[PARAM_5_]], [[PARAM_6_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[VAR_0_]], [[PARAM_7_]], [[PARAM_7_]]) {domain_name = "com.microsoft", function_name = "GroupQueryAttention", k_norm_epsilon = 2.000000e-06 : f32, kv_num_heads = 1 : si64, num_heads = 2 : si64, q_norm_epsilon = 9.99999997E-7 : f32} : (tensor<1x1x8xf32>, tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>, tensor<1xi32>, tensor<i32>, none, none, none, none, none, none, none, tensor<4xf32>, tensor<4xf32>) -> (tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>)
// CHECK:           return [[VAR_1_]]#0, [[VAR_1_]]#1, [[VAR_1_]]#2 : tensor<1x1x8xf32>, tensor<1x1x5x4xf32>, tensor<1x1x5x4xf32>
// CHECK:         }
