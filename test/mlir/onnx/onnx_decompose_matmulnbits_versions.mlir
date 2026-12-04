// RUN: onnx-mlir-opt --decompose-onnx=enable-matmulnbits-decompose %s -split-input-file | FileCheck %s

// A zero first weight dimension produces zeros with dynamically computed output shape.
func.func @empty_n(%a: tensor<?x16xf32>) -> tensor<?x2xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %b = onnx.Constant dense<> : tensor<0x1x8xui8>
  %scales = onnx.Constant dense<> : tensor<0xf32>
  %out = "onnx.Custom"(%a, %b, %scales) {domain_name = "com.microsoft", function_name = "MatMulNBits", K = 16 : si64, N = 2 : si64, bits = 4 : si64, block_size = 16 : si64} : (tensor<?x16xf32>, tensor<0x1x8xui8>, tensor<0xf32>) -> tensor<?x2xf32>
  return %out : tensor<?x2xf32>
}
// CHECK-LABEL:  func.func @empty_n
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<?x16xf32>) -> tensor<?x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.Shape"([[PARAM_0_]]) {end = 1 : si64, start = 0 : si64} : (tensor<?x16xf32>) -> tensor<1xi64>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Concat"([[VAR_2_]], [[VAR_1_]]) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_3_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<?x2xf32>
// CHECK:           return [[VAR_4_]] : tensor<?x2xf32>
// CHECK:         }

// -----

// A zero block dimension also omits the projection and produces zeros.
func.func @empty_blocks(%a: tensor<?x16xf32>) -> tensor<?x2xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %b = onnx.Constant dense<> : tensor<2x0x8xui8>
  %scales = onnx.Constant dense<> : tensor<0xf32>
  %out = "onnx.Custom"(%a, %b, %scales) {domain_name = "com.microsoft", function_name = "MatMulNBits", K = 16 : si64, N = 2 : si64, bits = 4 : si64, block_size = 16 : si64} : (tensor<?x16xf32>, tensor<2x0x8xui8>, tensor<0xf32>) -> tensor<?x2xf32>
  return %out : tensor<?x2xf32>
}
// CHECK-LABEL:  func.func @empty_blocks
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<?x16xf32>) -> tensor<?x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_2_:%.+]] = "onnx.Shape"([[PARAM_0_]]) {end = 1 : si64, start = 0 : si64} : (tensor<?x16xf32>) -> tensor<1xi64>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Concat"([[VAR_2_]], [[VAR_1_]]) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
// CHECK:           [[VAR_4_:%.+]] = "onnx.Expand"([[VAR_0_]], [[VAR_3_]]) : (tensor<f32>, tensor<2xi64>) -> tensor<?x2xf32>
// CHECK:           return [[VAR_4_]] : tensor<?x2xf32>
// CHECK:         }

// -----

// A zero packed-byte dimension broadcasts the supplied bias to the output shape.
func.func @empty_blob_bias(%a: tensor<?x16xf32>, %bias: tensor<2xf32>) -> tensor<?x2xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %b = onnx.Constant dense<> : tensor<2x1x0xui8>
  %scales = onnx.Constant dense<> : tensor<0xf32>
  %out = "onnx.Custom"(%a, %b, %scales, %none, %none, %bias) {domain_name = "com.microsoft", function_name = "MatMulNBits", K = 16 : si64, N = 2 : si64, bits = 4 : si64, block_size = 16 : si64} : (tensor<?x16xf32>, tensor<2x1x0xui8>, tensor<0xf32>, none, none, tensor<2xf32>) -> tensor<?x2xf32>
  return %out : tensor<?x2xf32>
}
// CHECK-LABEL:  func.func @empty_blob_bias
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<?x16xf32>, [[PARAM_1_:%.+]]: tensor<2xf32>) -> tensor<?x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.Shape"([[PARAM_0_]]) {end = 1 : si64, start = 0 : si64} : (tensor<?x16xf32>) -> tensor<1xi64>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Concat"([[VAR_1_]], [[VAR_0_]]) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
// CHECK:           [[VAR_3_:%.+]] = "onnx.Expand"([[PARAM_1_]], [[VAR_2_]]) : (tensor<2xf32>, tensor<2xi64>) -> tensor<?x2xf32>
// CHECK:           return [[VAR_3_]] : tensor<?x2xf32>
// CHECK:         }

// -----

// Runtime-supplied weights preserve the custom op .
func.func @dynamic_weights(%a: tensor<1x16xf32>, %b: tensor<2x1x8xui8>, %scales: tensor<2x1xf32>) -> tensor<1x2xf32> {
  %out = "onnx.Custom"(%a, %b, %scales) {domain_name = "com.microsoft", function_name = "MatMulNBits", K = 16 : si64, N = 2 : si64, bits = 4 : si64, block_size = 16 : si64} : (tensor<1x16xf32>, tensor<2x1x8xui8>, tensor<2x1xf32>) -> tensor<1x2xf32>
  return %out : tensor<1x2xf32>
}
// CHECK-LABEL:  func.func @dynamic_weights
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x16xf32>, [[PARAM_1_:%.+]]: tensor<2x1x8xui8>, [[PARAM_2_:%.+]]: tensor<2x1xf32>) -> tensor<1x2xf32> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Custom"([[PARAM_0_]], [[PARAM_1_]], [[PARAM_2_]]) {K = 16 : si64, N = 2 : si64, bits = 4 : si64, block_size = 16 : si64, domain_name = "com.microsoft", function_name = "MatMulNBits"} : (tensor<1x16xf32>, tensor<2x1x8xui8>, tensor<2x1xf32>) -> tensor<1x2xf32>
// CHECK:           return [[VAR_0_]] : tensor<1x2xf32>
// CHECK:         }

// -----

// Runtime-supplied zero points preserve the custom op before weight unpacking modifies IR.
func.func @dynamic_zero_points(%a: tensor<1x16xf32>, %zp: tensor<2x1xui8>) -> tensor<1x2xf32> {
  %b = onnx.Constant dense<0> : tensor<2x1x8xui8>
  %scales = onnx.Constant dense<1.0> : tensor<2x1xf32>
  %out = "onnx.Custom"(%a, %b, %scales, %zp) {domain_name = "com.microsoft", function_name = "MatMulNBits", K = 16 : si64, N = 2 : si64, bits = 4 : si64, block_size = 16 : si64} : (tensor<1x16xf32>, tensor<2x1x8xui8>, tensor<2x1xf32>, tensor<2x1xui8>) -> tensor<1x2xf32>
  return %out : tensor<1x2xf32>
}
// CHECK-LABEL:  func.func @dynamic_zero_points
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x16xf32>, [[PARAM_1_:%.+]]: tensor<2x1xui8>) -> tensor<1x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0> : tensor<2x1x8xui8>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<2x1xf32>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Custom"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]], [[PARAM_1_]]) {K = 16 : si64, N = 2 : si64, bits = 4 : si64, block_size = 16 : si64, domain_name = "com.microsoft", function_name = "MatMulNBits"} : (tensor<1x16xf32>, tensor<2x1x8xui8>, tensor<2x1xf32>, tensor<2x1xui8>) -> tensor<1x2xf32>
// CHECK:           return [[VAR_2_]] : tensor<1x2xf32>
// CHECK:         }

// -----

// Prepacked weights with layout 1 preserve the custom op and are not decoded as ordinary packed weights.
func.func @prepacked_layout_1(%a: tensor<1x64xf32>) -> tensor<1x2xf32> {
  %b = onnx.Constant dense<0> : tensor<2x1x32xui8>
  %scales = onnx.Constant dense<1.0> : tensor<2x1xf32>
  %out = "onnx.Custom"(%a, %b, %scales) {domain_name = "com.microsoft", function_name = "MatMulNBits", K = 64 : si64, N = 2 : si64, bits = 4 : si64, block_size = 64 : si64, weight_prepacked = 1 : si64} : (tensor<1x64xf32>, tensor<2x1x32xui8>, tensor<2x1xf32>) -> tensor<1x2xf32>
  return %out : tensor<1x2xf32>
}
// CHECK-LABEL:  func.func @prepacked_layout_1
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x64xf32>) -> tensor<1x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0> : tensor<2x1x32xui8>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<2x1xf32>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Custom"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]]) {K = 64 : si64, N = 2 : si64, bits = 4 : si64, block_size = 64 : si64, domain_name = "com.microsoft", function_name = "MatMulNBits", weight_prepacked = 1 : si64} : (tensor<1x64xf32>, tensor<2x1x32xui8>, tensor<2x1xf32>) -> tensor<1x2xf32>
// CHECK:           return [[VAR_2_]] : tensor<1x2xf32>
// CHECK:         }

// -----

// Prepacked weights with layout 2 preserve the custom op and are not decoded as ordinary packed weights.
func.func @prepacked_layout_2(%a: tensor<1x64xf32>) -> tensor<1x2xf32> {
  %b = onnx.Constant dense<0> : tensor<2x1x32xui8>
  %scales = onnx.Constant dense<1.0> : tensor<2x1xf32>
  %out = "onnx.Custom"(%a, %b, %scales) {domain_name = "com.microsoft", function_name = "MatMulNBits", K = 64 : si64, N = 2 : si64, bits = 4 : si64, block_size = 64 : si64, weight_prepacked = 2 : si64} : (tensor<1x64xf32>, tensor<2x1x32xui8>, tensor<2x1xf32>) -> tensor<1x2xf32>
  return %out : tensor<1x2xf32>
}
// CHECK-LABEL:  func.func @prepacked_layout_2
// CHECK-SAME:   ([[PARAM_0_:%.+]]: tensor<1x64xf32>) -> tensor<1x2xf32> {
// CHECK-DAG:       [[VAR_0_:%.+]] = onnx.Constant dense<0> : tensor<2x1x32xui8>
// CHECK-DAG:       [[VAR_1_:%.+]] = onnx.Constant dense<1.000000e+00> : tensor<2x1xf32>
// CHECK:           [[VAR_2_:%.+]] = "onnx.Custom"([[PARAM_0_]], [[VAR_0_]], [[VAR_1_]]) {K = 64 : si64, N = 2 : si64, bits = 4 : si64, block_size = 64 : si64, domain_name = "com.microsoft", function_name = "MatMulNBits", weight_prepacked = 2 : si64} : (tensor<1x64xf32>, tensor<2x1x32xui8>, tensor<2x1xf32>) -> tensor<1x2xf32>
// CHECK:           return [[VAR_2_]] : tensor<1x2xf32>
// CHECK:         }
