// RUN: onnx-mlir-opt %s | FileCheck %s --check-prefix=PRINT
// RUN: onnx-mlir-opt %s --canonicalize --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

func.func @per_tensor(%x: tensor<2x4xf32>, %scale: tensor<1x1xf32>, %zp: tensor<1x1xui8>) -> tensor<2x4xf32> {
  %q = onnx.QuantizeLinear(%x, %scale, %zp) {axis = 0 : si64, block_size = 4 : si64, output_dtype = 2 : si64, precision = 1 : si64, saturate = 0 : si64} : (tensor<2x4xf32>, tensor<1x1xf32>, tensor<1x1xui8>) -> tensor<2x4xui8>
  %dq = onnx.DequantizeLinear(%q, %scale, %zp) {axis = 0 : si64, block_size = 4 : si64, output_dtype = 1 : si64} : (tensor<2x4xui8>, tensor<1x1xf32>, tensor<1x1xui8>) -> tensor<2x4xf32>
  return %dq : tensor<2x4xf32>
}
// PRINT-LABEL: @per_tensor
// PRINT: %[[Q:.*]] = onnx.QuantizeLinear(%arg0, %arg1, %arg2) :
// PRINT: onnx.DequantizeLinear(%[[Q]], %arg1, %arg2) :
// GENERIC-LABEL: sym_name = "per_tensor"
// GENERIC: "onnx.QuantizeLinear"{{.*}} {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, precision = 0 : si64, saturate = 1 : si64}
// GENERIC: "onnx.DequantizeLinear"{{.*}} {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64}

func.func @per_axis(%x: tensor<2x4xf32>, %scale: tensor<4xf32>, %zp: tensor<4xi8>) -> tensor<2x4xf16> {
  %q = onnx.QuantizeLinear(%x, %scale, %zp) {precision = 10 : si64} : (tensor<2x4xf32>, tensor<4xf32>, tensor<4xi8>) -> tensor<2x4xi8>
  %dq = onnx.DequantizeLinear(%q, %scale, %zp) {output_dtype = 10 : si64} : (tensor<2x4xi8>, tensor<4xf32>, tensor<4xi8>) -> tensor<2x4xf16>
  return %dq : tensor<2x4xf16>
}
// PRINT-LABEL: @per_axis
// PRINT: onnx.QuantizeLinear(%arg0, %arg1, %arg2) {axis = 1 : si64, precision = 10 : si64}
// PRINT: onnx.DequantizeLinear({{.*}}) {axis = 1 : si64, output_dtype = 10 : si64}
// GENERIC: "onnx.QuantizeLinear"{{.*}}precision = 10 : si64
// GENERIC: "onnx.DequantizeLinear"{{.*}}output_dtype = 10 : si64

func.func @blocked(%x: tensor<2x8xf32>, %scale: tensor<2x2xf32>, %zp: tensor<2x2xf8E4M3FN>) -> tensor<2x8xf32> {
  %q = onnx.QuantizeLinear(%x, %scale, %zp) {block_size = 4 : si64, saturate = 0 : si64} : (tensor<2x8xf32>, tensor<2x2xf32>, tensor<2x2xf8E4M3FN>) -> tensor<2x8xf8E4M3FN>
  %dq = onnx.DequantizeLinear(%q, %scale, %zp) {block_size = 4 : si64} : (tensor<2x8xf8E4M3FN>, tensor<2x2xf32>, tensor<2x2xf8E4M3FN>) -> tensor<2x8xf32>
  return %dq : tensor<2x8xf32>
}
// PRINT-LABEL: @blocked
// PRINT: onnx.QuantizeLinear(%arg0, %arg1, %arg2) {axis = 1 : si64, block_size = 4 : si64, saturate = 0 : si64}
// PRINT: onnx.DequantizeLinear({{.*}}) {axis = 1 : si64, block_size = 4 : si64}
// GENERIC: "onnx.QuantizeLinear"{{.*}}axis = 1 : si64, block_size = 4 : si64{{.*}}saturate = 0 : si64
// GENERIC: "onnx.DequantizeLinear"{{.*}}axis = 1 : si64, block_size = 4 : si64

func.func @rank_one_blocked(%x: tensor<8xi8>, %scale: tensor<2xf32>, %zp: tensor<2xi8>) -> tensor<8xf32> {
  %dq = onnx.DequantizeLinear(%x, %scale, %zp) {axis = 0 : si64, block_size = 4 : si64} : (tensor<8xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<8xf32>
  return %dq : tensor<8xf32>
}
// PRINT-LABEL: @rank_one_blocked
// PRINT: onnx.DequantizeLinear(%arg0, %arg1, %arg2) {axis = 0 : si64, block_size = 4 : si64}
// GENERIC-LABEL: sym_name = "rank_one_blocked"
// GENERIC: "onnx.DequantizeLinear"{{.*}}axis = 0 : si64, block_size = 4 : si64

func.func @unknown(%x: tensor<*xf32>, %scale: tensor<*xf32>, %zp: tensor<*xui8>) -> tensor<*xui8> {
  %q = onnx.QuantizeLinear(%x, %scale, %zp) {axis = 0 : si64, block_size = 4 : si64} : (tensor<*xf32>, tensor<*xf32>, tensor<*xui8>) -> tensor<*xui8>
  return %q : tensor<*xui8>
}
// PRINT-LABEL: @unknown
// PRINT: onnx.QuantizeLinear(%arg0, %arg1, %arg2) {axis = 0 : si64, block_size = 4 : si64}
// GENERIC: "onnx.QuantizeLinear"{{.*}}axis = 0 : si64, block_size = 4 : si64
