// RUN: onnx-mlir-opt --split-input-file %s -constprop-onnx=dequant-const-fold-consumers=onnx.Softmax,onnx.Sigmoid | FileCheck %s

// A DQ whose users are all listed ops is folded even though it is not part of
// a constant island.
func.func @fold_listed_consumer(%arg0: tensor<3xf32>) -> tensor<3xf32> {
  %x = onnx.Constant dense<[2, 4, 6]> : tensor<3xui8>
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64} : (tensor<3xui8>, tensor<f32>, tensor<ui8>) -> tensor<3xf32>
  %add = "onnx.Add"(%arg0, %dq) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
  %sm = "onnx.Softmax"(%dq) {axis = 0 : si64} : (tensor<3xf32>) -> tensor<3xf32>
  return %sm : tensor<3xf32>
}

// CHECK-LABEL: @fold_listed_consumer
// CHECK-NOT: onnx.DequantizeLinear
// CHECK: onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00]> : tensor<3xf32>

// -----

// One unlisted user (onnx.Add) keeps the DQ.
func.func @keep_unlisted_consumer(%arg0: tensor<3xf32>) -> tensor<3xf32> {
  %x = onnx.Constant dense<[2, 4, 6]> : tensor<3xui8>
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64} : (tensor<3xui8>, tensor<f32>, tensor<ui8>) -> tensor<3xf32>
  %add = "onnx.Add"(%arg0, %dq) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
  %sm = "onnx.Softmax"(%dq) {axis = 0 : si64} : (tensor<3xf32>) -> tensor<3xf32>
  %out = "onnx.Add"(%add, %sm) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
  return %out : tensor<3xf32>
}

// CHECK-LABEL: @keep_unlisted_consumer
// CHECK: onnx.DequantizeLinear
