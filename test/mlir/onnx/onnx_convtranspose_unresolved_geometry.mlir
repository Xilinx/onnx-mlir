// RUN: onnx-mlir-opt --convert-to-channel-last %s -split-input-file | FileCheck %s

// Dynamic SAME padding cannot be stored in integer pad attributes. The
// conversion must leave the original operation intact without adding transposes.
func.func @dynamic_same(%x: tensor<1x4x?x5xf32>, %w: tensor<4x6x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "SAME_UPPER", strides = [2, 2]} : (tensor<1x4x?x5xf32>, tensor<4x6x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @dynamic_same(
// CHECK-NOT: "onnx.Transpose"
// CHECK-NOT: "onnx.XFEConvTranspose"
// CHECK: "onnx.ConvTranspose"
// CHECK-SAME: auto_pad = "SAME_UPPER"
// CHECK-NOT: "onnx.Transpose"
// CHECK-NOT: "onnx.XFEConvTranspose"
