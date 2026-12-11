// RUN: onnx-mlir-opt --decompose-onnx=enable-gather-to-slice %s | FileCheck %s

func.func @gather_negative_index(%input: tensor<2x3xf32>) -> tensor<2xf32> {
  %index = onnx.Constant dense<-1> : tensor<i64>
  %result = "onnx.Gather"(%input, %index) {axis = -1 : si64} : (tensor<2x3xf32>, tensor<i64>) -> tensor<2xf32>
  onnx.Return %result : tensor<2xf32>
}
// CHECK-LABEL: func.func @gather_negative_index
// CHECK-DAG:   %[[START:.*]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG:   %[[END:.*]] = onnx.Constant dense<3> : tensor<1xi64>
// CHECK-DAG:   %[[AXIS:.*]] = onnx.Constant dense<1> : tensor<1xi64>
// CHECK:       %[[SLICE:.*]] = "onnx.Slice"(%arg0, %[[START]], %[[END]], %[[AXIS]], %[[AXIS]])
// CHECK:       %[[RESULT:.*]] = "onnx.Reshape"(%[[SLICE]],
// CHECK:       onnx.Return %[[RESULT]]

func.func @gather_out_of_bounds(%input: tensor<2xf32>) -> tensor<f32> {
  %index = onnx.Constant dense<9223372036854775807> : tensor<i64>
  %result = "onnx.Gather"(%input, %index) {axis = 0 : si64} : (tensor<2xf32>, tensor<i64>) -> tensor<f32>
  onnx.Return %result : tensor<f32>
}
// CHECK-LABEL: func.func @gather_out_of_bounds
// CHECK:       %[[RESULT:.*]] = "onnx.Gather"(%arg0,
// CHECK:       onnx.Return %[[RESULT]]
