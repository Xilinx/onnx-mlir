// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt --decompose-onnx=enable-swish-decompose --shape-inference %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="shape-inference=false canonicalization=false constant-propagation=false recomposition=false enable-swish-decompose" %s | FileCheck %s

func.func @swish(%x: tensor<2x3xf64>) -> tensor<2x3xf64> {
  %y = "onnx.Swish"(%x) {alpha = 0.25 : f32} : (tensor<2x3xf64>) -> tensor<2x3xf64>
  onnx.Return %y : tensor<2x3xf64>
}
// OFF-LABEL:   func.func @swish
// OFF:         "onnx.Swish"
// CHECK-LABEL: func.func @swish
// CHECK:       %[[ALPHA:.*]] = onnx.Constant dense<2.500000e-01> : tensor<f32>
// CHECK:       %[[CAST_ALPHA:.*]] = "onnx.Cast"(%[[ALPHA]])
// CHECK-SAME:  to = f64
// CHECK:       %[[SCALED:.*]] = "onnx.Mul"(%[[CAST_ALPHA]], %arg0)
// CHECK:       %[[SIGMOID:.*]] = "onnx.Sigmoid"(%[[SCALED]])
// CHECK:       "onnx.Mul"(%arg0, %[[SIGMOID]])

func.func @dynamic_swish(%x: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %y = "onnx.Swish"(%x) : (tensor<?x3xf32>) -> tensor<?x3xf32>
  onnx.Return %y : tensor<?x3xf32>
}
// CHECK-LABEL: func.func @dynamic_swish
// CHECK:       "onnx.Swish"

func.func @swish_default_alpha(%x: tensor<2xf32>) -> tensor<2xf32> {
  %y = "onnx.Swish"(%x) : (tensor<2xf32>) -> tensor<2xf32>
  onnx.Return %y : tensor<2xf32>
}
// CHECK-LABEL: func.func @swish_default_alpha
// CHECK:       %[[ONE:.*]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK:       %[[CAST_ONE:.*]] = "onnx.Cast"(%[[ONE]])
// CHECK:       %[[SCALED:.*]] = "onnx.Mul"(%[[CAST_ONE]], %arg0)
// CHECK:       %[[SIGMOID:.*]] = "onnx.Sigmoid"(%[[SCALED]])
// CHECK:       "onnx.Mul"(%arg0, %[[SIGMOID]])
