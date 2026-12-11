// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt --decompose-onnx=enable-causalconvwithstate-decompose --shape-inference %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="shape-inference=false canonicalization=false constant-propagation=false recomposition=false enable-causalconvwithstate-decompose" %s | FileCheck %s

func.func @causal_conv(%x: tensor<2x3x2xf16>, %w: tensor<3x1x4xf16>, %state: tensor<2x3x3xf16>) -> (tensor<2x3x2xf16>, tensor<2x3x3xf16>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y:2 = "onnx.CausalConvWithState"(%x, %w, %none, %state) {activation = "silu"} : (tensor<2x3x2xf16>, tensor<3x1x4xf16>, none, tensor<2x3x3xf16>) -> (tensor<2x3x2xf16>, tensor<2x3x3xf16>)
  onnx.Return %y#0, %y#1 : tensor<2x3x2xf16>, tensor<2x3x3xf16>
}
// OFF-LABEL:   func.func @causal_conv
// OFF:         "onnx.CausalConvWithState"
// CHECK-LABEL: func.func @causal_conv
// CHECK:       %[[PADDED:.*]] = "onnx.Concat"(%arg2, %arg0) {axis = 2 : si64}
// CHECK:       %[[CONV:.*]] = "onnx.Conv"(%[[PADDED]], %arg1,
// CHECK-SAME:  group = 3 : si64
// CHECK:       %[[F32:.*]] = "onnx.Cast"(%[[CONV]])
// CHECK-SAME:  to = f32
// CHECK:       %[[SIGMOID:.*]] = "onnx.Sigmoid"(%[[F32]])
// CHECK:       %[[ACTIVATED:.*]] = "onnx.Mul"(%[[F32]], %[[SIGMOID]])
// CHECK:       %[[OUT:.*]] = "onnx.Cast"(%[[ACTIVATED]])
// CHECK-SAME:  to = f16
// CHECK:       %[[PRESENT:.*]] = "onnx.Slice"(%[[PADDED]],
// CHECK-SAME:  -> tensor<2x3x3xf16>
// CHECK:       onnx.Return %[[OUT]], %[[PRESENT]]

func.func @causal_conv_without_state(%x: tensor<1x2x3xf32>, %w: tensor<2x1x3xf32>, %bias: tensor<2xf32>) -> (tensor<1x2x3xf32>, tensor<1x2x2xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y:2 = "onnx.CausalConvWithState"(%x, %w, %bias, %none) : (tensor<1x2x3xf32>, tensor<2x1x3xf32>, tensor<2xf32>, none) -> (tensor<1x2x3xf32>, tensor<1x2x2xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x2x3xf32>, tensor<1x2x2xf32>
}
// CHECK-LABEL: func.func @causal_conv_without_state
// CHECK:       %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK:       %[[HISTORY:.*]] = "onnx.Expand"(%[[ZERO]],
// CHECK-SAME:  -> tensor<1x2x2xf32>
// CHECK:       %[[PAD:.*]] = "onnx.Cast"(%[[HISTORY]])
// CHECK:       %[[PADDED:.*]] = "onnx.Concat"(%[[PAD]], %arg0)
// CHECK:       "onnx.Conv"(%[[PADDED]], %arg1, %arg2)

func.func @causal_conv_unit_kernel(%x: tensor<1x2x3xf32>, %w: tensor<2x1x1xf32>) -> (tensor<1x2x3xf32>, tensor<1x2x0xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y:2 = "onnx.CausalConvWithState"(%x, %w, %none, %none) : (tensor<1x2x3xf32>, tensor<2x1x1xf32>, none, none) -> (tensor<1x2x3xf32>, tensor<1x2x0xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x2x3xf32>, tensor<1x2x0xf32>
}
// CHECK-LABEL: func.func @causal_conv_unit_kernel
// CHECK:       %[[PADDED:.*]] = "onnx.Concat"({{.*}}, %arg0) {axis = 2 : si64}
// CHECK:       %[[CONV:.*]] = "onnx.Conv"(%[[PADDED]], %arg1,
// CHECK:       %[[OUTPUT:.*]] = "onnx.Identity"(%[[CONV]])
// CHECK:       %[[EMPTY:.*]] = "onnx.Slice"(%[[PADDED]],
// CHECK-SAME:  -> tensor<1x2x0xf32>
// CHECK:       onnx.Return %[[OUTPUT]], %[[EMPTY]]

func.func @causal_conv_empty_sequence(%x: tensor<1x2x0xf32>, %w: tensor<2x1x3xf32>, %state: tensor<1x2x2xf32>) -> (tensor<1x2x0xf32>, tensor<1x2x2xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y:2 = "onnx.CausalConvWithState"(%x, %w, %none, %state) : (tensor<1x2x0xf32>, tensor<2x1x3xf32>, none, tensor<1x2x2xf32>) -> (tensor<1x2x0xf32>, tensor<1x2x2xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x2x0xf32>, tensor<1x2x2xf32>
}
// CHECK-LABEL: func.func @causal_conv_empty_sequence
// CHECK:       "onnx.CausalConvWithState"

func.func @causal_conv_dynamic_sequence(%x: tensor<1x2x?xf32>, %w: tensor<2x1x3xf32>) -> (tensor<1x2x?xf32>, tensor<1x2x2xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y:2 = "onnx.CausalConvWithState"(%x, %w, %none, %none) : (tensor<1x2x?xf32>, tensor<2x1x3xf32>, none, none) -> (tensor<1x2x?xf32>, tensor<1x2x2xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x2x?xf32>, tensor<1x2x2xf32>
}
// CHECK-LABEL: func.func @causal_conv_dynamic_sequence
// CHECK:       "onnx.CausalConvWithState"
