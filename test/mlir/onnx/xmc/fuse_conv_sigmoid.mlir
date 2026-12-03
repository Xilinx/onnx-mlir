// RUN: onnx-mlir-opt --fuse-conv-activation %s | FileCheck %s
// Sigmoid must remain a separate op, including when the intermediate and
// output quantization domains match. The Conv kernels cannot implement it.

// CHECK-LABEL: func.func @conv_i8(
// CHECK: %[[CONV:.*]] = "onnx.XFEConv"
// CHECK-SAME: ResultNames = ["conv_i8_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
// CHECK: %[[SIGMOID:.*]] = "onnx.XCOMPILERFusedEltwise"(%[[CONV]],
// CHECK-SAME: ResultNames = ["conv_i8_sigmoid"]
// CHECK-SAME: type = "SIGMOID"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
// CHECK: return %[[SIGMOID]] : tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
func.func @conv_i8(%input: tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, %weight: tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConv"(%input, %weight, %none)
      {ResultNames = ["conv_i8_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
  %sigmoid = "onnx.XCOMPILERFusedEltwise"(%conv, %none)
      {ResultNames = ["conv_i8_sigmoid"], enable_lut_sigmoid = false,
       nonlinear = "NONE", type = "SIGMOID"}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
  return %sigmoid : tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
}

// CHECK-LABEL: func.func @grouped_conv_ui16(
// CHECK: %[[CONV:.*]] = "onnx.XFEConv"
// CHECK-SAME: ResultNames = ["grouped_conv_ui16_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<u16:f32, 1.250000e-01:123>>
// CHECK: %[[SIGMOID:.*]] = "onnx.XCOMPILERFusedEltwise"(%[[CONV]],
// CHECK-SAME: ResultNames = ["grouped_conv_ui16_sigmoid"]
// CHECK-SAME: type = "SIGMOID"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<u16:f32, 1.250000e-01:123>>
// CHECK: return %[[SIGMOID]] : tensor<1x2x2x4x!quant.uniform<u16:f32, 1.250000e-01:123>>
func.func @grouped_conv_ui16(%input: tensor<1x2x2x4x!quant.uniform<ui16:f32, 0.125:123>>, %weight: tensor<4x1x1x1x!quant.uniform<i8:f32, 0.125>>) -> tensor<1x2x2x4x!quant.uniform<ui16:f32, 0.125:123>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConv"(%input, %weight, %none)
      {ResultNames = ["grouped_conv_ui16_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 4 : si64}
      : (tensor<1x2x2x4x!quant.uniform<ui16:f32, 0.125:123>>, tensor<4x1x1x1x!quant.uniform<i8:f32, 0.125>>, none) -> tensor<1x2x2x4x!quant.uniform<ui16:f32, 0.125:123>>
  %sigmoid = "onnx.XCOMPILERFusedEltwise"(%conv, %none)
      {ResultNames = ["grouped_conv_ui16_sigmoid"], enable_lut_sigmoid = false,
       nonlinear = "NONE", type = "SIGMOID"}
      : (tensor<1x2x2x4x!quant.uniform<ui16:f32, 0.125:123>>, none) -> tensor<1x2x2x4x!quant.uniform<ui16:f32, 0.125:123>>
  return %sigmoid : tensor<1x2x2x4x!quant.uniform<ui16:f32, 0.125:123>>
}

// CHECK-LABEL: func.func @transpose_i16(
// CHECK: %[[CONV:.*]] = "onnx.XFEConvTranspose"
// CHECK-SAME: ResultNames = ["transpose_i16_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i16:f32, 1.250000e-01:-7>>
// CHECK: %[[SIGMOID:.*]] = "onnx.XCOMPILERFusedEltwise"(%[[CONV]],
// CHECK-SAME: ResultNames = ["transpose_i16_sigmoid"]
// CHECK-SAME: type = "SIGMOID"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i16:f32, 1.250000e-01:-7>>
// CHECK: return %[[SIGMOID]] : tensor<1x2x2x4x!quant.uniform<i16:f32, 1.250000e-01:-7>>
func.func @transpose_i16(%input: tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>, %weight: tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>) -> tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConvTranspose"(%input, %weight, %none)
      {ResultNames = ["transpose_i16_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64, output_padding = [0, 0]}
      : (tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>, tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>, none) -> tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>
  %sigmoid = "onnx.XCOMPILERFusedEltwise"(%conv, %none)
      {ResultNames = ["transpose_i16_sigmoid"], enable_lut_sigmoid = false,
       nonlinear = "NONE", type = "SIGMOID"}
      : (tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>, none) -> tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>
  return %sigmoid : tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>
}

// CHECK-LABEL: func.func @depthwise_i8(
// CHECK: %[[CONV:.*]] = "onnx.XCOMPILERDepthwiseConv"
// CHECK-SAME: ResultNames = ["depthwise_i8_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
// CHECK: %[[SIGMOID:.*]] = "onnx.XCOMPILERFusedEltwise"(%[[CONV]],
// CHECK-SAME: ResultNames = ["depthwise_i8_sigmoid"]
// CHECK-SAME: type = "SIGMOID"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
// CHECK: return %[[SIGMOID]] : tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
func.func @depthwise_i8(%input: tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, %weight: tensor<1x1x1x4x!quant.uniform<i8:f32, 0.125>>) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XCOMPILERDepthwiseConv"(%input, %weight, %none)
      {ResultNames = ["depthwise_i8_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], kernel_shape = [1, 1]}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, tensor<1x1x1x4x!quant.uniform<i8:f32, 0.125>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
  %sigmoid = "onnx.XCOMPILERFusedEltwise"(%conv, %none)
      {ResultNames = ["depthwise_i8_sigmoid"], enable_lut_sigmoid = false,
       nonlinear = "NONE", type = "SIGMOID"}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
  return %sigmoid : tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
}

// CHECK-LABEL: func.func @conv_distinct_domains(
// CHECK: %[[CONV:.*]] = "onnx.XFEConv"
// CHECK-SAME: ResultNames = ["conv_distinct_domains_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
// CHECK: %[[SIGMOID:.*]] = "onnx.XCOMPILERFusedEltwise"(%[[CONV]],
// CHECK-SAME: ResultNames = ["conv_distinct_domains_sigmoid"]
// CHECK-SAME: type = "SIGMOID"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 6.250000e-02:17>>
// CHECK: return %[[SIGMOID]] : tensor<1x2x2x4x!quant.uniform<i8:f32, 6.250000e-02:17>>
func.func @conv_distinct_domains(%input: tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, %weight: tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.0625:17>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConv"(%input, %weight, %none)
      {ResultNames = ["conv_distinct_domains_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
  %sigmoid = "onnx.XCOMPILERFusedEltwise"(%conv, %none)
      {ResultNames = ["conv_distinct_domains_sigmoid"], enable_lut_sigmoid = false,
       nonlinear = "NONE", type = "SIGMOID"}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.0625:17>>
  return %sigmoid : tensor<1x2x2x4x!quant.uniform<i8:f32, 0.0625:17>>
}
