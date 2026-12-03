// RUN: onnx-mlir-opt --fuse-conv-activation %s | FileCheck %s

// CHECK-LABEL: func.func @conv_hardsigmoid(
// CHECK: %[[CONV:.*]] = "onnx.XFEConv"
// CHECK-SAME: ResultNames = ["conv_hardsigmoid_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK: %[[ACT:.*]] = "onnx.HardSigmoid"(%[[CONV]])
// CHECK-SAME: ResultNames = ["conv_hardsigmoid_act"]
// CHECK-SAME: alpha = 2.000000e-01 : f32
// CHECK-SAME: beta = 5.000000e-01 : f32
// CHECK: return %[[ACT]]
func.func @conv_hardsigmoid(%input: tensor<1x2x2x4xf32>, %weight: tensor<4x1x1x4xf32>) -> tensor<1x2x2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConv"(%input, %weight, %none)
      {ResultNames = ["conv_hardsigmoid_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64}
      : (tensor<1x2x2x4xf32>, tensor<4x1x1x4xf32>, none) -> tensor<1x2x2x4xf32>
  %activation = "onnx.HardSigmoid"(%conv)
      {ResultNames = ["conv_hardsigmoid_act"], alpha = 0.2 : f32, beta = 0.5 : f32}
      : (tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  return %activation : tensor<1x2x2x4xf32>
}

// CHECK-LABEL: func.func @transpose_hardsigmoid(
// CHECK: %[[CONV:.*]] = "onnx.XFEConvTranspose"
// CHECK-SAME: ResultNames = ["transpose_hardsigmoid_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK: %[[ACT:.*]] = "onnx.HardSigmoid"(%[[CONV]])
// CHECK-SAME: ResultNames = ["transpose_hardsigmoid_act"]
// CHECK: return %[[ACT]]
func.func @transpose_hardsigmoid(%input: tensor<1x2x2x4xf32>, %weight: tensor<4x1x1x4xf32>) -> tensor<1x2x2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConvTranspose"(%input, %weight, %none)
      {ResultNames = ["transpose_hardsigmoid_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64, output_padding = [0, 0]}
      : (tensor<1x2x2x4xf32>, tensor<4x1x1x4xf32>, none) -> tensor<1x2x2x4xf32>
  %activation = "onnx.HardSigmoid"(%conv)
      {ResultNames = ["transpose_hardsigmoid_act"], alpha = 0.2 : f32, beta = 0.5 : f32}
      : (tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  return %activation : tensor<1x2x2x4xf32>
}

// CHECK-LABEL: func.func @depthwise_hardsigmoid(
// CHECK: %[[CONV:.*]] = "onnx.XCOMPILERDepthwiseConv"
// CHECK-SAME: ResultNames = ["depthwise_hardsigmoid_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK: %[[ACT:.*]] = "onnx.HardSigmoid"(%[[CONV]])
// CHECK-SAME: ResultNames = ["depthwise_hardsigmoid_act"]
// CHECK: return %[[ACT]]
func.func @depthwise_hardsigmoid(%input: tensor<1x2x2x4xf32>, %weight: tensor<1x1x1x4xf32>) -> tensor<1x2x2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XCOMPILERDepthwiseConv"(%input, %weight, %none)
      {ResultNames = ["depthwise_hardsigmoid_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], kernel_shape = [1, 1]}
      : (tensor<1x2x2x4xf32>, tensor<1x1x1x4xf32>, none) -> tensor<1x2x2x4xf32>
  %activation = "onnx.HardSigmoid"(%conv)
      {ResultNames = ["depthwise_hardsigmoid_act"], alpha = 0.2 : f32, beta = 0.5 : f32}
      : (tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  return %activation : tensor<1x2x2x4xf32>
}

// CHECK-LABEL: func.func @transpose_qlinearsigmoid(
// CHECK: %[[CONV:.*]] = "onnx.XFEConvTranspose"
// CHECK-SAME: ResultNames = ["transpose_qlinearsigmoid_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i16:f32, 1.250000e-01:-7>>
// CHECK: %[[ACT:.*]] = "onnx.XCOMPILERFusedEltwise"(%[[CONV]],
// CHECK-SAME: ResultNames = ["transpose_qlinearsigmoid_act"]
// CHECK-SAME: type = "QLINEARSIGMOID"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i16:f32, 1.250000e-01:-7>>
// CHECK: return %[[ACT]]
func.func @transpose_qlinearsigmoid(%input: tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>, %weight: tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>) -> tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConvTranspose"(%input, %weight, %none)
      {ResultNames = ["transpose_qlinearsigmoid_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64, output_padding = [0, 0]}
      : (tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>, tensor<4x1x1x4x!quant.uniform<i8:f32, 0.125>>, none) -> tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>
  %activation = "onnx.XCOMPILERFusedEltwise"(%conv, %none)
      {ResultNames = ["transpose_qlinearsigmoid_act"], enable_lut_sigmoid = false, nonlinear = "NONE", type = "QLINEARSIGMOID"}
      : (tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>, none) -> tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>
  return %activation : tensor<1x2x2x4x!quant.uniform<i16:f32, 0.125:-7>>
}

// CHECK-LABEL: func.func @depthwise_hsigmoid(
// CHECK: %[[CONV:.*]] = "onnx.XCOMPILERDepthwiseConv"
// CHECK-SAME: ResultNames = ["depthwise_hsigmoid_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
// CHECK: %[[ACT:.*]] = "onnx.XCOMPILERFusedEltwise"(%[[CONV]],
// CHECK-SAME: ResultNames = ["depthwise_hsigmoid_act"]
// CHECK-SAME: type = "HSIGMOID"
// CHECK-SAME: -> tensor<1x2x2x4x!quant.uniform<i8:f32, 1.250000e-01:-7>>
// CHECK: return %[[ACT]]
func.func @depthwise_hsigmoid(%input: tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, %weight: tensor<1x1x1x4x!quant.uniform<i8:f32, 0.125>>) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XCOMPILERDepthwiseConv"(%input, %weight, %none)
      {ResultNames = ["depthwise_hsigmoid_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], kernel_shape = [1, 1]}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, tensor<1x1x1x4x!quant.uniform<i8:f32, 0.125>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
  %activation = "onnx.XCOMPILERFusedEltwise"(%conv, %none)
      {ResultNames = ["depthwise_hsigmoid_act"], enable_lut_sigmoid = false, nonlinear = "NONE", type = "HSIGMOID"}
      : (tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>, none) -> tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
  return %activation : tensor<1x2x2x4x!quant.uniform<i8:f32, 0.125:-7>>
}

// CHECK-LABEL: func.func @conv_swish(
// CHECK: %[[CONV:.*]] = "onnx.XFEConv"
// CHECK-SAME: ResultNames = ["conv_swish_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK: %[[SIGMOID:.*]] = "onnx.Sigmoid"(%[[CONV]])
// CHECK: %[[SWISH:.*]] = "onnx.Mul"(%[[CONV]], %[[SIGMOID]])
// CHECK-SAME: ResultNames = ["conv_swish_act"]
// CHECK: return %[[SWISH]]
func.func @conv_swish(%input: tensor<1x2x2x4xf32>, %weight: tensor<4x1x1x4xf32>) -> tensor<1x2x2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConv"(%input, %weight, %none)
      {ResultNames = ["conv_swish_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64}
      : (tensor<1x2x2x4xf32>, tensor<4x1x1x4xf32>, none) -> tensor<1x2x2x4xf32>
  %sigmoid = "onnx.Sigmoid"(%conv) : (tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  %activation = "onnx.Mul"(%conv, %sigmoid) {ResultNames = ["conv_swish_act"]}
      : (tensor<1x2x2x4xf32>, tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  return %activation : tensor<1x2x2x4xf32>
}

// CHECK-LABEL: func.func @conv_hardswish(
// CHECK: %[[CONV:.*]] = "onnx.XFEConv"
// CHECK-SAME: ResultNames = ["conv_hardswish_conv"]
// CHECK-SAME: activation = "NONE"
// CHECK: %[[ACT:.*]] = "onnx.HardSwish"(%[[CONV]])
// CHECK-SAME: ResultNames = ["conv_hardswish_act"]
// CHECK: return %[[ACT]]
func.func @conv_hardswish(%input: tensor<1x2x2x4xf32>, %weight: tensor<4x1x1x4xf32>) -> tensor<1x2x2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %conv = "onnx.XFEConv"(%input, %weight, %none)
      {ResultNames = ["conv_hardswish_conv"], activation = "NONE", auto_pad = "NOTSET", dilations = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1], group = 1 : si64}
      : (tensor<1x2x2x4xf32>, tensor<4x1x1x4xf32>, none) -> tensor<1x2x2x4xf32>
  %activation = "onnx.HardSwish"(%conv) {ResultNames = ["conv_hardswish_act"]}
      : (tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  return %activation : tensor<1x2x2x4xf32>
}
