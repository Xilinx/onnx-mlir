// RUN: onnx-mlir-opt %s --canonicalize-commutative-operands | FileCheck %s
// RUN: onnx-mlir-opt %s --canonicalize-commutative-operands --canonicalize-commutative-operands | FileCheck %s

func.func @silu(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %s = "onnx.Sigmoid"(%x) : (tensor<4xf32>) -> tensor<4xf32>
  %y = "onnx.Mul"(%s, %x) {onnx_node_name = "gate"} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %y, %s : tensor<4xf32>, tensor<4xf32>
}
// CHECK-LABEL: func.func @silu(
// CHECK: [[S:%.*]] = "onnx.Sigmoid"(%arg0)
// CHECK: [[Y:%.*]] = "onnx.Mul"(%arg0, [[S]]) {onnx_node_name = "gate"}
// CHECK: return [[Y]], [[S]]

func.func @different_scales(%q: tensor<4xi8>, %scale1: tensor<f32>, %scale2: tensor<f32>, %zero: tensor<i8>) -> tensor<4xf32> {
  %a = "onnx.DequantizeLinear"(%q, %scale1, %zero) : (tensor<4xi8>, tensor<f32>, tensor<i8>) -> tensor<4xf32>
  %b = "onnx.DequantizeLinear"(%q, %scale2, %zero) : (tensor<4xi8>, tensor<f32>, tensor<i8>) -> tensor<4xf32>
  %s = "onnx.Sigmoid"(%a) : (tensor<4xf32>) -> tensor<4xf32>
  %y = "onnx.Mul"(%s, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}
// CHECK-LABEL: func.func @different_scales(
// CHECK: [[A:%.*]] = "onnx.DequantizeLinear"(%arg0, %arg1, %arg3)
// CHECK: [[B:%.*]] = "onnx.DequantizeLinear"(%arg0, %arg2, %arg3)
// CHECK: [[S:%.*]] = "onnx.Sigmoid"([[A]])
// CHECK: "onnx.Mul"([[B]], [[S]])

func.func @unrelated_and_constants(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
  %c = onnx.Constant dense<2.0> : tensor<4xf32>
  %s = "onnx.Sigmoid"(%x) : (tensor<4xf32>) -> tensor<4xf32>
  %t = "onnx.Sigmoid"(%s) : (tensor<4xf32>) -> tensor<4xf32>
  %max = "onnx.Max"(%t, %y) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %left = "onnx.Add"(%c, %t) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %right = "onnx.Add"(%t, %c) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %max, %left, %right : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
}
// CHECK-LABEL: func.func @unrelated_and_constants(
// CHECK: [[C:%.*]] = onnx.Constant
// CHECK: [[S:%.*]] = "onnx.Sigmoid"(%arg0)
// CHECK: [[T:%.*]] = "onnx.Sigmoid"([[S]])
// CHECK: "onnx.Max"(%arg1, [[T]])
// CHECK: "onnx.Add"([[T]], [[C]])
// CHECK: "onnx.Add"([[T]], [[C]])

func.func @unchanged(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
  %a = "onnx.Sigmoid"(%x) : (tensor<4xf32>) -> tensor<4xf32>
  %b = "onnx.Sigmoid"(%y) : (tensor<4xf32>) -> tensor<4xf32>
  %equal = "onnx.Min"(%b, %a) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %sub = "onnx.Sub"(%a, %y) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %sum = "onnx.Sum"(%a, %x, %y) : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %equal, %sub, %sum : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
}
// CHECK-LABEL: func.func @unchanged(
// CHECK: [[A:%.*]] = "onnx.Sigmoid"(%arg0)
// CHECK: [[B:%.*]] = "onnx.Sigmoid"(%arg1)
// CHECK: "onnx.Min"([[B]], [[A]])
// CHECK: "onnx.Sub"([[A]], %arg1)
// CHECK: "onnx.Sum"([[A]], %arg0, %arg1)
