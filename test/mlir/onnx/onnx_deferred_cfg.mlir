// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --canonicalize-with-rn %s | FileCheck %s

// A retained source selects the protected driver. The CFG has no deferred
// bodies, so region simplification can remove the unused join operand.
// CHECK-LABEL: func.func @retained_cfg
// CHECK: cf.br ^[[JOIN:bb[0-9]+]]({{[^,]+}} : tensor<2xf32>)
// CHECK: cf.br ^[[JOIN]]({{[^,]+}} : tensor<2xf32>)
// CHECK: ^[[JOIN]](%[[USE:[^:]+]]: tensor<2xf32>):
// CHECK: return %[[USE]],
func.func @retained_cfg(%condition: i1, %x: tensor<2xf32>, %y: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %c = onnx.Constant dense<2.0> : tensor<2xf32>
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unread.onnx", scope = []} : () -> tensor<2xf32>
  cf.cond_br %condition, ^left, ^right
^left:
  %a = "onnx.Add"(%x, %c) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  cf.br ^join(%a, %x : tensor<2xf32>, tensor<2xf32>)
^right:
  %b = "onnx.Sub"(%y, %c) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  cf.br ^join(%b, %y : tensor<2xf32>, tensor<2xf32>)
^join(%use: tensor<2xf32>, %unused: tensor<2xf32>):
  return %use, %w : tensor<2xf32>, tensor<2xf32>
}
