// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: %python -c "import struct, sys; open(sys.argv[1], 'wb').write(struct.pack('<q', 2))" %t.extent
// RUN: sed 's|EXTENT_FILE|%t.extent|g' %s | onnx-mlir-opt --onnx-materialize-initializer-sources=skip-all | FileCheck %s

// CHECK-LABEL: func.func @shape_and_weight(
// CHECK-NOT: name = "extent"
// CHECK: %[[WEIGHTS:[^ ]+]] = "onnx.InitializerSource"() {{.*}}name = "weights"
// CHECK: onnx.Concat
// CHECK: %[[NEG:[^ ]+]] = "onnx.DeferredFoldable"(%[[WEIGHTS]])
// CHECK: "onnx.Neg"
// CHECK: onnx.Yield
// CHECK: "onnx.Reshape"
// CHECK: return {{[^,]+}}, %[[NEG]]
func.func @shape_and_weight(%input: tensor<4xf32>) -> (tensor<2x2xf32>, tensor<4xf32>) {
  %extent = "onnx.InitializerSource"() {kind = "external_data", length = 8 : i64, name = "extent", offset = 0 : i64, path = "EXTENT_FILE", scope = []} : () -> tensor<1xi64>
  %weight = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "/not/read", scope = []} : () -> tensor<4xf32>
  %both:2 = "onnx.DeferredFoldable"(%extent, %weight) ({
  ^bb0(%dims: tensor<1xi64>, %w: tensor<4xf32>):
    %shape = "onnx.Concat"(%dims, %dims) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
    %neg = "onnx.Neg"(%w) : (tensor<4xf32>) -> tensor<4xf32>
    onnx.Yield %shape, %neg : tensor<2xi64>, tensor<4xf32>
  }) : (tensor<1xi64>, tensor<4xf32>) -> (tensor<2xi64>, tensor<4xf32>)
  %reshaped = "onnx.Reshape"(%input, %both#0) {allowzero = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2x2xf32>
  return %reshaped, %both#1 : tensor<2x2xf32>, tensor<4xf32>
}
