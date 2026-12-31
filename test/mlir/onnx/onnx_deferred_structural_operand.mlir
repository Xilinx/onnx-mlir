// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: %python -c "import struct, sys; open(sys.argv[1], 'wb').write(struct.pack('<q', 1))" %t.extent
// RUN: sed 's|EXTENT_FILE|%t.extent|g' %s | onnx-mlir-opt --constprop-onnx --onnx-materialize-initializer-sources=skip-all --constprop-onnx | FileCheck %s

// The first ConstProp captures the shape calculation. Materialization opens
// it so the next ConstProp can fold the shape. The data initializer
// stays replaceable.
func.func @deferred_shape_calculation() -> tensor<2x2xf32> {
  %extent = "onnx.InitializerSource"() {kind = "external_data", length = 8 : i64, name = "extent", offset = 0 : i64, path = "EXTENT_FILE", scope = []} : () -> tensor<1xi64>
  %weights = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "/not/read", scope = []} : () -> tensor<4xf32>
  %one = onnx.Constant dense<1> : tensor<1xi64>
  %dim = "onnx.Add"(%extent, %one) : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
  %shape = "onnx.Concat"(%dim, %dim) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
  %result = "onnx.Reshape"(%weights, %shape) {allowzero = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2x2xf32>
  return %result : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @deferred_shape_calculation(
// CHECK-NOT: name = "extent"
// CHECK-DAG: %[[WEIGHTS:[^ ]+]] = "onnx.InitializerSource"() {{.*}}name = "weights"
// CHECK-DAG: %[[SHAPE:[^ ]+]] = onnx.Constant dense<2> : tensor<2xi64>
// CHECK: %[[VALUE:[^ ]+]] = "onnx.DeferredFoldable"(%[[WEIGHTS]], %[[SHAPE]])
// CHECK: %[[RESHAPE:[^ ]+]] = "onnx.Reshape"
// CHECK: onnx.Yield %[[RESHAPE]]
// CHECK: return %[[VALUE]]
