// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: %python -c "import struct, sys; open(sys.argv[1], 'wb').write(struct.pack('<qq', 1, 1))" %t.extent
// RUN: sed 's|EXTENT_FILE|%t.extent|g' %s | onnx-mlir-opt --onnx-materialize-initializer-sources=skip-all -o %t.imported
// RUN: FileCheck %s --check-prefix=IMPORT < %t.imported
// RUN: onnx-mlir-opt --constprop-onnx %t.imported -o %t.nonhybrid
// RUN: FileCheck %s --check-prefix=EXPOSED < %t.nonhybrid
// RUN: onnx-mlir-opt --constprop-onnx %t.nonhybrid | FileCheck %s --check-prefix=FOLDED
// RUN: onnx-mlir-opt --onnx-hybrid-transform %t.imported -o %t.hybrid
// RUN: FileCheck %s --check-prefix=EXPOSED < %t.hybrid
// RUN: onnx-mlir-opt --constprop-onnx %t.hybrid | FileCheck %s --check-prefix=FOLDED

// Import cannot follow a shape through a control-flow result. Once the
// pass exposes the shape computation, it materializes the required extent.
// The initializer being reshaped remains replaceable.
func.func @loop_produced_extent() -> tensor<2x2xf32> {
  %extent = "onnx.InitializerSource"() {kind = "external_data", length = 16 : i64, name = "extent", offset = 0 : i64, path = "EXTENT_FILE", scope = []} : () -> tensor<2xi64>
  %weights = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<4xf32>
  %trip = onnx.Constant dense<1> : tensor<i64>
  %none = "onnx.NoValue"() {value} : () -> none
  %shape = "onnx.Loop"(%trip, %none, %extent) ({
  ^bb0(%iter: tensor<i64>, %cond: tensor<i1>, %carried: tensor<2xi64>):
    %one = onnx.Constant dense<1> : tensor<2xi64>
    %next = "onnx.Add"(%carried, %one) : (tensor<2xi64>, tensor<2xi64>) -> tensor<2xi64>
    onnx.Yield %cond, %next : tensor<i1>, tensor<2xi64>
  }) : (tensor<i64>, none, tensor<2xi64>) -> tensor<2xi64>
  %result = "onnx.Reshape"(%weights, %shape) {allowzero = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2x2xf32>
  return %result : tensor<2x2xf32>
}

// IMPORT-LABEL: func.func @loop_produced_extent
// IMPORT: "onnx.InitializerSource"() {{.*}}name = "extent"
// IMPORT: "onnx.Loop"

// EXPOSED-LABEL: func.func @loop_produced_extent
// EXPOSED-NOT: name = "extent"
// EXPOSED: "onnx.InitializerSource"() {{.*}}name = "weights"
// EXPOSED-NOT: "onnx.Loop"
// EXPOSED: "onnx.Reshape"
// EXPOSED-NOT: name = "extent"
// EXPOSED: return

// FOLDED-LABEL: func.func @loop_produced_extent
// FOLDED-NOT: name = "extent"
// FOLDED-DAG: onnx.Constant dense<2> : tensor<2xi64>
// FOLDED-DAG: "onnx.InitializerSource"() {{.*}}name = "weights"
// FOLDED: "onnx.DeferredFoldable"
// FOLDED: "onnx.Reshape"
// FOLDED: onnx.Yield

// IMPORT-LABEL: func.func @if_produced_extent
// IMPORT: "onnx.InitializerSource"() {{.*}}name = "extent"
// IMPORT: "onnx.If"

// EXPOSED-LABEL: func.func @if_produced_extent
// EXPOSED-NOT: name = "extent"
// EXPOSED: "onnx.InitializerSource"() {{.*}}name = "weights"
// EXPOSED-NOT: "onnx.If"
// EXPOSED: "onnx.Reshape"
// EXPOSED-NOT: name = "extent"
// EXPOSED: return

// FOLDED-LABEL: func.func @if_produced_extent
// FOLDED-NOT: name = "extent"
// FOLDED-DAG: onnx.Constant dense<2> : tensor<2xi64>
// FOLDED-DAG: "onnx.InitializerSource"() {{.*}}name = "weights"
// FOLDED: "onnx.DeferredFoldable"
// FOLDED: "onnx.Reshape"
// FOLDED: onnx.Yield
func.func @if_produced_extent() -> tensor<2x2xf32> {
  %extent = "onnx.InitializerSource"() {kind = "external_data", length = 16 : i64, name = "extent", offset = 0 : i64, path = "EXTENT_FILE", scope = []} : () -> tensor<2xi64>
  %weights = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<4xf32>
  %condition = onnx.Constant dense<true> : tensor<i1>
  %shape = "onnx.If"(%condition) ({
    %one = onnx.Constant dense<1> : tensor<2xi64>
    %next = "onnx.Add"(%extent, %one) : (tensor<2xi64>, tensor<2xi64>) -> tensor<2xi64>
    onnx.Yield %next : tensor<2xi64>
  }, {
    onnx.Yield %extent : tensor<2xi64>
  }) : (tensor<i1>) -> tensor<2xi64>
  %result = "onnx.Reshape"(%weights, %shape) {allowzero = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2x2xf32>
  return %result : tensor<2x2xf32>
}
