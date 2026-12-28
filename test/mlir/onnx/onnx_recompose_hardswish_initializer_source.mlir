// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: %python -c "import pathlib,struct,sys; p=pathlib.Path(sys.argv[2]); p.write_bytes(struct.pack('<4f',3,0,6,5)); print(pathlib.Path(sys.argv[1]).read_text().replace('@DATA@',p.resolve().as_posix()))" %s %t.bin > %t.mlir
// RUN: onnx-mlir-opt --recompose-onnx %t.mlir 2> %t.remarks | FileCheck %s --check-prefixes=FUSED,CHECK,EAGER
// RUN: FileCheck %s --check-prefix=FREEZE --input-file=%t.remarks
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=false --recompose-onnx %t.mlir | FileCheck %s --check-prefix=STRICT
// RUN: onnx-mlir-opt --recompose-onnx="enable-initializer-backed-hardswish=false" %t.mlir 2>&1 | FileCheck %s --check-prefixes=STRICT,EAGER --implicit-check-not="was compiled as a constant"

// Disable decomposition in the hybrid pass so its result shows recomposition.
// RUN: onnx-mlir-opt --onnx-hybrid-transform="decomposition=false" %t.mlir | FileCheck %s --check-prefixes=FUSED,EAGER
// RUN: onnx-mlir-opt --onnx-hybrid-transform="decomposition=false enable-initializer-backed-hardswish=false" %t.mlir 2>&1 | FileCheck %s --check-prefixes=STRICT,EAGER --implicit-check-not="was compiled as a constant"
// RUN: onnx-mlir-opt --onnx-op-transform %t.mlir | FileCheck %s --check-prefixes=FUSED,EAGER
// RUN: onnx-mlir-opt --mlir-print-op-on-diagnostic=false --onnx-op-transform="enable-initializer-backed-hardswish=false" %t.mlir 2>&1 | FileCheck %s --check-prefixes=STRICT,EAGER --implicit-check-not="was compiled as a constant"

// FREEZE-DAG: remark: Initializer 'three' was compiled as a constant by HardSwish recomposition. Updating its value requires a full recompilation.
// FREEZE-DAG: remark: Initializer 'zero' was compiled as a constant by HardSwish recomposition. Updating its value requires a full recompilation.
// FREEZE-DAG: remark: Initializer 'six' was compiled as a constant by HardSwish recomposition. Updating its value requires a full recompilation.
// FREEZE-NOT: remark: Initializer 'six' was compiled as a constant

func.func @hardswish_with_initializer_coefficients(%x: tensor<8xf32>) -> tensor<8xf32> {
  %three = "onnx.InitializerSource"() {kind = "external_data", name = "three", length = 4 : i64, offset = 0 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %zero = "onnx.InitializerSource"() {kind = "external_data", name = "zero", length = 4 : i64, offset = 4 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %six = "onnx.InitializerSource"() {kind = "external_data", name = "six", length = 4 : i64, offset = 8 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %shifted = "onnx.Add"(%x, %three) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %clipped = "onnx.Clip"(%shifted, %zero, %six) : (tensor<8xf32>, tensor<f32>, tensor<f32>) -> tensor<8xf32>
  %scaled = "onnx.Div"(%clipped, %six) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %result = "onnx.Mul"(%x, %scaled) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %result : tensor<8xf32>
}

// FUSED-LABEL: func.func @hardswish_with_initializer_coefficients
// FUSED-NOT: onnx.InitializerSource
// FUSED: %[[RESULT:.*]] = "onnx.HardSwish"(%arg0)
// FUSED: return %[[RESULT]]

// STRICT-LABEL: func.func @hardswish_with_initializer_coefficients
// STRICT-COUNT-3: "onnx.InitializerSource"
// STRICT: "onnx.Div"
// STRICT: "onnx.Mul"
// STRICT-NEXT: return

func.func @input_shared_with_coefficient() -> (tensor<f32>, tensor<f32>) {
  %three = "onnx.InitializerSource"() {kind = "external_data", name = "three", length = 4 : i64, offset = 0 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %zero = "onnx.Constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
  %six = "onnx.Constant"() {value = dense<6.0> : tensor<f32>} : () -> tensor<f32>
  %shifted = "onnx.Add"(%three, %three) : (tensor<f32>, tensor<f32>) -> tensor<f32>
  %clipped = "onnx.Clip"(%shifted, %zero, %six) : (tensor<f32>, tensor<f32>, tensor<f32>) -> tensor<f32>
  %scaled = "onnx.Div"(%clipped, %six) : (tensor<f32>, tensor<f32>) -> tensor<f32>
  %result = "onnx.Mul"(%three, %scaled) : (tensor<f32>, tensor<f32>) -> tensor<f32>
  return %result, %three : tensor<f32>, tensor<f32>
}

// CHECK-LABEL: func.func @input_shared_with_coefficient
// CHECK: %[[THREE:[^ ]+]] = {{.*}}onnx.Constant{{.*}}dense<3.000000e+00>
// CHECK: %[[RESULT:.*]] = "onnx.HardSwish"(%[[THREE]])
// CHECK: return %[[RESULT]], %[[THREE]]

func.func @input_also_defined_by_div(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  %three = "onnx.InitializerSource"() {kind = "external_data", name = "three", length = 4 : i64, offset = 0 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %zero = "onnx.Constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
  %six = "onnx.Constant"() {value = dense<6.0> : tensor<f32>} : () -> tensor<f32>
  %x = "onnx.Div"(%a, %b) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  %shifted = "onnx.Add"(%x, %three) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %clipped = "onnx.Clip"(%shifted, %zero, %six) : (tensor<8xf32>, tensor<f32>, tensor<f32>) -> tensor<8xf32>
  %scaled = "onnx.Div"(%clipped, %six) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %result = "onnx.Mul"(%scaled, %x) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %result : tensor<8xf32>
}

// CHECK-LABEL: func.func @input_also_defined_by_div
// CHECK: %[[X:[^ ]+]] = "onnx.Div"(%arg0, %arg1)
// CHECK: %[[RESULT:.*]] = "onnx.HardSwish"(%[[X]])
// CHECK: return %[[RESULT]]

func.func @clip_with_different_divisor(%x: tensor<8xf32>) -> tensor<8xf32> {
  %three = "onnx.InitializerSource"() {kind = "external_data", name = "three", length = 4 : i64, offset = 0 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %zero = "onnx.Constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
  %six = "onnx.Constant"() {value = dense<6.0> : tensor<f32>} : () -> tensor<f32>
  %five = "onnx.InitializerSource"() {kind = "external_data", name = "five", length = 4 : i64, offset = 12 : i64, path = "@DATA@", scope = []} : () -> tensor<f32>
  %shifted = "onnx.Add"(%x, %three) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %clipped = "onnx.Clip"(%shifted, %zero, %six) : (tensor<8xf32>, tensor<f32>, tensor<f32>) -> tensor<8xf32>
  %scaled = "onnx.Div"(%clipped, %five) : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  %result = "onnx.Mul"(%x, %scaled) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %result : tensor<8xf32>
}

// CHECK-LABEL: func.func @clip_with_different_divisor
// CHECK: "onnx.InitializerSource"() {{.*}}name = "three"
// CHECK: "onnx.InitializerSource"() {{.*}}name = "five"
// CHECK: "onnx.Div"
// CHECK: "onnx.Mul"
// CHECK-NOT: "onnx.HardSwish"

func.func @hardswish_with_hardsigmoid(%x: tensor<8xf32>) -> tensor<8xf32> {
  %sigmoid = "onnx.HardSigmoid"(%x) {alpha = 0.16666667 : f32, beta = 0.5 : f32} : (tensor<8xf32>) -> tensor<8xf32>
  %result = "onnx.Mul"(%x, %sigmoid) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %result : tensor<8xf32>
}

// EAGER-LABEL: func.func @hardswish_with_hardsigmoid
// EAGER: %[[RESULT:.*]] = "onnx.HardSwish"(%arg0)
// EAGER: return %[[RESULT]]
