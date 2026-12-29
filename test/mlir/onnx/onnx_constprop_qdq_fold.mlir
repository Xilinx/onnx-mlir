// RUN: onnx-mlir-opt --split-input-file %s -constprop-onnx="enable-quant-const-fold enable-dequant-const-fold" | FileCheck %s
// RUN: onnx-mlir-opt --split-input-file %s -constprop-onnx | FileCheck %s --check-prefix=DISABLED

//===----------------------------------------------------------------------===//
// Positive cases.
//===----------------------------------------------------------------------===//

// Per-tensor, zero point = 0. 1.0/0.5=2, 2.0/0.5=4, 3.0/0.5=6.
// The fold is gated behind enable-quant-const-fold, so it is off by default.
func.func @fold_q_per_tensor() -> tensor<3xui8> {
  %x = onnx.Constant dense<[1.0, 2.0, 3.0]> : tensor<3xf32>
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<3xf32>, tensor<f32>, tensor<ui8>) -> tensor<3xui8>
  return %q : tensor<3xui8>
}

// CHECK-LABEL: @fold_q_per_tensor
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<[2, 4, 6]> : tensor<3xui8>

// DISABLED-LABEL: @fold_q_per_tensor
// DISABLED: onnx.QuantizeLinear

// -----

// Per-tensor with a non-zero zero point. round(4.0/0.5)+10 = 8+10 = 18.
func.func @fold_q_with_zp() -> tensor<2xui8> {
  %x = onnx.Constant dense<[4.0, 0.0]> : tensor<2xf32>
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %zp = onnx.Constant dense<10> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2xui8>
  return %q : tensor<2xui8>
}

// CHECK-LABEL: @fold_q_with_zp
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<[18, 10]> : tensor<2xui8>

// -----

// Round to nearest, ties to even: 0.5->0, 1.5->2, 2.5->2, 3.5->4 with scale 1.
func.func @fold_q_round_ties_even() -> tensor<4xi8> {
  %x = onnx.Constant dense<[0.5, 1.5, 2.5, 3.5]> : tensor<4xf32>
  %scale = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<i8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4xf32>, tensor<f32>, tensor<i8>) -> tensor<4xi8>
  return %q : tensor<4xi8>
}

// CHECK-LABEL: @fold_q_round_ties_even
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<[0, 2, 2, 4]> : tensor<4xi8>

// -----

// Saturation: 1000/1=1000 clips to 255 (ui8 max), -5/1 clips to 0 (ui8 min).
func.func @fold_q_saturate() -> tensor<2xui8> {
  %x = onnx.Constant dense<[1000.0, -5.0]> : tensor<2xf32>
  %scale = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2xui8>
  return %q : tensor<2xui8>
}

// CHECK-LABEL: @fold_q_saturate
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<[255, 0]> : tensor<2xui8>

// -----

// Per-axis along axis 0: row 0 uses scale 0.5, row 1 uses scale 0.25.
// row0: [2.0/0.5, 4.0/0.5] = [4, 8]; row1: [1.0/0.25, 2.0/0.25] = [4, 8].
func.func @fold_q_per_axis() -> tensor<2x2xi8> {
  %x = onnx.Constant dense<[[2.0, 4.0], [1.0, 2.0]]> : tensor<2x2xf32>
  %scale = onnx.Constant dense<[5.000000e-01, 2.500000e-01]> : tensor<2xf32>
  %zp = onnx.Constant dense<[0, 0]> : tensor<2xi8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x2xi8>
  return %q : tensor<2x2xi8>
}

// CHECK-LABEL: @fold_q_per_axis
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<{{\[}}[4, 8], [4, 8]]> : tensor<2x2xi8>

// -----

// No zero point operand (None). round(2.0/0.5) = 4.
func.func @fold_q_no_zp() -> tensor<1xi8> {
  %x = onnx.Constant dense<[2.0]> : tensor<1xf32>
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %none = "onnx.NoValue"() {value} : () -> none
  %q = "onnx.QuantizeLinear"(%x, %scale, %none) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1xf32>, tensor<f32>, none) -> tensor<1xi8>
  return %q : tensor<1xi8>
}

// CHECK-LABEL: @fold_q_no_zp
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<4> : tensor<1xi8>

// -----

// End-to-end: Const(fp) -> Q -> DQ collapses all the way to a Const(fp), since
// the Q and DQ folders are enabled (enable-quant-const-fold + enable-dequant-const-fold).
func.func @fold_q_then_dq() -> tensor<3xf32> {
  %x = onnx.Constant dense<[1.0, 2.0, 3.0]> : tensor<3xf32>
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<3xf32>, tensor<f32>, tensor<ui8>) -> tensor<3xui8>
  %dq = "onnx.DequantizeLinear"(%q, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64} : (tensor<3xui8>, tensor<f32>, tensor<ui8>) -> tensor<3xf32>
  return %dq : tensor<3xf32>
}

// CHECK-LABEL: @fold_q_then_dq
// CHECK-NOT: onnx.QuantizeLinear
// CHECK-NOT: onnx.DequantizeLinear
// CHECK: onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00]> : tensor<3xf32>

// -----

// Saturates to ui8 upper bound rather than wrapping (260 -> 255, not 4).
func.func @quant_saturates_uint8_upper() -> tensor<1xui8> {
  %x = onnx.Constant dense<[260.0]> : tensor<1xf32>
  %scale = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1xf32>, tensor<f32>, tensor<ui8>) -> tensor<1xui8>
  return %q : tensor<1xui8>
}

// CHECK-LABEL: @quant_saturates_uint8_upper
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<255> : tensor<1xui8>

// -----

// Saturation happens after the zero point is added (250 + 10 = 260 -> 255).
func.func @quant_saturates_uint8_after_zp_add() -> tensor<1xui8> {
  %x = onnx.Constant dense<[250.0]> : tensor<1xf32>
  %scale = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %zp = onnx.Constant dense<10> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1xf32>, tensor<f32>, tensor<ui8>) -> tensor<1xui8>
  return %q : tensor<1xui8>
}

// CHECK-LABEL: @quant_saturates_uint8_after_zp_add
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<255> : tensor<1xui8>

// -----

// Saturates to i8 lower bound (-200 -> -128).
func.func @quant_saturates_int8_lower() -> tensor<1xi8> {
  %x = onnx.Constant dense<[-200.0]> : tensor<1xf32>
  %scale = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<i8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1xf32>, tensor<f32>, tensor<i8>) -> tensor<1xi8>
  return %q : tensor<1xi8>
}

// CHECK-LABEL: @quant_saturates_int8_lower
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<-128> : tensor<1xi8>

// -----

// Ties round to even in both directions (2.5->2, 3.5->4, -2.5->-2, -3.5->-4).
func.func @quant_rounds_ties_to_even() -> tensor<4xi8> {
  %x = onnx.Constant dense<[2.5, 3.5, -2.5, -3.5]> : tensor<4xf32>
  %scale = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<i8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4xf32>, tensor<f32>, tensor<i8>) -> tensor<4xi8>
  return %q : tensor<4xi8>
}

// CHECK-LABEL: @quant_rounds_ties_to_even
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<[2, 4, -2, -4]> : tensor<4xi8>

//===----------------------------------------------------------------------===//
// Negative cases.
//===----------------------------------------------------------------------===//

// -----

// Input is not a constant (function argument): Q must remain.
func.func @no_fold_non_const(%arg0: tensor<3xf32>) -> tensor<3xui8> {
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%arg0, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<3xf32>, tensor<f32>, tensor<ui8>) -> tensor<3xui8>
  return %q : tensor<3xui8>
}

// CHECK-LABEL: @no_fold_non_const
// CHECK: onnx.QuantizeLinear

// -----

// Blocked quantization (block_size != 0): Q must remain.
func.func @no_fold_blocked() -> tensor<4xui8> {
  %x = onnx.Constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %scale = onnx.Constant dense<[5.000000e-01, 5.000000e-01]> : tensor<2xf32>
  %zp = onnx.Constant dense<[0, 0]> : tensor<2xui8>
  %q = "onnx.QuantizeLinear"(%x, %scale, %zp) {axis = 0 : si64, block_size = 2 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4xf32>, tensor<2xf32>, tensor<2xui8>) -> tensor<4xui8>
  return %q : tensor<4xui8>
}

// CHECK-LABEL: @no_fold_blocked
// CHECK: onnx.QuantizeLinear

// -----

// A duplicated DequantizeLinear of the same requantize output feeding a Concat
// (Const MatMul -> Q -> {DQ, DQ} -> Concat) is still a constant island: the two
// DQs are siblings of the same constant, not an activation, so the whole thing
// folds. [[1,2],[3,4]] . [[.5,1],[1.5,2]] = [[3.5,5],[7.5,11]]; concat with self.
func.func @fold_matmul_dup_dq_concat() -> tensor<2x4xf32> {
  %a = onnx.Constant dense<[[2, 4], [6, 8]]> : tensor<2x2xui8>
  %b = onnx.Constant dense<[[1, 2], [3, 4]]> : tensor<2x2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %adq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x2xf32>
  %bdq = "onnx.DequantizeLinear"(%b, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x2xf32>
  %mm = "onnx.MatMul"(%adq, %bdq) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %q = "onnx.QuantizeLinear"(%mm, %s, %z) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2x2xui8>
  %d1 = "onnx.DequantizeLinear"(%q, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x2xf32>
  %d2 = "onnx.DequantizeLinear"(%q, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x2xf32>
  %cat = "onnx.Concat"(%d1, %d2) {axis = 1 : si64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  return %cat : tensor<2x4xf32>
}

// CHECK-LABEL: @fold_matmul_dup_dq_concat
// CHECK-NOT: onnx.MatMul
// CHECK-NOT: onnx.Concat
// CHECK: onnx.Constant dense<{{\[}}[3.500000e+00, 5.000000e+00, 3.500000e+00, 5.000000e+00], [7.500000e+00, 1.100000e+01, 7.500000e+00, 1.100000e+01]]> : tensor<2x4xf32>

// -----

// Constant compute (Cos) whose result is requantized before flowing into an
// activation: the QuantizeLinear terminates the constant island because genuine
// compute produced its input, so Cos and the inner Q/DQ fold to a quantized
// constant feeding Mul(const, activation) -- the rotary sin/cos pattern.
func.func @fold_compute_before_requantize_into_activation(%act: tensor<3xf32>) -> tensor<3xf32> {
  %xq = onnx.Constant dense<[1, 2, 3]> : tensor<3xui8>
  %scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%xq, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64} : (tensor<3xui8>, tensor<f32>, tensor<ui8>) -> tensor<3xf32>
  %cos = "onnx.Cos"(%dq) : (tensor<3xf32>) -> tensor<3xf32>
  %q = "onnx.QuantizeLinear"(%cos, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<3xf32>, tensor<f32>, tensor<ui8>) -> tensor<3xui8>
  %dq2 = "onnx.DequantizeLinear"(%q, %scale, %zp) {axis = 1 : si64, block_size = 0 : si64} : (tensor<3xui8>, tensor<f32>, tensor<ui8>) -> tensor<3xf32>
  %mul = "onnx.Mul"(%dq2, %act) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
  return %mul : tensor<3xf32>
}

// CHECK-LABEL: @fold_compute_before_requantize_into_activation
// CHECK-NOT: onnx.Cos
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<[2, 1, 0]> : tensor<3xui8>
// CHECK: onnx.DequantizeLinear
// CHECK: onnx.Mul

// -----

// A dequantize-slice-requantize round trip with the same scale and zero point,
// held in different constants, slices the integer constant directly.
func.func @skip_qdq_round_trip_slice() -> tensor<2x2xui16> {
  %x = onnx.Constant dense<[[0, 1, 2], [65535, 40000, 7]]> : tensor<2x3xui16>
  %s1 = onnx.Constant dense<1.000000e-03> : tensor<f32>
  %z1 = onnx.Constant dense<32768> : tensor<ui16>
  %s2 = onnx.Constant dense<1.000000e-03> : tensor<f32>
  %z2 = onnx.Constant dense<32768> : tensor<ui16>
  %starts = onnx.Constant dense<1> : tensor<1xi64>
  %ends = onnx.Constant dense<3> : tensor<1xi64>
  %axes = onnx.Constant dense<1> : tensor<1xi64>
  %dq = "onnx.DequantizeLinear"(%x, %s1, %z1) {axis = 1 : si64, block_size = 0 : si64} : (tensor<2x3xui16>, tensor<f32>, tensor<ui16>) -> tensor<2x3xf32>
  %sl = "onnx.Slice"(%dq, %starts, %ends, %axes, %axes) : (tensor<2x3xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2x2xf32>
  %q = "onnx.QuantizeLinear"(%sl, %s2, %z2) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<f32>, tensor<ui16>) -> tensor<2x2xui16>
  return %q : tensor<2x2xui16>
}

// CHECK-LABEL: @skip_qdq_round_trip_slice
// CHECK-NOT: onnx.DequantizeLinear
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<{{\[}}[1, 2], [40000, 7]]> : tensor<2x2xui16>

// DISABLED-LABEL: @skip_qdq_round_trip_slice
// DISABLED: onnx.DequantizeLinear
// DISABLED: onnx.QuantizeLinear

// -----

// The round trip is skipped for one user of the DQ and the DQ fold handles the
// other, which requantizes with another scale: 2 * 0.5 / 0.25 = 4.
func.func @skip_qdq_round_trip_one_of_two_users() -> (tensor<2x2xi8>, tensor<2x2xi8>) {
  %x = onnx.Constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %s2 = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%x, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<2x2xi8>, tensor<f32>, tensor<i8>) -> tensor<2x2xf32>
  %t1 = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %q1 = "onnx.QuantizeLinear"(%t1, %s, %z) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<f32>, tensor<i8>) -> tensor<2x2xi8>
  %t2 = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %q2 = "onnx.QuantizeLinear"(%t2, %s2, %z) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<f32>, tensor<i8>) -> tensor<2x2xi8>
  return %q1, %q2 : tensor<2x2xi8>, tensor<2x2xi8>
}

// CHECK-LABEL: @skip_qdq_round_trip_one_of_two_users
// CHECK-NOT: onnx.DequantizeLinear
// CHECK-NOT: onnx.QuantizeLinear
// CHECK-DAG: onnx.Constant dense<{{\[}}[1, 3], [2, 4]]> : tensor<2x2xi8>
// CHECK-DAG: onnx.Constant dense<{{\[}}[2, 6], [4, 8]]> : tensor<2x2xi8>

// -----

// A per-axis scale is not skipped: after the transpose the Q reads another
// channel's scale. The folds give round(x * s[i] / s[j]) instead:
// [[1*0.5/0.5, 3*0.25/0.5], [2*0.5/0.25, 4*0.25/0.25]] = [[1, 2], [4, 4]]
// (1.5 rounds to 2).
func.func @no_skip_qdq_round_trip_per_axis() -> tensor<2x2xi8> {
  %x = onnx.Constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>
  %s = onnx.Constant dense<[5.000000e-01, 2.500000e-01]> : tensor<2xf32>
  %z = onnx.Constant dense<0> : tensor<2xi8>
  %dq = "onnx.DequantizeLinear"(%x, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x2xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x2xf32>
  %t = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %q = "onnx.QuantizeLinear"(%t, %s, %z) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x2xi8>
  return %q : tensor<2x2xi8>
}

// CHECK-LABEL: @no_skip_qdq_round_trip_per_axis
// CHECK-NOT: onnx.QuantizeLinear
// CHECK: onnx.Constant dense<{{\[}}[1, 2], [4, 4]]> : tensor<2x2xi8>

// -----

// A round trip that does not stay in a constant island is left alone, like
// the DQ fold: the requantized weight feeds an activation through a DQ.
func.func @no_skip_qdq_round_trip_into_activation(%act: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %x = onnx.Constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%x, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<2x2xi8>, tensor<f32>, tensor<i8>) -> tensor<2x2xf32>
  %t = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %q = "onnx.QuantizeLinear"(%t, %s, %z) {axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<f32>, tensor<i8>) -> tensor<2x2xi8>
  %dq2 = "onnx.DequantizeLinear"(%q, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<2x2xi8>, tensor<f32>, tensor<i8>) -> tensor<2x2xf32>
  %mm = "onnx.MatMul"(%act, %dq2) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  return %mm : tensor<2x2xf32>
}

// CHECK-LABEL: @no_skip_qdq_round_trip_into_activation
// CHECK: onnx.DequantizeLinear
// CHECK: onnx.Transpose
// CHECK: onnx.QuantizeLinear
