// Verify that quant-types followed by constprop-onnx does not crash or
// miscompute. The IsIntOrFloatType constraint on element-wise const-prop
// patterns causes them to skip quantized-typed constants. For rearrangement
// ops (like Transpose), the ValuesHaveSameDType constraint ensures const-prop
// is skipped when input/output element types differ (e.g. one side is
// quantized and the other is not, or different quantization parameters).

// RUN: onnx-mlir-opt %s --quant-types --constprop-onnx | FileCheck %s

func.func @add_two_quantized_constants() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %b = onnx.Constant dense<[6, 12]> : tensor<2xui8>
  %b_scale = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %b_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %b_dq = "onnx.DequantizeLinear"(%b, %b_scale, %b_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %add = "onnx.Add"(%a_dq, %b_dq) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%add, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  return %final : tensor<2xf32>
}

// CHECK-LABEL: @add_two_quantized_constants
// CHECK:         onnx.Constant {value = dense<[10, 20]> : tensor<2xui8>} : tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK:         onnx.Constant {value = dense<[6, 12]> : tensor<2xui8>} : tensor<2x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK:         onnx.Add
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 2.500000e-01>>, tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>)


func.func @mul_two_quantized_constants() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %b = onnx.Constant dense<[8, 4]> : tensor<2xui8>
  %b_scale = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %b_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %b_dq = "onnx.DequantizeLinear"(%b, %b_scale, %b_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %mul = "onnx.Mul"(%a_dq, %b_dq) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%mul, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  return %final : tensor<2xf32>
}

// CHECK-LABEL: @mul_two_quantized_constants
// CHECK:         onnx.Constant {value = dense<[10, 20]> : tensor<2xui8>} : tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK:         onnx.Constant {value = dense<[8, 4]> : tensor<2xui8>} : tensor<2x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK:         onnx.Mul
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 2.500000e-01>>, tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>)


func.func @sub_two_quantized_constants() -> tensor<2xf32> {
  %a = onnx.Constant dense<[20, 40]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %b = onnx.Constant dense<[6, 12]> : tensor<2xui8>
  %b_scale = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %b_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %b_dq = "onnx.DequantizeLinear"(%b, %b_scale, %b_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %sub = "onnx.Sub"(%a_dq, %b_dq) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%sub, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  return %final : tensor<2xf32>
}

// CHECK-LABEL: @sub_two_quantized_constants
// CHECK:         onnx.Sub
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<2x!quant.uniform<u8:f32, 2.500000e-01>>)


func.func @neg_quantized_constant() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %neg = "onnx.Neg"(%a_dq) : (tensor<2xf32>) -> tensor<2xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%neg, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  return %final : tensor<2xf32>
}

// CHECK-LABEL: @neg_quantized_constant
// CHECK:         onnx.Neg
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>)
// CHECK:         quant.scast


func.func @relu_quantized_constant() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %relu = "onnx.Relu"(%a_dq) : (tensor<2xf32>) -> tensor<2xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%relu, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  return %final : tensor<2xf32>
}

// CHECK-LABEL: @relu_quantized_constant
// CHECK:         onnx.Relu
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>)
// CHECK:         quant.scast


func.func @matmul_two_quantized_constants() -> tensor<2x2xf32> {
  %a = onnx.Constant dense<[[10, 20], [30, 40]]> : tensor<2x2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %b = onnx.Constant dense<[[2, 4], [6, 8]]> : tensor<2x2xui8>
  %b_scale = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %b_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x2xf32>
  %b_dq = "onnx.DequantizeLinear"(%b, %b_scale, %b_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x2xf32>

  %matmul = "onnx.MatMul"(%a_dq, %b_dq) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%matmul, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x2xf32>, tensor<f32>, tensor<ui8>) -> tensor<2x2xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x2xf32>

  return %final : tensor<2x2xf32>
}

// CHECK-LABEL: @matmul_two_quantized_constants
// CHECK:         onnx.Constant {value = dense<{{.*}}> : tensor<2x2xui8>} : tensor<2x2x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK:         onnx.Constant {value = dense<{{.*}}> : tensor<2x2xui8>} : tensor<2x2x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK:         onnx.MatMul


func.func @reduce_sum_quantized_constant() -> tensor<1xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %reduce = "onnx.ReduceSum"(%a_dq, %axes) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2xf32>, tensor<1xi64>) -> tensor<1xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%reduce, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1xf32>, tensor<f32>, tensor<ui8>) -> tensor<1xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<1xui8>, tensor<f32>, tensor<ui8>) -> tensor<1xf32>

  return %final : tensor<1xf32>
}

// CHECK-LABEL: @reduce_sum_quantized_constant
// CHECK:         onnx.ReduceSum
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK:         quant.scast


// Unary ops with quantized input (from DQL) but no Q on output — should NOT
// be folded because IsIntOrFloatType blocks quantized inputs.

func.func @neg_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Neg"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @neg_quantized_input_float_output
// CHECK:         onnx.Neg
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @relu_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Relu"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @relu_quantized_input_float_output
// CHECK:         onnx.Relu
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @abs_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Abs"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @abs_quantized_input_float_output
// CHECK:         onnx.Abs
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @ceil_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Ceil"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @ceil_quantized_input_float_output
// CHECK:         onnx.Ceil
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @floor_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Floor"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @floor_quantized_input_float_output
// CHECK:         onnx.Floor
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @round_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Round"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @round_quantized_input_float_output
// CHECK:         onnx.Round
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @cos_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Cos"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @cos_quantized_input_float_output
// CHECK:         onnx.Cos
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @sin_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Sin"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @sin_quantized_input_float_output
// CHECK:         onnx.Sin
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @erf_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Erf"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @erf_quantized_input_float_output
// CHECK:         onnx.Erf
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @exp_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Exp"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @exp_quantized_input_float_output
// CHECK:         onnx.Exp
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @log_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Log"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @log_quantized_input_float_output
// CHECK:         onnx.Log
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @sigmoid_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Sigmoid"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @sigmoid_quantized_input_float_output
// CHECK:         onnx.Sigmoid
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @sqrt_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Sqrt"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @sqrt_quantized_input_float_output
// CHECK:         onnx.Sqrt
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


func.func @reciprocal_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %z = onnx.Constant dense<0> : tensor<ui8>
  %dq = "onnx.DequantizeLinear"(%a, %s, %z) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>
  %r = "onnx.Reciprocal"(%dq) : (tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: @reciprocal_quantized_input_float_output
// CHECK:         onnx.Reciprocal
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2xf32>


// Transpose with quantized input but no Q on output — should NOT be folded
func.func @transpose_quantized_input_float_output() -> tensor<2x1xf32> {
  %a = onnx.Constant dense<[[10, 20]]> : tensor<1x2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<1x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x2xf32>

  %t = "onnx.Transpose"(%a_dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>

  return %t : tensor<2x1xf32>
}

// CHECK-LABEL: @transpose_quantized_input_float_output
// CHECK:         onnx.Transpose
// CHECK-SAME:      (tensor<1x2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2x1xf32>


// Transpose with different input/output quantized types — should NOT be folded
func.func @transpose_quantized_dtype_mismatch() -> tensor<2x1xf32> {
  %a = onnx.Constant dense<[[10, 20]]> : tensor<1x2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<1x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x2xf32>

  %t = "onnx.Transpose"(%a_dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>

  %out_scale = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%t, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x1xf32>, tensor<f32>, tensor<ui8>) -> tensor<2x1xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x1xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x1xf32>

  return %final : tensor<2x1xf32>
}

// CHECK-LABEL: @transpose_quantized_dtype_mismatch
// CHECK:         onnx.Transpose
// CHECK-SAME:      (tensor<1x2x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<2x1x!quant.uniform<u8:f32, 2.500000e-01>>


// Transpose with matching input/output quantized types — should still be folded
func.func @transpose_quantized_constant() -> tensor<2x1xf32> {
  %a = onnx.Constant dense<[[10, 20]]> : tensor<1x2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<1x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x2xf32>

  %t = "onnx.Transpose"(%a_dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%t, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x1xf32>, tensor<f32>, tensor<ui8>) -> tensor<2x1xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x1xui8>, tensor<f32>, tensor<ui8>) -> tensor<2x1xf32>

  return %final : tensor<2x1xf32>
}

// CHECK-LABEL: @transpose_quantized_constant
// CHECK-NOT:     onnx.Transpose
// CHECK:         onnx.Constant
// CHECK:         quant.scast


// Per-axis Q along input axis 1; after perm=[1,0] the quant axis becomes 0.
// Input/output use the same per-axis scales — fold transpose into the constant.
func.func @transpose_per_axis_quant_constant() -> tensor<2x1xf32> {
  %a = onnx.Constant dense<[[10, 20]]> : tensor<1x2xui8>
  %a_scale = onnx.Constant dense<[5.000000e-01, 5.000000e-01]> : tensor<2xf32>
  %a_zp = onnx.Constant dense<[0, 0]> : tensor<2xui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 1 : si64, block_size = 0 : si64} : (tensor<1x2xui8>, tensor<2xf32>, tensor<2xui8>) -> tensor<1x2xf32>

  %t = "onnx.Transpose"(%a_dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>

  %out_scale = onnx.Constant dense<[5.000000e-01, 5.000000e-01]> : tensor<2xf32>
  %out_zp = onnx.Constant dense<[0, 0]> : tensor<2xui8>
  %q = "onnx.QuantizeLinear"(%t, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x1xf32>, tensor<2xf32>, tensor<2xui8>) -> tensor<2x1xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x1xui8>, tensor<2xf32>, tensor<2xui8>) -> tensor<2x1xf32>

  return %final : tensor<2x1xf32>
}

// CHECK-LABEL: @transpose_per_axis_quant_constant
// CHECK-NOT:     onnx.Transpose
// CHECK:         !quant.uniform<u8:f32:0, {5.000000e-01,5.000000e-01}>
// CHECK:         quant.scast


// Same per-axis input path, but output Q uses different per-axis scales than
// the remapped input quant type — transpose const-prop must not fold.
func.func @transpose_per_axis_quant_mismatch_scales() -> tensor<2x1xf32> {
  %a = onnx.Constant dense<[[10, 20]]> : tensor<1x2xui8>
  %a_scale = onnx.Constant dense<[5.000000e-01, 5.000000e-01]> : tensor<2xf32>
  %a_zp = onnx.Constant dense<[0, 0]> : tensor<2xui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 1 : si64, block_size = 0 : si64} : (tensor<1x2xui8>, tensor<2xf32>, tensor<2xui8>) -> tensor<1x2xf32>

  %t = "onnx.Transpose"(%a_dq) {perm = [1, 0]} : (tensor<1x2xf32>) -> tensor<2x1xf32>

  %out_scale = onnx.Constant dense<[5.000000e-01, 2.500000e-01]> : tensor<2xf32>
  %out_zp = onnx.Constant dense<[0, 0]> : tensor<2xui8>
  %q = "onnx.QuantizeLinear"(%t, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<2x1xf32>, tensor<2xf32>, tensor<2xui8>) -> tensor<2x1xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2x1xui8>, tensor<2xf32>, tensor<2xui8>) -> tensor<2x1xf32>

  return %final : tensor<2x1xf32>
}

// CHECK-LABEL: @transpose_per_axis_quant_mismatch_scales
// CHECK:         onnx.Transpose
// CHECK-SAME:      perm = [1, 0]


// Reshape with quantized input but float output — should NOT be folded
func.func @reshape_quantized_input_float_output() -> tensor<1x2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %shape = onnx.Constant dense<[1, 2]> : tensor<2xi64>
  %r = "onnx.Reshape"(%a_dq, %shape) {allowzero = 0 : si64} : (tensor<2xf32>, tensor<2xi64>) -> tensor<1x2xf32>

  return %r : tensor<1x2xf32>
}

// CHECK-LABEL: @reshape_quantized_input_float_output
// CHECK:         onnx.Reshape
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<2xi64>) -> tensor<1x2xf32>


// Reshape with matching input/output quantized types — should still be folded
func.func @reshape_quantized_constant() -> tensor<1x2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %shape = onnx.Constant dense<[1, 2]> : tensor<2xi64>
  %r = "onnx.Reshape"(%a_dq, %shape) {allowzero = 0 : si64} : (tensor<2xf32>, tensor<2xi64>) -> tensor<1x2xf32>

  %out_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %out_zp = onnx.Constant dense<0> : tensor<ui8>
  %q = "onnx.QuantizeLinear"(%r, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1x2xf32>, tensor<f32>, tensor<ui8>) -> tensor<1x2xui8>
  %final = "onnx.DequantizeLinear"(%q, %out_scale, %out_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<1x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x2xf32>

  return %final : tensor<1x2xf32>
}

// CHECK-LABEL: @reshape_quantized_constant
// CHECK-NOT:     onnx.Reshape
// CHECK:         onnx.Constant
// CHECK:         quant.scast


// Unsqueeze with quantized input but float output — should NOT be folded
func.func @unsqueeze_quantized_input_float_output() -> tensor<1x2xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %r = "onnx.Unsqueeze"(%a_dq, %axes) : (tensor<2xf32>, tensor<1xi64>) -> tensor<1x2xf32>

  return %r : tensor<1x2xf32>
}

// CHECK-LABEL: @unsqueeze_quantized_input_float_output
// CHECK:         onnx.Unsqueeze
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<1xi64>) -> tensor<1x2xf32>


// Squeeze with quantized input but float output — should NOT be folded
func.func @squeeze_quantized_input_float_output() -> tensor<2xf32> {
  %a = onnx.Constant dense<[[10, 20]]> : tensor<1x2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<1x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x2xf32>

  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %r = "onnx.Squeeze"(%a_dq, %axes) : (tensor<1x2xf32>, tensor<1xi64>) -> tensor<2xf32>

  return %r : tensor<2xf32>
}

// CHECK-LABEL: @squeeze_quantized_input_float_output
// CHECK:         onnx.Squeeze
// CHECK-SAME:      (tensor<1x2x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<1xi64>) -> tensor<2xf32>


// Gather with quantized input but float output — should NOT be folded
func.func @gather_quantized_input_float_output() -> tensor<1xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %indices = onnx.Constant dense<[0]> : tensor<1xi64>
  %r = "onnx.Gather"(%a_dq, %indices) {axis = 0 : si64} : (tensor<2xf32>, tensor<1xi64>) -> tensor<1xf32>

  return %r : tensor<1xf32>
}

// CHECK-LABEL: @gather_quantized_input_float_output
// CHECK:         onnx.Gather
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<1xi64>) -> tensor<1xf32>


// Slice with quantized input but float output — should NOT be folded
func.func @slice_quantized_input_float_output() -> tensor<1xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %starts = onnx.Constant dense<[0]> : tensor<1xi64>
  %ends = onnx.Constant dense<[1]> : tensor<1xi64>
  %axes = onnx.Constant dense<[0]> : tensor<1xi64>
  %r = "onnx.Slice"(%a_dq, %starts, %ends, %axes, %axes) : (tensor<2xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xf32>

  return %r : tensor<1xf32>
}

// CHECK-LABEL: @slice_quantized_input_float_output
// CHECK:         onnx.Slice
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>


// ReduceMean noop fold with quantized input — should NOT be folded.
// The fold method returns getData() when there are no reduction axes and
// noop_with_empty_axes is set; the IsIntOrFloatType guard prevents a type
// mismatch between the quantized input and the float result.
func.func @reduce_mean_noop_quantized_input_float_output() -> tensor<1xf32> {
  %a = onnx.Constant dense<[10, 20]> : tensor<2xui8>
  %a_scale = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %a_zp = onnx.Constant dense<0> : tensor<ui8>

  %a_dq = "onnx.DequantizeLinear"(%a, %a_scale, %a_zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<2xui8>, tensor<f32>, tensor<ui8>) -> tensor<2xf32>

  %none = "onnx.NoValue"() {value} : () -> none
  %r = "onnx.ReduceMean"(%a_dq, %none) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64} : (tensor<2xf32>, none) -> tensor<1xf32>

  return %r : tensor<1xf32>
}

// CHECK-LABEL: @reduce_mean_noop_quantized_input_float_output
// CHECK:         onnx.ReduceMean
// CHECK-SAME:      (tensor<2x!quant.uniform<u8:f32, 5.000000e-01>>


// Associativity rewrites (AddConstAssociative*, MulConstAssociative*) on
// chains whose values have quantized element types. Every Add/Mul result is
// rounded and saturated to its own quantized type, so the intermediate of the
// chain is part of the semantics; a reassociation would create a new
// intermediate whose type is taken from one of its operands. These chains must
// be left unchanged. The same chains in f32 below are still reassociated.

// mul(mul(x, c1), c2) is not rewritten to mul(x, mul(c1, c2)).
func.func @mul_const_associative1_quantized(%x_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %c2_s = onnx.Constant dense<1.250000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %c2_q = onnx.Constant dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>
  %c2 = "onnx.DequantizeLinear"(%c2_q, %c2_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Mul"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%t_dq, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative1_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK-DAG:     [[C2:%.+]] = onnx.Constant {value = dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Mul"([[QX]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Mul"([[T]], [[C2]]) : (tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>, tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// mul(mul(c1, x), c2): the constant is still moved to the right, which
// keeps every result type, but the chain is not reassociated.
func.func @mul_const_associative1_lhs_const_quantized(%x_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %c2_s = onnx.Constant dense<1.250000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %c2_q = onnx.Constant dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>
  %c2 = "onnx.DequantizeLinear"(%c2_q, %c2_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Mul"(%c1, %x) : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%t_dq, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative1_lhs_const_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK-DAG:     [[C2:%.+]] = onnx.Constant {value = dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Mul"([[QX]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Mul"([[T]], [[C2]]) : (tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>, tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// mul(mul(x, c), y) is not rewritten to mul(mul(x, y), c).
func.func @mul_const_associative2_quantized(%x_q: tensor<4x8xui8>, %y_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %y_s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %y = "onnx.DequantizeLinear"(%y_q, %y_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Mul"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%t_dq, %y) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative2_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>, [[Y:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[QY:%.+]] = quant.scast [[Y]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Mul"([[QX]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Mul"([[T]], [[QY]]) : (tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>, tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// mul(x, mul(y, c)) is not rewritten to mul(mul(x, y), c).
func.func @mul_const_associative3_quantized(%x_q: tensor<4x8xui8>, %y_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %y_s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %y = "onnx.DequantizeLinear"(%y_q, %y_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Mul"(%y, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%x, %t_dq) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative3_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>, [[Y:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[QY:%.+]] = quant.scast [[Y]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Mul"([[QY]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Mul"([[QX]], [[T]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// mul(mul(x, c1), mul(y, c2)) is not rewritten to mul(mul(x, y), mul(c1, c2)).
func.func @mul_const_associative4_quantized(%x_q: tensor<4x8xui8>, %y_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %y_s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %c2_s = onnx.Constant dense<1.250000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %u_s = onnx.Constant dense<3.125000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %y = "onnx.DequantizeLinear"(%y_q, %y_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %c2_q = onnx.Constant dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>
  %c2 = "onnx.DequantizeLinear"(%c2_q, %c2_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Mul"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %u = "onnx.Mul"(%y, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %u_q = "onnx.QuantizeLinear"(%u, %u_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %u_dq = "onnx.DequantizeLinear"(%u_q, %u_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%t_dq, %u_dq) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative4_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>, [[Y:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[QY:%.+]] = quant.scast [[Y]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK-DAG:     [[C2:%.+]] = onnx.Constant {value = dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Mul"([[QX]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[U:%.+]] = "onnx.Mul"([[QY]], [[C2]]) : (tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 3.125000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Mul"([[T]], [[U]]) : (tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>, tensor<4x8x!quant.uniform<u8:f32, 3.125000e-02>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// add(add(x, c1), c2) is not rewritten to add(x, add(c1, c2)).
func.func @add_const_associative1_quantized(%x_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %c2_s = onnx.Constant dense<1.250000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %c2_q = onnx.Constant dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>
  %c2 = "onnx.DequantizeLinear"(%c2_q, %c2_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Add"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%t_dq, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative1_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK-DAG:     [[C2:%.+]] = onnx.Constant {value = dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Add"([[QX]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Add"([[T]], [[C2]]) : (tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>, tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// add(add(x, c), y) is not rewritten to add(add(x, y), c).
func.func @add_const_associative2_quantized(%x_q: tensor<4x8xui8>, %y_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %y_s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %y = "onnx.DequantizeLinear"(%y_q, %y_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Add"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%t_dq, %y) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative2_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>, [[Y:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[QY:%.+]] = quant.scast [[Y]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Add"([[QX]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Add"([[T]], [[QY]]) : (tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>, tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// add(x, add(y, c)) is not rewritten to add(add(x, y), c).
func.func @add_const_associative3_quantized(%x_q: tensor<4x8xui8>, %y_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %y_s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %y = "onnx.DequantizeLinear"(%y_q, %y_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Add"(%y, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%x, %t_dq) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative3_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>, [[Y:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[QY:%.+]] = quant.scast [[Y]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Add"([[QY]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Add"([[QX]], [[T]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// add(add(x, c1), add(y, c2)) is not rewritten to add(add(x, y), add(c1, c2)).
func.func @add_const_associative4_quantized(%x_q: tensor<4x8xui8>, %y_q: tensor<4x8xui8>) -> tensor<4x8xf32> {
  %zp = onnx.Constant dense<0> : tensor<ui8>
  %x_s = onnx.Constant dense<7.812500e-03> : tensor<f32>
  %y_s = onnx.Constant dense<5.000000e-01> : tensor<f32>
  %c1_s = onnx.Constant dense<2.500000e-01> : tensor<f32>
  %c2_s = onnx.Constant dense<1.250000e-01> : tensor<f32>
  %t_s = onnx.Constant dense<6.250000e-02> : tensor<f32>
  %u_s = onnx.Constant dense<3.125000e-02> : tensor<f32>
  %out_s = onnx.Constant dense<1.000000e+00> : tensor<f32>
  %x = "onnx.DequantizeLinear"(%x_q, %x_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %y = "onnx.DequantizeLinear"(%y_q, %y_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %c1_q = onnx.Constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>
  %c1 = "onnx.DequantizeLinear"(%c1_q, %c1_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %c2_q = onnx.Constant dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>
  %c2 = "onnx.DequantizeLinear"(%c2_q, %c2_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
  %t = "onnx.Add"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %t_q = "onnx.QuantizeLinear"(%t, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %t_dq = "onnx.DequantizeLinear"(%t_q, %t_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %u = "onnx.Add"(%y, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %u_q = "onnx.QuantizeLinear"(%u, %u_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %u_dq = "onnx.DequantizeLinear"(%u_q, %u_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%t_dq, %u_dq) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %r_q = "onnx.QuantizeLinear"(%r, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<4x8xf32>, tensor<f32>, tensor<ui8>) -> tensor<4x8xui8>
  %r_dq = "onnx.DequantizeLinear"(%r_q, %out_s, %zp) {axis = 0 : si64, block_size = 0 : si64} : (tensor<4x8xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x8xf32>
  return %r_dq : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative4_quantized
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xui8>, [[Y:%.+]]: tensor<4x8xui8>)
// CHECK-DAG:     [[QX:%.+]] = quant.scast [[X]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>
// CHECK-DAG:     [[QY:%.+]] = quant.scast [[Y]] : tensor<4x8xui8> to tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>
// CHECK-DAG:     [[C1:%.+]] = onnx.Constant {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>
// CHECK-DAG:     [[C2:%.+]] = onnx.Constant {value = dense<[8, 7, 6, 5, 4, 3, 2, 1]> : tensor<8xui8>} : tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>
// CHECK:         [[T:%.+]] = "onnx.Add"([[QX]], [[C1]]) : (tensor<4x8x!quant.uniform<u8:f32, 7.812500e-03>>, tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>
// CHECK:         [[U:%.+]] = "onnx.Add"([[QY]], [[C2]]) : (tensor<4x8x!quant.uniform<u8:f32, 5.000000e-01>>, tensor<8x!quant.uniform<u8:f32, 1.250000e-01>>) -> tensor<4x8x!quant.uniform<u8:f32, 3.125000e-02>>
// CHECK:         [[R:%.+]] = "onnx.Add"([[T]], [[U]]) : (tensor<4x8x!quant.uniform<u8:f32, 6.250000e-02>>, tensor<4x8x!quant.uniform<u8:f32, 3.125000e-02>>) -> tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>>
// CHECK:         quant.scast [[R]] : tensor<4x8x!quant.uniform<u8:f32, 1.000000e+00>> to tensor<4x8xui8>


// The same chains in f32 are still reassociated.
func.func @mul_const_associative1_float(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %c2 = onnx.Constant dense<[8.000000e+00, 7.000000e+00, 6.000000e+00, 5.000000e+00, 4.000000e+00, 3.000000e+00, 2.000000e+00, 1.000000e+00]> : tensor<8xf32>
  %t = "onnx.Mul"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%t, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative1_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant dense<[8.000000e+00, 1.400000e+01, 1.800000e+01, 2.000000e+01, 2.000000e+01, 1.800000e+01, 1.400000e+01, 8.000000e+00]>
// CHECK:         [[R:%.+]] = "onnx.Mul"([[X]], [[C]])
// CHECK:         return [[R]]


func.func @mul_const_associative2_float(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %t = "onnx.Mul"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%t, %y) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative2_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>, [[Y:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant
// CHECK:         [[T:%.+]] = "onnx.Mul"([[X]], [[Y]])
// CHECK:         [[R:%.+]] = "onnx.Mul"([[T]], [[C]])
// CHECK:         return [[R]]


func.func @mul_const_associative3_float(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %t = "onnx.Mul"(%y, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%x, %t) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative3_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>, [[Y:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant
// CHECK:         [[T:%.+]] = "onnx.Mul"([[X]], [[Y]])
// CHECK:         [[R:%.+]] = "onnx.Mul"([[T]], [[C]])
// CHECK:         return [[R]]


func.func @mul_const_associative4_float(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %c2 = onnx.Constant dense<[8.000000e+00, 7.000000e+00, 6.000000e+00, 5.000000e+00, 4.000000e+00, 3.000000e+00, 2.000000e+00, 1.000000e+00]> : tensor<8xf32>
  %t = "onnx.Mul"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %u = "onnx.Mul"(%y, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Mul"(%t, %u) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @mul_const_associative4_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>, [[Y:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant dense<[8.000000e+00, 1.400000e+01, 1.800000e+01, 2.000000e+01, 2.000000e+01, 1.800000e+01, 1.400000e+01, 8.000000e+00]>
// CHECK:         [[T:%.+]] = "onnx.Mul"([[X]], [[Y]])
// CHECK:         [[R:%.+]] = "onnx.Mul"([[T]], [[C]])
// CHECK:         return [[R]]


func.func @add_const_associative1_float(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %c2 = onnx.Constant dense<[8.000000e+00, 7.000000e+00, 6.000000e+00, 5.000000e+00, 4.000000e+00, 3.000000e+00, 2.000000e+00, 1.000000e+00]> : tensor<8xf32>
  %t = "onnx.Add"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%t, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative1_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant dense<9.000000e+00>
// CHECK:         [[R:%.+]] = "onnx.Add"([[X]], [[C]])
// CHECK:         return [[R]]


func.func @add_const_associative2_float(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %t = "onnx.Add"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%t, %y) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative2_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>, [[Y:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant
// CHECK:         [[T:%.+]] = "onnx.Add"([[X]], [[Y]])
// CHECK:         [[R:%.+]] = "onnx.Add"([[T]], [[C]])
// CHECK:         return [[R]]


func.func @add_const_associative3_float(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %t = "onnx.Add"(%y, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%x, %t) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative3_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>, [[Y:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant
// CHECK:         [[T:%.+]] = "onnx.Add"([[X]], [[Y]])
// CHECK:         [[R:%.+]] = "onnx.Add"([[T]], [[C]])
// CHECK:         return [[R]]


func.func @add_const_associative4_float(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
  %c2 = onnx.Constant dense<[8.000000e+00, 7.000000e+00, 6.000000e+00, 5.000000e+00, 4.000000e+00, 3.000000e+00, 2.000000e+00, 1.000000e+00]> : tensor<8xf32>
  %t = "onnx.Add"(%x, %c1) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %u = "onnx.Add"(%y, %c2) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  %r = "onnx.Add"(%t, %u) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: @add_const_associative4_float
// CHECK-SAME:    ([[X:%.+]]: tensor<4x8xf32>, [[Y:%.+]]: tensor<4x8xf32>)
// CHECK:         [[C:%.+]] = onnx.Constant dense<9.000000e+00>
// CHECK:         [[T:%.+]] = "onnx.Add"([[X]], [[Y]])
// CHECK:         [[R:%.+]] = "onnx.Add"([[T]], [[C]])
// CHECK:         return [[R]]
