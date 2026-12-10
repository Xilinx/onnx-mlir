// RUN: onnx-mlir-opt --shape-inference %s -split-input-file -verify-diagnostics

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXConvOp.
//===----------------------------------------------------------------------===//

// -----

// Error found in the valid tests, so fails before reaching shape inference.
func.func @unsupport_conv_bad_kernel_shape_attr(%arg0 : tensor<1x2x32x32xf32>, %arg1 : tensor<5x2x7x7xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{Bad kernel_shape value: must be strictly positive}}
  %0 = "onnx.Conv"(%arg0, %arg1, %cst) {auto_pad = "NOTSET", group = 1 : si64, kernel_shape = [-1, 7]} : (tensor<1x2x32x32xf32>, tensor<5x2x7x7xf32>, none) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

// Error found in the valid tests, so fails before reaching shape inference.
func.func @unsupport_conv_bad_kernel_shape(%arg0 : tensor<1x2x32x32xf32>, %arg1 : tensor<5x2x0x7xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{Bad spatial filter size: cannot be zero}}
  %0 = "onnx.Conv"(%arg0, %arg1, %cst) {auto_pad = "NOTSET", group = 1 : si64} : (tensor<1x2x32x32xf32>, tensor<5x2x0x7xf32>, none) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXMaxPoolOp.
//===----------------------------------------------------------------------===//

func.func @unsupport_maxpool_column_storage(%arg0 : tensor<5x5x32x32xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{Column major storage order not implemented yet}}
  %0 = "onnx.MaxPoolSingleOut"(%arg0) {auto_pad = "VALID", ceil_mode = 0 : si64, kernel_shape = [3, 3], storage_order = 1 : si64} : (tensor<5x5x32x32xf32>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXPowOp.
//===----------------------------------------------------------------------===//

func.func @test_reshape_2D_shape(%arg0 : tensor<5x5x1x32xf32>, %arg1 : tensor<1x2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{Shape tensor must have rank one}}
  %0 = "onnx.Reshape"(%arg0, %arg1) : (tensor<5x5x1x32xf32>, tensor<1x2xi64>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
}

// -----

//===----------------------------------------------------------------------===//
/// Errors with RNNOps. Take ONNXLSTMOp as an example.
//===----------------------------------------------------------------------===//

func.func @test_lstm_not_3D_input(%arg0: tensor<4x3xf32>, %arg1: tensor<1x12x2xf32>, %arg2: tensor<1x12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{The first input tensor must have rank 3}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64} : (tensor<4x3xf32>, tensor<1x12x2xf32>, tensor<1x12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

func.func @test_lstm_not_3D_weight(%arg0: tensor<4x3x2xf32>, %arg1: tensor<12x2xf32>, %arg2: tensor<1x12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{The second input tensor must have rank 3}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64} : (tensor<4x3x2xf32>, tensor<12x2xf32>, tensor<1x12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

func.func @test_lstm_not_3D_recurrent(%arg0: tensor<4x3x2xf32>, %arg1: tensor<1x12x2xf32>, %arg2: tensor<12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{The third input tensor must have rank 3}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64} : (tensor<4x3x2xf32>, tensor<1x12x2xf32>, tensor<12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

func.func @test_lstm_wrong_direction(%arg0: tensor<4x3x2xf32>, %arg1: tensor<1x12x2xf32>, %arg2: tensor<1x12x3xf32>) -> tensor<*xf32> {
  %cst = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{direction attribute must be one of the strings: forward, reverse, and bidirectional}}
  %Y, %Y_h, %Y_c = "onnx.LSTM"(%arg0, %arg1, %arg2, %cst, %cst, %cst, %cst, %cst) {hidden_size = 3 : si64, direction="forwadr"} : (tensor<4x3x2xf32>, tensor<1x12x2xf32>, tensor<1x12x3xf32>, none, none, none, none, none) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
  onnx.Return %Y_h : tensor<*xf32>
}

// -----

//===----------------------------------------------------------------------===//
/// Unsupported configurations for ONNXCategoryMapperOp.
//===----------------------------------------------------------------------===//

func.func @test_category_mapper_diff_size_attrs (%arg0: tensor<20x1xi64>) -> tensor<*x!onnx.String> {
  // expected-error @+1 {{cats_int64 and cats_strings should have the same size}}      
  %0 = "onnx.CategoryMapper"(%arg0) {cats_int64s = [1, 2], cats_strings = ["dog"]} : (tensor<20x1xi64>) -> tensor<*x!onnx.String>
  "onnx.Return"(%0) : (tensor<*x!onnx.String>) -> ()
}

// -----

func.func @test_category_mapper_diff_size_attrs (%arg0: tensor<20x1xi32>) -> tensor<*x!onnx.String> {
  // expected-error @+1 {{'onnx.CategoryMapper' op operand #0 must be tensor of string type values or tensor of 64-bit signless integer values, but got 'tensor<20x1xi32>'}}      
  %0 = "onnx.CategoryMapper"(%arg0) {cats_int64s = [1], cats_strings = ["cat"]} : (tensor<20x1xi32>) -> tensor<*x!onnx.String>
  "onnx.Return"(%0) : (tensor<*x!onnx.String>) -> ()
}

// -----

func.func @bitcast_bad_width(%arg0: tensor<*xf32>) -> tensor<*xi16> {
  // expected-error @+1 {{input and target must have the same bit-width}}
  %0 = "onnx.BitCast"(%arg0) {to = 5 : si64} : (tensor<*xf32>) -> tensor<*xi16>
  onnx.Return %0 : tensor<*xi16>
}

// -----

func.func @bitcast_invalid_target(%arg0: tensor<*xi32>) -> tensor<*xi32> {
  // expected-error @+1 {{'to' must name a supported non-string ONNX tensor element type}}
  %0 = "onnx.BitCast"(%arg0) {to = 8 : si64} : (tensor<*xi32>) -> tensor<*xi32>
  onnx.Return %0 : tensor<*xi32>
}

// -----

func.func @cumprod_bad_axis_rank(%arg0: tensor<*xf32>, %arg1: tensor<1xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{axis must be a scalar tensor}}
  %0 = "onnx.CumProd"(%arg0, %arg1) : (tensor<*xf32>, tensor<1xi64>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @cumprod_bad_axis(%arg0: tensor<2x3xf32>) -> tensor<*xf32> {
  %axis = onnx.Constant dense<-3> : tensor<i32>
  // expected-error @+1 {{axis is out of range for the input rank}}
  %0 = "onnx.CumProd"(%arg0, %axis) : (tensor<2x3xf32>, tensor<i32>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @causal_conv_bad_state_length(%arg0: tensor<2x3x5xf32>, %arg1: tensor<3x1x4xf32>, %arg2: tensor<2x3x2xf32>) -> (tensor<*xf32>, tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{past_state length must be kernel size minus one}}
  %0:2 = "onnx.CausalConvWithState"(%arg0, %arg1, %none, %arg2) : (tensor<2x3x5xf32>, tensor<3x1x4xf32>, none, tensor<2x3x2xf32>) -> (tensor<*xf32>, tensor<*xf32>)
  onnx.Return %0#0, %0#1 : tensor<*xf32>, tensor<*xf32>
}

// -----

func.func @linear_attention_missing_beta(%arg0: tensor<*xf32>, %arg1: tensor<*xf32>) -> (tensor<*xf32>, tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{update_rule 'gated_delta' requires beta}}
  %0:2 = "onnx.LinearAttention"(%arg0, %arg0, %arg0, %none, %arg1, %none) {kv_num_heads = 1 : si64, q_num_heads = 2 : si64} : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, none, tensor<*xf32>, none) -> (tensor<*xf32>, tensor<*xf32>)
  onnx.Return %0#0, %0#1 : tensor<*xf32>, tensor<*xf32>
}

// -----

func.func @linear_attention_bad_key_packing(%arg0: tensor<2x3x16xf32>, %arg1: tensor<2x3x10xf32>, %arg2: tensor<2x3x12xf32>) -> (tensor<*xf32>, tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{packed key per-head size is incompatible with other tensors}}
  %0:2 = "onnx.LinearAttention"(%arg0, %arg1, %arg2, %none, %none, %none) {kv_num_heads = 2 : si64, q_num_heads = 4 : si64, update_rule = "linear"} : (tensor<2x3x16xf32>, tensor<2x3x10xf32>, tensor<2x3x12xf32>, none, none, none) -> (tensor<*xf32>, tensor<*xf32>)
  onnx.Return %0#0, %0#1 : tensor<*xf32>, tensor<*xf32>
}

// -----

func.func @swiglu_no_broadcast(%arg0: tensor<2x3xf32>, %arg1: tensor<1x3xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{requires the same shape for all operands and results}}
  %0 = "onnx.SwiGLU"(%arg0, %arg1) : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @tensor_scatter_batch_axis(%arg0: tensor<2x4x5xf32>, %arg1: tensor<2x4x5xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{axis must select a non-batch dimension}}
  %0 = "onnx.TensorScatter"(%arg0, %arg1, %none) {axis = -3 : si64} : (tensor<2x4x5xf32>, tensor<2x4x5xf32>, none) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @tensor_scatter_linear_bounds(%arg0: tensor<2x4x5xf32>, %arg1: tensor<2x4x2xf32>) -> tensor<*xf32> {
  %indices = onnx.Constant dense<[0, 4]> : tensor<2xi64>
  // expected-error @+1 {{write index and update length exceed linear cache bounds}}
  %0 = "onnx.TensorScatter"(%arg0, %arg1, %indices) {axis = 2 : si64} : (tensor<2x4x5xf32>, tensor<2x4x2xf32>, tensor<2xi64>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @bitcast_rejects_float6(%arg0: tensor<*xi32>) {
  // expected-error @+1 {{'to' must name a supported non-string ONNX tensor element type}}
  %0 = "onnx.BitCast"(%arg0) {to = 27 : si64} : (tensor<*xi32>) -> tensor<*xi32>
  return
}

// -----

func.func @tensor_scatter_checks_present_cache(%cache: tensor<?x8xf32>, %update: tensor<2x1xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{cache and update must match outside axis}}
  %0 = "onnx.TensorScatter"(%cache, %update, %none) {axis = 1 : si64} : (tensor<?x8xf32>, tensor<2x1xf32>, none) -> tensor<3x8xf32>
  return
}

// -----

func.func @causal_conv_checks_shared_result_batch(%input: tensor<?x4x5xf32>, %weight: tensor<4x1x3xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{present_state dimension 0 is incompatible with other tensors}}
  %0:2 = "onnx.CausalConvWithState"(%input, %weight, %none, %none) : (tensor<?x4x5xf32>, tensor<4x1x3xf32>, none, none) -> (tensor<2x4x5xf32>, tensor<3x4x2xf32>)
  return
}

// -----

func.func @cumprod_invalid_reverse(%input: tensor<2x3xf32>, %axis: tensor<i32>) {
  // expected-error @+1 {{exclusive and reverse must be 0 or 1}}
  %0 = "onnx.CumProd"(%input, %axis) {reverse = 2 : si64} : (tensor<2x3xf32>, tensor<i32>) -> tensor<*xf32>
  return
}

// -----

func.func @causal_conv_rejects_empty_kernel(%input: tensor<2x3x5xf32>, %weight: tensor<3x1x0xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{kernel size must be positive}}
  %0:2 = "onnx.CausalConvWithState"(%input, %weight, %none, %none) : (tensor<2x3x5xf32>, tensor<3x1x0xf32>, none, none) -> (tensor<*xf32>, tensor<*xf32>)
  return
}

// -----

func.func @linear_attention_rejects_incompatible_head_counts(%input: tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{q_num_heads must be a positive multiple of positive kv_num_heads}}
  %0:2 = "onnx.LinearAttention"(%input, %input, %input, %none, %none, %none) {kv_num_heads = 2 : si64, q_num_heads = 3 : si64, update_rule = "linear"} : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, none, none, none) -> (tensor<*xf32>, tensor<*xf32>)
  return
}

// -----

func.func @linear_attention_rejects_invalid_decay_width(%q: tensor<2x3x16xf32>, %k: tensor<2x3x8xf32>, %v: tensor<2x3x12xf32>, %decay: tensor<2x3x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{decay last dimension must be kv_num_heads or kv_num_heads times the key head size}}
  %0:2 = "onnx.LinearAttention"(%q, %k, %v, %none, %decay, %none) {kv_num_heads = 2 : si64, q_num_heads = 4 : si64, update_rule = "gated"} : (tensor<2x3x16xf32>, tensor<2x3x8xf32>, tensor<2x3x12xf32>, none, tensor<2x3x6xf32>, none) -> (tensor<*xf32>, tensor<*xf32>)
  return
}

// -----

func.func @tensor_scatter_rejects_oversized_circular_update(%cache: tensor<2x5xf32>, %update: tensor<2x6xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error @+1 {{update length must not exceed cache capacity}}
  %0 = "onnx.TensorScatter"(%cache, %update, %none) {axis = 1 : si64, mode = "circular"} : (tensor<2x5xf32>, tensor<2x6xf32>, none) -> tensor<*xf32>
  return
}

// -----

func.func @tensor_scatter_rejects_wrong_indices_batch(%cache: tensor<2x5xf32>, %update: tensor<2x1xf32>, %indices: tensor<3xi64>) {
  // expected-error @+1 {{write_indices length must match the batch size}}
  %0 = "onnx.TensorScatter"(%cache, %update, %indices) {axis = 1 : si64} : (tensor<2x5xf32>, tensor<2x1xf32>, tensor<3xi64>) -> tensor<*xf32>
  return
}
