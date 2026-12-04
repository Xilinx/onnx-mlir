// RUN: onnx-mlir-opt --split-input-file --verify-diagnostics %s -o /dev/null

func.func @reduce_log_sum_integer(
    %input: tensor<2xi32>,
    %axes: tensor<1xi64>) -> tensor<1xi32> {
  // expected-error @+1 {{operand #0 must be}}
  %result = "onnx.ReduceLogSum"(%input, %axes) {
    keepdims = 1 : si64
  } : (tensor<2xi32>, tensor<1xi64>) -> tensor<1xi32>
  return %result : tensor<1xi32>
}

// -----

func.func @reduce_log_sum_exp_integer(
    %input: tensor<2xui64>,
    %axes: tensor<1xi64>) -> tensor<1xui64> {
  // expected-error @+1 {{operand #0 must be}}
  %result = "onnx.ReduceLogSumExp"(%input, %axes) {
    keepdims = 1 : si64
  } : (tensor<2xui64>, tensor<1xi64>) -> tensor<1xui64>
  return %result : tensor<1xui64>
}
