// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt --decompose-onnx=enable-linearattention-decompose --shape-inference %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="enable-linearattention-decompose enable-scan-to-loop max-loop-unroll-count=2" %s | FileCheck %s --check-prefix=FOLD --implicit-check-not='"onnx.Loop"' --implicit-check-not='"onnx.Scan"'

func.func @gated_delta_attention(%q: tensor<1x2x12xf16>, %k: tensor<1x2x6xf16>, %v: tensor<1x2x10xf16>, %state: tensor<1x2x3x5xf32>, %decay: tensor<1x2x6xf16>, %beta: tensor<1x2x1xf16>) -> (tensor<1x2x20xf16>, tensor<1x2x3x5xf32>) {
  %y:2 = "onnx.LinearAttention"(%q, %k, %v, %state, %decay, %beta) {kv_num_heads = 2 : si64, q_num_heads = 4 : si64} : (tensor<1x2x12xf16>, tensor<1x2x6xf16>, tensor<1x2x10xf16>, tensor<1x2x3x5xf32>, tensor<1x2x6xf16>, tensor<1x2x1xf16>) -> (tensor<1x2x20xf16>, tensor<1x2x3x5xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x2x20xf16>, tensor<1x2x3x5xf32>
}

// OFF-LABEL:   func.func @gated_delta_attention
// OFF:         "onnx.LinearAttention"
// CHECK-LABEL: func.func @gated_delta_attention
// CHECK:       %[[SCAN:.*]]:2 = "onnx.Scan"
// CHECK:       ^bb0(%[[STATE:[^:]+]]: tensor<1x2x3x5xf32>, %[[Q:[^:]+]]: tensor<1x4x3xf16>, %[[K:[^:]+]]: tensor<1x2x3xf16>, %[[V:[^:]+]]: tensor<1x2x5xf16>, %[[DECAY:[^:]+]]: tensor<1x2x3xf16>, %[[BETA:[^:]+]]: tensor<1x1x1xf16>):
// CHECK:         %[[Q32:.*]] = "onnx.Cast"(%[[Q]])
// CHECK:         %[[K32:.*]] = "onnx.Cast"(%[[K]])
// CHECK:         %[[V32:.*]] = "onnx.Cast"(%[[V]])
// CHECK:         %[[DECAY32:.*]] = "onnx.Cast"(%[[DECAY]])
// CHECK:         %[[BETA32:.*]] = "onnx.Cast"(%[[BETA]])
// CHECK:         %[[FACTOR:.*]] = "onnx.Exp"(%[[DECAY32]])
// CHECK:         %[[FACTOR_COL:.*]] = "onnx.Unsqueeze"(%[[FACTOR]],
// CHECK:         %[[DECAYED:.*]] = "onnx.Mul"(%[[STATE]], %[[FACTOR_COL]])
// CHECK:         %[[KEY_COL:.*]] = "onnx.Unsqueeze"(%[[K32]],
// CHECK:         %[[STATE_T:.*]] = "onnx.Transpose"(%[[DECAYED]]) {perm = [0, 1, 3, 2]}
// CHECK:         %[[RETRIEVED_COL:.*]] = "onnx.MatMul"(%[[STATE_T]], %[[KEY_COL]])
// CHECK:         %[[RETRIEVED:.*]] = "onnx.Squeeze"(%[[RETRIEVED_COL]],
// CHECK:         %[[RESIDUAL:.*]] = "onnx.Sub"(%[[V32]], %[[RETRIEVED]])
// CHECK:         %[[CORRECTED:.*]] = "onnx.Mul"(%[[BETA32]], %[[RESIDUAL]])
// CHECK:         %[[WRITE_ROW:.*]] = "onnx.Unsqueeze"(%[[CORRECTED]],
// CHECK:         %[[OUTER:.*]] = "onnx.MatMul"(%[[KEY_COL]], %[[WRITE_ROW]])
// CHECK:         %[[NEXT:.*]] = "onnx.Add"(%[[DECAYED]], %[[OUTER]])
// CHECK:         %[[NEXT_GROUP:.*]] = "onnx.Unsqueeze"(%[[NEXT]],
// CHECK:         %[[EXPANDED:.*]] = "onnx.Expand"(%[[NEXT_GROUP]],
// CHECK:         %[[STATE_FOR_READ:.*]] = "onnx.Reshape"(%[[EXPANDED]],
// CHECK:         %[[QUERY_ROW:.*]] = "onnx.Unsqueeze"(%[[Q32]],
// CHECK:         %[[READ:.*]] = "onnx.MatMul"(%[[QUERY_ROW]], %[[STATE_FOR_READ]])
// CHECK:         %[[READ_VECTOR:.*]] = "onnx.Squeeze"(%[[READ]],
// CHECK:         %[[SCALED:.*]] = "onnx.Mul"(%{{[^,]+}}, %[[READ_VECTOR]])
// CHECK:         %[[TOKEN:.*]] = "onnx.Cast"(%[[SCALED]])
// CHECK-SAME:    to = f16
// CHECK:         onnx.Yield %[[NEXT]], %[[TOKEN]]
// CHECK:       %[[TIME_LAST:.*]] = "onnx.Transpose"(%[[SCAN]]#1) {perm = [1, 0, 2, 3]}
// CHECK:       %[[OUTPUT:.*]] = "onnx.Reshape"(%[[TIME_LAST]],
// CHECK:       %[[PRESENT:.*]] = "onnx.Cast"(%[[SCAN]]#0)
// CHECK:       onnx.Return %[[OUTPUT]], %[[PRESENT]] : tensor<1x2x20xf16>, tensor<1x2x3x5xf32>

// FOLD-LABEL:  func.func @gated_delta_attention(
// FOLD-DAG:    %[[SCALE:.*]] = onnx.Constant dense<0.577350259> : tensor<f32>
// FOLD-DAG:    %[[OUTPUT_SHAPE:.*]] = onnx.Constant dense<[1, 2, 20]> : tensor<3xi64>
// FOLD:        %[[BETA0:[^ ]+]] = "onnx.Cast"{{.*}} -> tensor<1x1x1xf32>
// FOLD:        %[[FACTOR0:[^ ]+]] = "onnx.Exp"
// FOLD:        %[[FACTOR_COL0:[^ ]+]] = "onnx.Reshape"(%[[FACTOR0]],
// FOLD:        %[[DECAYED0:[^ ]+]] = "onnx.Mul"(%arg3, %[[FACTOR_COL0]])
// FOLD:        %[[KEY_COL0:[^ ]+]] = "onnx.Reshape"
// FOLD:        %[[STATE_T0:[^ ]+]] = "onnx.Transpose"(%[[DECAYED0]])
// FOLD:        %[[RETRIEVED_COL0:[^ ]+]] = "onnx.MatMul"(%[[STATE_T0]], %[[KEY_COL0]])
// FOLD:        %[[RETRIEVED0:[^ ]+]] = "onnx.Reshape"(%[[RETRIEVED_COL0]],
// FOLD:        %[[RESIDUAL0:[^ ]+]] = "onnx.Sub"(%{{[^,]+}}, %[[RETRIEVED0]])
// FOLD:        %[[CORRECTED0:[^ ]+]] = "onnx.Mul"(%[[BETA0]], %[[RESIDUAL0]])
// FOLD:        %[[WRITE_ROW0:[^ ]+]] = "onnx.Reshape"(%[[CORRECTED0]],
// FOLD:        %[[OUTER0:[^ ]+]] = "onnx.MatMul"(%[[KEY_COL0]], %[[WRITE_ROW0]])
// FOLD:        %[[STATE0:[^ ]+]] = "onnx.Add"(%[[DECAYED0]], %[[OUTER0]])
// FOLD:        %[[STATE_GROUP0:[^ ]+]] = "onnx.Reshape"(%[[STATE0]],
// FOLD:        %[[STATE_EXPANDED0:[^ ]+]] = "onnx.Expand"(%[[STATE_GROUP0]],
// FOLD:        %[[STATE_FOR_READ0:[^ ]+]] = "onnx.Reshape"(%[[STATE_EXPANDED0]],
// FOLD:        %[[QUERY_ROW0:[^ ]+]] = "onnx.Reshape"
// FOLD:        %[[READ0:[^ ]+]] = "onnx.MatMul"(%[[QUERY_ROW0]], %[[STATE_FOR_READ0]])
// FOLD:        %[[SCALED0:[^ ]+]] = "onnx.Mul"(%[[READ0]], %[[SCALE]])
// FOLD:        %[[VECTOR0:[^ ]+]] = "onnx.Reshape"(%[[SCALED0]],
// FOLD:        %[[TOKEN0:[^ ]+]] = "onnx.Cast"(%[[VECTOR0]])
// FOLD:        %[[BETA1:[^ ]+]] = "onnx.Cast"{{.*}} -> tensor<1x1x1xf32>
// FOLD:        %[[FACTOR1:[^ ]+]] = "onnx.Exp"
// FOLD:        %[[FACTOR_COL1:[^ ]+]] = "onnx.Reshape"(%[[FACTOR1]],
// FOLD:        %[[DECAYED1:[^ ]+]] = "onnx.Mul"(%[[STATE0]], %[[FACTOR_COL1]])
// FOLD:        %[[KEY_COL1:[^ ]+]] = "onnx.Reshape"
// FOLD:        %[[STATE_T1:[^ ]+]] = "onnx.Transpose"(%[[DECAYED1]])
// FOLD:        %[[RETRIEVED_COL1:[^ ]+]] = "onnx.MatMul"(%[[STATE_T1]], %[[KEY_COL1]])
// FOLD:        %[[RETRIEVED1:[^ ]+]] = "onnx.Reshape"(%[[RETRIEVED_COL1]],
// FOLD:        %[[RESIDUAL1:[^ ]+]] = "onnx.Sub"(%{{[^,]+}}, %[[RETRIEVED1]])
// FOLD:        %[[CORRECTED1:[^ ]+]] = "onnx.Mul"(%[[BETA1]], %[[RESIDUAL1]])
// FOLD:        %[[WRITE_ROW1:[^ ]+]] = "onnx.Reshape"(%[[CORRECTED1]],
// FOLD:        %[[OUTER1:[^ ]+]] = "onnx.MatMul"(%[[KEY_COL1]], %[[WRITE_ROW1]])
// FOLD:        %[[STATE1:[^ ]+]] = "onnx.Add"(%[[DECAYED1]], %[[OUTER1]])
// FOLD:        %[[STATE_GROUP1:[^ ]+]] = "onnx.Reshape"(%[[STATE1]],
// FOLD:        %[[STATE_EXPANDED1:[^ ]+]] = "onnx.Expand"(%[[STATE_GROUP1]],
// FOLD:        %[[STATE_FOR_READ1:[^ ]+]] = "onnx.Reshape"(%[[STATE_EXPANDED1]],
// FOLD:        %[[QUERY_ROW1:[^ ]+]] = "onnx.Reshape"
// FOLD:        %[[READ1:[^ ]+]] = "onnx.MatMul"(%[[QUERY_ROW1]], %[[STATE_FOR_READ1]])
// FOLD:        %[[SCALED1:[^ ]+]] = "onnx.Mul"(%[[READ1]], %[[SCALE]])
// FOLD:        %[[VECTOR1:[^ ]+]] = "onnx.Reshape"(%[[SCALED1]],
// FOLD:        %[[TOKEN1:[^ ]+]] = "onnx.Cast"(%[[VECTOR1]])
// FOLD-DAG:    %[[STEP0:[^ ]+]] = "onnx.Reshape"(%[[TOKEN0]],
// FOLD-DAG:    %[[STEP1:[^ ]+]] = "onnx.Reshape"(%[[TOKEN1]],
// FOLD:        %[[TOKENS:.*]] = "onnx.Concat"(%[[STEP0]], %[[STEP1]]) {axis = 0 : si64}
// FOLD-SAME:   -> tensor<2x1x4x5xf16>
// FOLD:        %[[BATCH_MAJOR:.*]] = "onnx.Transpose"(%[[TOKENS]]) {perm = [1, 0, 2, 3]}
// FOLD:        %[[OUTPUT:.*]] = "onnx.Reshape"(%[[BATCH_MAJOR]], %[[OUTPUT_SHAPE]])
// FOLD:        onnx.Return %[[OUTPUT]], %[[STATE1]] : tensor<1x2x20xf16>, tensor<1x2x3x5xf32>

func.func @linear_attention_without_state(%q: tensor<1x1x4xf32>, %k: tensor<1x1x4xf32>, %v: tensor<1x1x3xf32>) -> (tensor<1x1x3xf32>, tensor<1x1x4x3xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y:2 = "onnx.LinearAttention"(%q, %k, %v, %none, %none, %none) {kv_num_heads = 1 : si64, q_num_heads = 1 : si64, update_rule = "linear", scale = 0.25 : f32} : (tensor<1x1x4xf32>, tensor<1x1x4xf32>, tensor<1x1x3xf32>, none, none, none) -> (tensor<1x1x3xf32>, tensor<1x1x4x3xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x1x3xf32>, tensor<1x1x4x3xf32>
}

// CHECK-LABEL: func.func @linear_attention_without_state
// CHECK-DAG:   %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// CHECK-DAG:   %[[SCALE:.*]] = onnx.Constant dense<2.500000e-01> : tensor<f32>
// CHECK:       %[[INITIAL:.*]] = "onnx.Expand"(%[[ZERO]],
// CHECK:       "onnx.Scan"(%[[INITIAL]],
// CHECK-NOT:   "onnx.Exp"
// CHECK:       %[[SCALED:.*]] = "onnx.Mul"(%{{[^,]+}}, %[[SCALE]])
// CHECK:       %[[TOKEN:.*]] = "onnx.Cast"(%[[SCALED]])
// CHECK:       onnx.Yield %{{[^,]+}}, %[[TOKEN]]
// CHECK:       onnx.Return

func.func @linear_attention_empty_sequence(%q: tensor<1x0x4xf16>, %k: tensor<1x0x4xf16>, %v: tensor<1x0x3xf16>, %state: tensor<1x1x4x3xf32>) -> (tensor<1x0x3xf16>, tensor<1x1x4x3xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y:2 = "onnx.LinearAttention"(%q, %k, %v, %state, %none, %none) {kv_num_heads = 1 : si64, q_num_heads = 1 : si64, update_rule = "linear"} : (tensor<1x0x4xf16>, tensor<1x0x4xf16>, tensor<1x0x3xf16>, tensor<1x1x4x3xf32>, none, none) -> (tensor<1x0x3xf16>, tensor<1x1x4x3xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x0x3xf16>, tensor<1x1x4x3xf32>
}

// CHECK-LABEL: func.func @linear_attention_empty_sequence
// CHECK:       %[[EMPTY:[^,]+]], %[[STATE:[^ ]+]] = "onnx.LinearAttention"
// CHECK-NEXT:  onnx.Return %[[EMPTY]], %[[STATE]]
// FOLD-LABEL:  func.func @linear_attention_empty_sequence
// FOLD:        "onnx.LinearAttention"

func.func @gated_delta_attention_values() -> (tensor<1x2x4xf32>, tensor<1x2x1x1xf32>) {
  %q = onnx.Constant dense<[[[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]]> : tensor<1x2x4xf32>
  %k = onnx.Constant dense<[[[1.0, 2.0], [2.0, 1.0]]]> : tensor<1x2x2xf32>
  %v = onnx.Constant dense<[[[5.0, 7.0], [3.0, 0.0]]]> : tensor<1x2x2xf32>
  %state = onnx.Constant dense<[[[[1.0]], [[2.0]]]]> : tensor<1x2x1x1xf32>
  %decay = onnx.Constant dense<0.0> : tensor<1x2x2xf32>
  %beta = onnx.Constant dense<0.5> : tensor<1x2x1xf32>
  %y:2 = "onnx.LinearAttention"(%q, %k, %v, %state, %decay, %beta) {kv_num_heads = 2 : si64, q_num_heads = 4 : si64} : (tensor<1x2x4xf32>, tensor<1x2x2xf32>, tensor<1x2x2xf32>, tensor<1x2x1x1xf32>, tensor<1x2x2xf32>, tensor<1x2x1xf32>) -> (tensor<1x2x4xf32>, tensor<1x2x1x1xf32>)
  onnx.Return %y#0, %y#1 : tensor<1x2x4xf32>, tensor<1x2x1x1xf32>
}

// FOLD-LABEL:  func.func @gated_delta_attention_values
// FOLD-DAG:    %[[OUTPUT:.*]] = onnx.Constant dense<{{.*}}3.000000e+00, 6.000000e+00, 1.500000e+01, 2.000000e+01{{.*}}0.000000e+00, 0.000000e+00, 7.500000e+00, 1.000000e+01{{.*}}> : tensor<1x2x4xf32>
// FOLD-DAG:    %[[STATE:.*]] = onnx.Constant dense<{{.*}}0.000000e+00{{.*}}2.500000e+00{{.*}}> : tensor<1x2x1x1xf32>
// FOLD:        onnx.Return %[[OUTPUT]], %[[STATE]]
