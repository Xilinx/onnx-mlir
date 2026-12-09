// RUN: onnx-mlir-opt --decompose-onnx=enable-selu-decompose=true %s -split-input-file | FileCheck %s --check-prefixes=CHECK,DECOMPOSE --implicit-check-not='"onnx.Selu"'
// RUN: onnx-mlir-opt --decompose-onnx=enable-selu-decompose=false %s -split-input-file | FileCheck %s --check-prefix=DISABLED --implicit-check-not='"onnx.Exp"'
// RUN: onnx-mlir-opt --decompose-onnx %s -split-input-file | FileCheck %s --check-prefix=DISABLED --implicit-check-not='"onnx.Exp"'
// RUN: onnx-mlir-opt --onnx-hybrid-transform="enable-selu-decompose=true" %s -split-input-file | FileCheck %s --check-prefixes=CHECK,HYBRID --implicit-check-not='"onnx.Selu"'
// RUN: onnx-mlir-opt --onnx-hybrid-transform="enable-selu-decompose=false" %s -split-input-file | FileCheck %s --check-prefix=DISABLED --implicit-check-not='"onnx.Exp"'

func.func @selu_default(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = "onnx.Selu"(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  onnx.Return %0 : tensor<2x3xf32>

// CHECK-LABEL: func.func @selu_default
// CHECK-SAME: %[[X:[^:]+]]: tensor<2x3xf32>
// CHECK-DAG: %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// DECOMPOSE-DAG: %[[ONE:.*]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG: %[[ALPHA:.*]] = onnx.Constant dense<1.673260e+00> : tensor<f32>
// CHECK-DAG: %[[GAMMA:.*]] = onnx.Constant dense<1.050700e+00> : tensor<f32>
// CHECK-DAG: %[[EXP:.*]] = "onnx.Exp"(%[[X]])
// DECOMPOSE-DAG: %[[SHIFTED:.*]] = "onnx.Sub"(%[[EXP]], %[[ONE]])
// DECOMPOSE-DAG: %[[NEGATIVE:.*]] = "onnx.Mul"(%[[SHIFTED]], %[[ALPHA]])
// HYBRID-DAG: %[[MINUS_ALPHA:.*]] = onnx.Constant dense<-1.673260e+00> : tensor<f32>
// HYBRID-DAG: %[[SCALED_EXP:.*]] = "onnx.Mul"(%[[EXP]], %[[ALPHA]])
// HYBRID-DAG: %[[NEGATIVE:.*]] = "onnx.Add"(%[[SCALED_EXP]], %[[MINUS_ALPHA]])
// CHECK-DAG: %[[POSITIVE:.*]] = "onnx.Greater"(%[[X]], %[[ZERO]])
// CHECK-DAG: %[[SELECTED:.*]] = "onnx.Where"(%[[POSITIVE]], %[[X]], %[[NEGATIVE]])
// CHECK-DAG: %[[RESULT:.*]] = "onnx.Mul"(%[[SELECTED]], %[[GAMMA]])
// CHECK: onnx.Return %[[RESULT]] : tensor<2x3xf32>
// DISABLED-LABEL: func.func @selu_default
// DISABLED: "onnx.Selu"
}

// -----

func.func @selu_custom(%arg0: tensor<?x3xf64>) -> tensor<?x3xf64> {
  %0 = "onnx.Selu"(%arg0) {alpha = 2.0 : f32, gamma = 0.5 : f32} : (tensor<?x3xf64>) -> tensor<?x3xf64>
  onnx.Return %0 : tensor<?x3xf64>

// CHECK-LABEL: func.func @selu_custom
// CHECK-SAME: %[[X:[^:]+]]: tensor<?x3xf64>
// CHECK-DAG: %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<f64>
// DECOMPOSE-DAG: %[[ONE:.*]] = onnx.Constant dense<1.000000e+00> : tensor<f64>
// CHECK-DAG: %[[ALPHA:.*]] = onnx.Constant dense<2.000000e+00> : tensor<f64>
// CHECK-DAG: %[[GAMMA:.*]] = onnx.Constant dense<5.000000e-01> : tensor<f64>
// CHECK-DAG: %[[EXP:.*]] = "onnx.Exp"(%[[X]])
// DECOMPOSE-DAG: %[[SHIFTED:.*]] = "onnx.Sub"(%[[EXP]], %[[ONE]])
// DECOMPOSE-DAG: %[[NEGATIVE:.*]] = "onnx.Mul"(%[[SHIFTED]], %[[ALPHA]])
// HYBRID-DAG: %[[MINUS_ALPHA:.*]] = onnx.Constant dense<-2.000000e+00> : tensor<f64>
// HYBRID-DAG: %[[SCALED_EXP:.*]] = "onnx.Mul"(%[[EXP]], %[[ALPHA]])
// HYBRID-DAG: %[[NEGATIVE:.*]] = "onnx.Add"(%[[SCALED_EXP]], %[[MINUS_ALPHA]])
// CHECK-DAG: %[[POSITIVE:.*]] = "onnx.Greater"(%[[X]], %[[ZERO]])
// CHECK-DAG: %[[SELECTED:.*]] = "onnx.Where"(%[[POSITIVE]], %[[X]], %[[NEGATIVE]])
// CHECK-DAG: %[[RESULT:.*]] = "onnx.Mul"(%[[SELECTED]], %[[GAMMA]])
// CHECK: onnx.Return %[[RESULT]] : tensor<?x3xf64>
// DISABLED-LABEL: func.func @selu_custom
// DISABLED: "onnx.Selu"
}

// -----

func.func @selu_f16(%arg0: tensor<4xf16>) -> tensor<4xf16> {
  %0 = "onnx.Selu"(%arg0) {alpha = 2.0 : f32, gamma = 0.5 : f32} : (tensor<4xf16>) -> tensor<4xf16>
  onnx.Return %0 : tensor<4xf16>

// CHECK-LABEL: func.func @selu_f16
// CHECK-SAME: %[[X:[^:]+]]: tensor<4xf16>
// CHECK-DAG: %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<f16>
// DECOMPOSE-DAG: %[[ONE:.*]] = onnx.Constant dense<1.000000e+00> : tensor<f16>
// CHECK-DAG: %[[ALPHA:.*]] = onnx.Constant dense<2.000000e+00> : tensor<f16>
// CHECK-DAG: %[[GAMMA:.*]] = onnx.Constant dense<5.000000e-01> : tensor<f16>
// CHECK-DAG: %[[EXP:.*]] = "onnx.Exp"(%[[X]])
// DECOMPOSE-DAG: %[[SHIFTED:.*]] = "onnx.Sub"(%[[EXP]], %[[ONE]])
// DECOMPOSE-DAG: %[[NEGATIVE:.*]] = "onnx.Mul"(%[[SHIFTED]], %[[ALPHA]])
// HYBRID-DAG: %[[MINUS_ALPHA:.*]] = onnx.Constant dense<-2.000000e+00> : tensor<f16>
// HYBRID-DAG: %[[SCALED_EXP:.*]] = "onnx.Mul"(%[[EXP]], %[[ALPHA]])
// HYBRID-DAG: %[[NEGATIVE:.*]] = "onnx.Add"(%[[SCALED_EXP]], %[[MINUS_ALPHA]])
// CHECK-DAG: %[[POSITIVE:.*]] = "onnx.Greater"(%[[X]], %[[ZERO]])
// CHECK-DAG: %[[SELECTED:.*]] = "onnx.Where"(%[[POSITIVE]], %[[X]], %[[NEGATIVE]])
// CHECK-DAG: %[[RESULT:.*]] = "onnx.Mul"(%[[SELECTED]], %[[GAMMA]])
// CHECK: onnx.Return %[[RESULT]] : tensor<4xf16>
// DISABLED-LABEL: func.func @selu_f16
// DISABLED: "onnx.Selu"
}

// -----

func.func @selu_bf16(%arg0: tensor<4xbf16>) -> tensor<4xbf16> {
  %0 = "onnx.Selu"(%arg0) {alpha = 2.0 : f32, gamma = 0.5 : f32} : (tensor<4xbf16>) -> tensor<4xbf16>
  onnx.Return %0 : tensor<4xbf16>

// CHECK-LABEL: func.func @selu_bf16
// CHECK-SAME: %[[X:[^:]+]]: tensor<4xbf16>
// CHECK-DAG: %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<bf16>
// DECOMPOSE-DAG: %[[ONE:.*]] = onnx.Constant dense<1.000000e+00> : tensor<bf16>
// CHECK-DAG: %[[ALPHA:.*]] = onnx.Constant dense<2.000000e+00> : tensor<bf16>
// CHECK-DAG: %[[GAMMA:.*]] = onnx.Constant dense<5.000000e-01> : tensor<bf16>
// CHECK-DAG: %[[EXP:.*]] = "onnx.Exp"(%[[X]])
// DECOMPOSE-DAG: %[[SHIFTED:.*]] = "onnx.Sub"(%[[EXP]], %[[ONE]])
// DECOMPOSE-DAG: %[[NEGATIVE:.*]] = "onnx.Mul"(%[[SHIFTED]], %[[ALPHA]])
// HYBRID-DAG: %[[MINUS_ALPHA:.*]] = onnx.Constant dense<-2.000000e+00> : tensor<bf16>
// HYBRID-DAG: %[[SCALED_EXP:.*]] = "onnx.Mul"(%[[EXP]], %[[ALPHA]])
// HYBRID-DAG: %[[NEGATIVE:.*]] = "onnx.Add"(%[[SCALED_EXP]], %[[MINUS_ALPHA]])
// CHECK-DAG: %[[POSITIVE:.*]] = "onnx.Greater"(%[[X]], %[[ZERO]])
// CHECK-DAG: %[[SELECTED:.*]] = "onnx.Where"(%[[POSITIVE]], %[[X]], %[[NEGATIVE]])
// CHECK-DAG: %[[RESULT:.*]] = "onnx.Mul"(%[[SELECTED]], %[[GAMMA]])
// CHECK: onnx.Return %[[RESULT]] : tensor<4xbf16>
// DISABLED-LABEL: func.func @selu_bf16
// DISABLED: "onnx.Selu"
}

// -----

func.func @selu_scalar(%arg0: tensor<f32>) -> tensor<f32> {
  %0 = "onnx.Selu"(%arg0) {alpha = 2.0 : f32, gamma = 0.5 : f32} : (tensor<f32>) -> tensor<f32>
  onnx.Return %0 : tensor<f32>

// CHECK-LABEL: func.func @selu_scalar
// CHECK-SAME: %[[X:[^:]+]]: tensor<f32>
// CHECK-DAG: %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// DECOMPOSE-DAG: %[[ONE:.*]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG: %[[ALPHA:.*]] = onnx.Constant dense<2.000000e+00> : tensor<f32>
// CHECK-DAG: %[[GAMMA:.*]] = onnx.Constant dense<5.000000e-01> : tensor<f32>
// CHECK-DAG: %[[EXP:.*]] = "onnx.Exp"(%[[X]])
// DECOMPOSE-DAG: %[[SHIFTED:.*]] = "onnx.Sub"(%[[EXP]], %[[ONE]])
// DECOMPOSE-DAG: %[[NEGATIVE:.*]] = "onnx.Mul"(%[[SHIFTED]], %[[ALPHA]])
// HYBRID-DAG: %[[MINUS_ALPHA:.*]] = onnx.Constant dense<-2.000000e+00> : tensor<f32>
// HYBRID-DAG: %[[SCALED_EXP:.*]] = "onnx.Mul"(%[[EXP]], %[[ALPHA]])
// HYBRID-DAG: %[[NEGATIVE:.*]] = "onnx.Add"(%[[SCALED_EXP]], %[[MINUS_ALPHA]])
// CHECK-DAG: %[[POSITIVE:.*]] = "onnx.Greater"(%[[X]], %[[ZERO]])
// CHECK-DAG: %[[SELECTED:.*]] = "onnx.Where"(%[[POSITIVE]], %[[X]], %[[NEGATIVE]])
// CHECK-DAG: %[[RESULT:.*]] = "onnx.Mul"(%[[SELECTED]], %[[GAMMA]])
// CHECK: onnx.Return %[[RESULT]] : tensor<f32>
// DISABLED-LABEL: func.func @selu_scalar
// DISABLED: "onnx.Selu"
}

// -----

func.func @selu_unranked(%arg0: tensor<*xf32>) -> tensor<*xf32> {
  %0 = "onnx.Selu"(%arg0) {alpha = 2.0 : f32, gamma = 0.5 : f32} : (tensor<*xf32>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>

// CHECK-LABEL: func.func @selu_unranked
// CHECK-SAME: %[[X:[^:]+]]: tensor<*xf32>
// CHECK-DAG: %[[ZERO:.*]] = onnx.Constant dense<0.000000e+00> : tensor<f32>
// DECOMPOSE-DAG: %[[ONE:.*]] = onnx.Constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG: %[[ALPHA:.*]] = onnx.Constant dense<2.000000e+00> : tensor<f32>
// CHECK-DAG: %[[GAMMA:.*]] = onnx.Constant dense<5.000000e-01> : tensor<f32>
// CHECK-DAG: %[[EXP:.*]] = "onnx.Exp"(%[[X]])
// DECOMPOSE-DAG: %[[SHIFTED:.*]] = "onnx.Sub"(%[[EXP]], %[[ONE]])
// DECOMPOSE-DAG: %[[NEGATIVE:.*]] = "onnx.Mul"(%[[SHIFTED]], %[[ALPHA]])
// HYBRID-DAG: %[[MINUS_ALPHA:.*]] = onnx.Constant dense<-2.000000e+00> : tensor<f32>
// HYBRID-DAG: %[[SCALED_EXP:.*]] = "onnx.Mul"(%[[EXP]], %[[ALPHA]])
// HYBRID-DAG: %[[NEGATIVE:.*]] = "onnx.Add"(%[[SCALED_EXP]], %[[MINUS_ALPHA]])
// CHECK-DAG: %[[POSITIVE:.*]] = "onnx.Greater"(%[[X]], %[[ZERO]])
// CHECK-DAG: %[[SELECTED:.*]] = "onnx.Where"(%[[POSITIVE]], %[[X]], %[[NEGATIVE]])
// CHECK-DAG: %[[RESULT:.*]] = "onnx.Mul"(%[[SELECTED]], %[[GAMMA]])
// CHECK: onnx.Return %[[RESULT]] : tensor<*xf32>
// DISABLED-LABEL: func.func @selu_unranked
// DISABLED: "onnx.Selu"
}
