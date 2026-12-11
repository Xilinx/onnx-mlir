// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=OFF
// RUN: onnx-mlir-opt --decompose-onnx=enable-scan-to-loop %s | FileCheck %s --implicit-check-not='"onnx.Scan"'

func.func @scan_two_inputs(%initial: tensor<2xf32>, %x: tensor<3x2xf32>, %y: tensor<3x2xf32>, %bias: tensor<2xf32>) -> (tensor<2xf32>, tensor<3x2xf32>) {
  %r:2 = "onnx.Scan"(%initial, %x, %y) ({
  ^bb0(%state: tensor<2xf32>, %xi: tensor<2xf32>, %yi: tensor<2xf32>):
    %product = "onnx.Mul"(%xi, %yi) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %next = "onnx.Add"(%state, %product) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %out = "onnx.Add"(%next, %bias) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    onnx.Yield %next, %out : tensor<2xf32>, tensor<2xf32>
  }) {num_scan_inputs = 2 : si64} : (tensor<2xf32>, tensor<3x2xf32>, tensor<3x2xf32>) -> (tensor<2xf32>, tensor<3x2xf32>)
  onnx.Return %r#0, %r#1 : tensor<2xf32>, tensor<3x2xf32>
}

// OFF-LABEL:   func.func @scan_two_inputs
// OFF:         "onnx.Scan"
// CHECK-LABEL: func.func @scan_two_inputs
// CHECK:       %[[TRIPS:.*]] = onnx.Constant dense<3> : tensor<i64>
// CHECK:       %[[LOOP:.*]]:2 = "onnx.Loop"(%[[TRIPS]], %{{[^,]+}}, %arg0)
// CHECK:       ^bb0(%[[I:[^:]+]]: tensor<i64>, %{{[^:]+}}: tensor<i1>, %[[STATE:[^:]+]]: tensor<2xf32>):
// CHECK:         %[[X:.*]] = "onnx.Gather"(%arg1, %[[I]]) {axis = 0 : si64}
// CHECK:         %[[Y:.*]] = "onnx.Gather"(%arg2, %[[I]]) {axis = 0 : si64}
// CHECK:         %[[PRODUCT:.*]] = "onnx.Mul"(%[[X]], %[[Y]])
// CHECK:         %[[NEXT:.*]] = "onnx.Add"(%[[STATE]], %[[PRODUCT]])
// CHECK:         %[[OUT:.*]] = "onnx.Add"(%[[NEXT]], %arg3)
// CHECK:         onnx.Yield %{{[^,]+}}, %[[NEXT]], %[[OUT]]
// CHECK:       onnx.Return %[[LOOP]]#0, %[[LOOP]]#1
