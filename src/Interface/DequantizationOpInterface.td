// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

#ifndef DEQUANTIZATION_OP_INTERFACE
#define DEQUANTIZATION_OP_INTERFACE

include "mlir/IR/OpBase.td"

def DequantizationOpInterface : OpInterface<"DequantizationOpInterface"> {
  let cppNamespace = "::mlir";
  let description = [{
    The operation returns dequantized values, including when it performs both
    quantization and dequantization.
  }];

  let methods = [
    InterfaceMethod<
        /*description=*/"Return the data operand of a single-result "
                        "dequantization that uses the same parameters for every "
                        "element. Otherwise return null.",
        /*retTy=*/"::mlir::OpOperand *",
        /*methodName=*/"getPerTensorDataOperand",
        /*args=*/(ins),
        /*methodBody=*/"",
        /*defaultImplementation=*/[{ return nullptr; }]>
  ];
}

#endif // DEQUANTIZATION_OP_INTERFACE
