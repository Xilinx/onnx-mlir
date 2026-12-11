// SPDX-License-Identifier: Apache-2.0

#ifndef ONNX_SCHEMA_FUNCTION_OP_INTERFACE
#define ONNX_SCHEMA_FUNCTION_OP_INTERFACE

include "mlir/IR/OpBase.td"

def SchemaFunctionOpInterface : OpInterface<"SchemaFunctionOpInterface"> {
  let cppNamespace = "::mlir";
  let description = [{
    Supplies the ONNX operator name and attributes used to expand its schema
    function body.
  }];

  let methods = [
    InterfaceMethod<
      "Build the ONNX node with its schema attributes. The importer supplies inputs and outputs.",
      "::onnx::NodeProto", "getSchemaFunctionNode"
    >
  ];
}

#endif // ONNX_SCHEMA_FUNCTION_OP_INTERFACE
